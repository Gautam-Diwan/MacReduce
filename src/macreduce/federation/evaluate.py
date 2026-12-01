"""
Held-out perplexity of committed adapters.

Scoring is the single-Mac convention: mlx-lm ``evaluate`` over WikiText-2 lines,
batch 8, token-weighted mean loss. Packed local uses the training client's
placement (GPU, GPU+ANE, or ANE). The Flower coordinator still scores on GPU so
federated perplexity stays comparable across modes. Periodic checks use a fixed
seeded subset of validation batches; the final version is scored on the full
validation and test splits.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import time
from pathlib import Path

from macreduce.cluster.coordinator import atomic_write

from .state import pack_adapter, unpack_adapter

EVAL_BATCH_SIZE = 8
SUBSET_SEED = 0


def due(plan: dict, version: int) -> list[tuple[str, int]]:
    """(split, batches) jobs for one committed version; -1 batches is the full split."""
    spec = plan["evaluation"]
    jobs = []
    if version % spec["every_rounds"] == 0 or version == plan["rounds"]:
        jobs.append(("validation", spec["val_batches"]))
    if version == plan["rounds"]:
        jobs += [("validation", -1), ("test", -1)]
    return jobs


def recorded(root: Path) -> set[tuple[int, str, int]]:
    path = Path(root) / "evaluations.jsonl"
    if not path.exists():
        return set()
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    return {(row["version"], row["split"], row["batches"]) for row in rows}


def snapshot_path(root: Path, version: int) -> Path:
    return Path(root) / "eval" / f"adapter-{version:06d}.npz"


def write_snapshot(root: Path, version: int, adapter: dict | None) -> Path | None:
    path = snapshot_path(root, version)
    path.parent.mkdir(parents=True, exist_ok=True)
    if adapter is not None and not path.exists():
        atomic_write(path, pack_adapter(adapter))
    return path if path.exists() else None


def eval_client_spec(plan: dict, spec: dict | None) -> dict:
    """Placement used to score. ``None`` is GPU (coordinator / comparable federated ppl)."""
    if spec is not None:
        return spec
    return {**plan["clients"][0], "device": "gpu", "grad_checkpoint": False}


def load_eval_model(plan: dict, spec: dict):
    """Load Qwen + LoRA; engine modes compile the same suffix as training (forward used here)."""
    import mlx.core as mx
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load

    from .backend import apply_compute_dtype

    mx.set_default_device(mx.gpu)
    model, tokenizer = load(plan["model"], revision=plan["model_revision"])
    model.freeze()
    recipe = plan["recipe"]
    linear_to_lora_layers(model, -1, {"rank": recipe["rank"], "scale": recipe["scale"],
                                      "dropout": recipe["dropout"]}, use_dora=False)
    apply_compute_dtype(model, mx, spec["compute_dtype"])
    if spec["device"] in {"gpu_ane", "ane"}:
        from macreduce.ane.policy import resolve_ane_compress
        from macreduce.ane.stack import enable_ane_suffix

        blocks = 1 if spec["device"] == "gpu_ane" else len(model.layers)
        enable_ane_suffix(model, plan["max_seq_length"], layers=blocks,
                          compress=resolve_ane_compress(spec.get("ane_compress")))
    model.eval()
    mx.eval(model.parameters())
    return model, tokenizer


class Evaluator:
    def __init__(self, root: Path, plan: dict, data_dir: Path, target=None, tracking=None,
                 spec=None):
        self.root, self.plan = Path(root), plan
        self.spec = spec
        self.snapshots = self.root / "eval"
        self.snapshots.mkdir(parents=True, exist_ok=True)
        context = multiprocessing.get_context("spawn")
        self.jobs = context.Queue()
        self.process = context.Process(
            target=target or serve_jobs, daemon=True,
            args=(plan, str(data_dir), str(self.root), self.jobs, tracking, spec))

    def start(self):
        self.process.start()

    def _require_alive(self):
        if not self.process.is_alive():
            msg = (f"evaluation process exited with code {self.process.exitcode}; "
                   "committed training state is intact, fix it and --resume")
            raise RuntimeError(msg)

    def submit(self, version: int, adapter: dict | None = None):
        """Queue this version's due evaluations that have no record yet."""
        done = recorded(self.root)
        jobs = [(split, batches) for split, batches in due(self.plan, version)
                if (version, split, batches) not in done]
        if not jobs:
            return []
        path = write_snapshot(self.root, version, adapter)
        if path is None:
            return []
        self._require_alive()
        self.jobs.put({"version": version, "file": path.name, "jobs": jobs})
        return jobs

    def resubmit(self, committed: int):
        """After --resume, requeue due versions whose snapshot exists but has no record."""
        return [version for version in range(committed + 1) if self.submit(version)]

    def close(self):
        self._require_alive()
        self.jobs.put(None)
        self.process.join()
        if self.process.exitcode != 0:
            msg = f"evaluation process exited with code {self.process.exitcode}"
            raise RuntimeError(msg)

    def terminate(self):
        if self.process.is_alive():
            self.process.terminate()
            self.process.join(timeout=5)


def _metric_name(split: str, batches: int) -> str:
    return f"eval/{'val' if split == 'validation' else split}{'_subset' if batches != -1 else ''}"


def publish_evaluations(tracker, root: Path, done: set | None = None) -> set:
    """Send new evaluation rows through the coordinator/local Tracker (one client, one run)."""
    published = set() if done is None else set(done)
    if tracker is None:
        return published
    path = Path(root) / "evaluations.jsonl"
    if not path.exists():
        return published
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = (int(row["version"]), row["split"], int(row["batches"]))
        if key in published:
            continue
        name = _metric_name(row["split"], row["batches"])
        tracker.metrics({
            f"{name}_loss": float(row["loss"]),
            f"{name}_ppl": float(row["perplexity"]),
            f"{name}_seconds": float(row["seconds"]),
        }, key[0])
        published.add(key)
    return published


def _placement_fields(spec: dict) -> dict:
    return {"device": spec["device"], "compute_dtype": spec.get("compute_dtype")}


class EvalSession:
    """Cached WikiText loaders; scores an already-placed model."""

    def __init__(self, plan: dict, data_dir: str | Path, root: str | Path, tracking=None,
                 spec: dict | None = None):
        self.plan = plan
        self.data_dir = Path(data_dir)
        self.root = Path(root)
        self.spec = eval_client_spec(plan, spec)
        del tracking
        self.splits = None
        self.hashes = None

    def prepare(self, tokenizer):
        from mlx_lm.tuner.datasets import CacheDataset, load_dataset
        from tqdm import tqdm

        from macreduce.train.finetune import SPLITS, _namespace

        args = _namespace(self.data_dir, self.root / "eval" / "unused", iters=1, epochs=1,
                          test_batches=-1, batch_size=EVAL_BATCH_SIZE,
                          max_seq_length=self.plan["max_seq_length"],
                          learning_rate=self.plan["learning_rate"], seed=self.plan["seed"],
                          grad_accumulation_steps=1, val_batches=-1, recipe=self.plan["recipe"])
        args.train, args.test = False, True
        _, valid, test = load_dataset(args, tokenizer)
        self.splits = {"validation": CacheDataset(valid), "test": CacheDataset(test)}
        self.hashes = {
            name: hashlib.sha256((self.data_dir / SPLITS[name]).read_bytes()).hexdigest()
            for name in self.splits}
        tqdm.write(f"evaluator ready device={self.spec['device']}: "
                   f"validation {len(valid)} lines, test {len(test)} lines")
        # MLflow is written by the parent Tracker from evaluations.jsonl (one client per run).

    def score(self, version: int, model, jobs: list[tuple[str, int]], adapter_name: str):
        from mlx_lm.tuner.trainer import evaluate, iterate_batches
        from tqdm import tqdm

        from macreduce.train.finetune import perplexity

        log = self.root / "evaluations.jsonl"
        rows = []
        for split, batches in jobs:
            dataset = self.splits[split]
            total = len(dataset) // EVAL_BATCH_SIZE
            scored = total if batches == -1 else min(total, batches)
            label = "full" if batches == -1 else f"{scored} batches"
            bar = tqdm(total=scored, desc=f"eval v{version} {split} {label} [{self.spec['device']}]",
                       unit="batch", leave=False, dynamic_ncols=True)
            started = time.perf_counter()
            try:
                loss = float(evaluate(
                    model=model, dataset=dataset, batch_size=EVAL_BATCH_SIZE,
                    num_batches=batches, max_seq_length=self.plan["max_seq_length"],
                    iterate_batches=lambda **kw: iterate_batches(**kw, seed=SUBSET_SEED),
                    progress_callback=bar.update))
            finally:
                bar.close()
            row = {"version": version, "split": split, "batches": batches,
                   "scored_batches": scored, "batch_size": EVAL_BATCH_SIZE,
                   "subset_seed": None if batches == -1 else SUBSET_SEED,
                   "loss": loss, "perplexity": perplexity(loss),
                   "seconds": time.perf_counter() - started,
                   "split_sha256": self.hashes[split], "adapter": adapter_name,
                   "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                   **_placement_fields(self.spec)}
            with log.open("a") as out:
                out.write(json.dumps(row, allow_nan=False) + "\n")
            tqdm.write(f"eval version {version}/{self.plan['rounds']} {split} [{label}] "
                       f"device={self.spec['device']} loss={loss:.4f} ppl={row['perplexity']:.2f} "
                       f"({row['seconds']:.0f}s)")
            rows.append(row)
        return rows


def score_due(session: EvalSession, version: int, model, adapter: dict | None, *,
              replace: bool = False) -> list:
    """Score jobs due at ``version`` on ``model`` (already placed). Writes a snapshot."""
    done = set() if replace else recorded(session.root)
    jobs = [(split, batches) for split, batches in due(session.plan, version)
            if (version, split, batches) not in done]
    if not jobs:
        return []
    path = write_snapshot(session.root, version, adapter)
    if path is None:
        return []
    return session.score(version, model, jobs, path.name)


def serve_jobs(plan: dict, data_dir: str, root: str, jobs, tracking=None, spec=None):
    import mlx.core as mx

    placed = eval_client_spec(plan, spec)
    model, tokenizer = load_eval_model(plan, placed)
    session = EvalSession(plan, data_dir, root, tracking=tracking, spec=placed)
    session.prepare(tokenizer)
    while (job := jobs.get()) is not None:
        raw = (Path(root) / "eval" / job["file"]).read_bytes()
        model.load_weights([(k, mx.array(v)) for k, v in unpack_adapter(raw).items()], strict=False)
        mx.eval(model.parameters())
        session.score(job["version"], model, job["jobs"], job["file"])


def score_committed(root: Path, plan: dict, data_dir: Path, spec: dict, *,
                    replace: bool = False, tracking=None) -> dict:
    """Score due snapshots already on disk (packed-local ANE/GPU+ANE after a GPU eval child)."""
    import mlx.core as mx

    root = Path(root)
    if replace:
        log = root / "evaluations.jsonl"
        if log.exists():
            log.unlink()
    placed = eval_client_spec(plan, spec)
    model, tokenizer = load_eval_model(plan, placed)
    session = EvalSession(plan, data_dir, root, tracking=tracking, spec=placed)
    session.prepare(tokenizer)
    meta = json.loads((root / "state.json").read_text())
    committed = int(meta["version"])
    scored = []
    for version in range(committed + 1):
        jobs = due(plan, version)
        if not replace:
            jobs = [(split, batches) for split, batches in jobs
                    if (version, split, batches) not in recorded(root)]
        path = snapshot_path(root, version)
        if not path.exists() and version == committed:
            fallback = root / meta["file"]
            if fallback.exists():
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_bytes(fallback.read_bytes())
        if not jobs or not path.exists():
            continue
        raw = path.read_bytes()
        model.load_weights([(k, mx.array(v)) for k, v in unpack_adapter(raw).items()], strict=False)
        mx.eval(model.parameters())
        session.score(version, model, jobs, path.name)
        scored.append(version)
    return {"scored_versions": scored, "device": placed["device"],
            "evaluations": str(root / "evaluations.jsonl")}
