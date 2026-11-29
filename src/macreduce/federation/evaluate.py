"""
Held-out perplexity of committed global adapters, in a separate process.

Scoring is the single-Mac convention: mlx-lm ``evaluate`` over WikiText-2 lines,
batch 8, token-weighted mean loss. The base keeps its loaded dtype, as in the
single-Mac reference. Periodic checks use a fixed seeded subset of validation
batches; the final version is scored on the full validation and test splits.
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


class Evaluator:
    def __init__(self, root: Path, plan: dict, data_dir: Path, target=None, tracking=None):
        self.root, self.plan = Path(root), plan
        self.snapshots = self.root / "eval"
        self.snapshots.mkdir(parents=True, exist_ok=True)
        context = multiprocessing.get_context("spawn")
        self.jobs = context.Queue()
        self.process = context.Process(
            target=target or serve_jobs, daemon=True,
            args=(plan, str(data_dir), str(self.root), self.jobs, tracking))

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
        path = self.snapshots / f"adapter-{version:06d}.npz"
        if adapter is not None and not path.exists():
            atomic_write(path, pack_adapter(adapter))
        if not path.exists():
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


def serve_jobs(plan: dict, data_dir: str, root: str, jobs, tracking=None):
    import mlx.core as mx
    from mlx_lm.tuner.datasets import CacheDataset, load_dataset
    from mlx_lm.tuner.trainer import evaluate, iterate_batches
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import load
    from tqdm import tqdm

    from macreduce.train.finetune import SPLITS, _namespace, perplexity

    mx.set_default_device(mx.gpu)
    model, tokenizer = load(plan["model"], revision=plan["model_revision"])
    model.freeze()
    recipe = plan["recipe"]
    linear_to_lora_layers(model, -1, {"rank": recipe["rank"], "scale": recipe["scale"],
                                      "dropout": recipe["dropout"]}, use_dora=False)
    args = _namespace(Path(data_dir), Path(root) / "eval" / "unused", iters=1, epochs=1,
                      test_batches=-1, batch_size=EVAL_BATCH_SIZE,
                      max_seq_length=plan["max_seq_length"],
                      learning_rate=plan["learning_rate"], seed=plan["seed"],
                      grad_accumulation_steps=1, val_batches=-1, recipe=recipe)
    args.train, args.test = False, True
    _, valid, test = load_dataset(args, tokenizer)
    splits = {"validation": CacheDataset(valid), "test": CacheDataset(test)}
    hashes = {name: hashlib.sha256((Path(data_dir) / SPLITS[name]).read_bytes()).hexdigest()
              for name in splits}
    tqdm.write(f"evaluator ready: validation {len(valid)} lines, test {len(test)} lines")
    client = None
    if tracking is not None:
        from .tracking import _quiet_client

        client = _quiet_client()(tracking_uri=tracking[0])
    log = Path(root) / "evaluations.jsonl"
    while (job := jobs.get()) is not None:
        raw = (Path(root) / "eval" / job["file"]).read_bytes()
        model.load_weights([(k, mx.array(v)) for k, v in unpack_adapter(raw).items()], strict=False)
        mx.eval(model.parameters())
        for split, batches in job["jobs"]:
            dataset = splits[split]
            total = len(dataset) // EVAL_BATCH_SIZE
            scored = total if batches == -1 else min(total, batches)
            label = "full" if batches == -1 else f"{scored} batches"
            bar = tqdm(total=scored, desc=f"eval v{job['version']} {split} {label}",
                       unit="batch", leave=False, dynamic_ncols=True)
            started = time.perf_counter()
            try:
                loss = float(evaluate(
                    model=model, dataset=dataset, batch_size=EVAL_BATCH_SIZE,
                    num_batches=batches, max_seq_length=plan["max_seq_length"],
                    iterate_batches=lambda **kw: iterate_batches(**kw, seed=SUBSET_SEED),
                    progress_callback=bar.update))
            finally:
                bar.close()
            row = {"version": job["version"], "split": split, "batches": batches,
                   "scored_batches": scored, "batch_size": EVAL_BATCH_SIZE,
                   "subset_seed": None if batches == -1 else SUBSET_SEED,
                   "loss": loss, "perplexity": perplexity(loss),
                   "seconds": time.perf_counter() - started,
                   "split_sha256": hashes[split], "adapter": job["file"],
                   "finished_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
            with log.open("a") as out:
                out.write(json.dumps(row, allow_nan=False) + "\n")
            tqdm.write(f"eval version {job['version']}/{plan['rounds']} {split} [{label}] "
                       f"loss={loss:.4f} ppl={row['perplexity']:.2f} ({row['seconds']:.0f}s)")
            if client is not None:
                name = _metric_name(split, batches)
                stamp = int(time.time() * 1000)
                try:
                    from mlflow.entities import Metric

                    client.log_batch(tracking[1], metrics=[
                        Metric(f"{name}_loss", loss, stamp, job["version"]),
                        Metric(f"{name}_ppl", row["perplexity"], stamp, job["version"]),
                        Metric(f"{name}_seconds", row["seconds"], stamp, job["version"])])
                except Exception as exc:  # noqa: BLE001 - reported; evaluations.jsonl has the row
                    tqdm.write(f"MLflow eval send failed ({type(exc).__name__}); "
                               "evaluations.jsonl has the row")
