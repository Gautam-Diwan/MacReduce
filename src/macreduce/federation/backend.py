"""
Resident local QLoRA client; hardware imports are delayed until setup.

A process owns one logical client, optimizer and sampler. The combined mode
uses the existing explicit ANE suffix. Standalone ANE is deliberately gated.
"""

from __future__ import annotations

import json
import math
import resource
import time
from functools import partial
from importlib.metadata import version
from pathlib import Path

import numpy as np
from tqdm import tqdm

from .lora_client import BackendUnavailable
from .plan import shard_indices


def sample_indices(size: int, cursor: int, count: int, seed: int) -> list[int]:
    if size < 1 or cursor < 0 or count < 1:
        raise ValueError("invalid sampler size/cursor/count")
    result = []
    while len(result) < count:
        epoch, offset = divmod(cursor, size)
        order = np.random.default_rng(np.random.SeedSequence([seed, epoch])).permutation(size)
        take = min(count - len(result), size - offset)
        result.extend(int(index) for index in order[offset:offset + take])
        cursor += take
    return result


def collate(records: list[dict], tokenizer, max_length: int):
    """Same plain-text EOS/truncation convention as pinned mlx-lm TextDataset."""
    tokens = []
    for record in records:
        ids = list(tokenizer.encode(record["text"]))
        if not ids or ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
        ids = ids[:max_length]
        if len(ids) < 2:
            raise ValueError("training record must encode at least two tokens")
        tokens.append(ids)
    length = min(max_length, 1 + 32 * ((max(map(len, tokens)) + 31) // 32))
    batch = np.zeros((len(tokens), length), dtype=np.int32)
    for index, ids in enumerate(tokens):
        batch[index, :len(ids)] = ids
    lengths = np.array([(0, len(ids)) for ids in tokens], dtype=np.int32)
    return batch, lengths


def packed_rows(records: list[dict], tokenizer, pack: int) -> list[list[int]]:
    """Concatenate shard lines, then cut fixed (pack + 1)-token windows."""
    stream = []
    for record in records:
        ids = list(tokenizer.encode(record["text"]))
        if not ids or ids[-1] != tokenizer.eos_token_id:
            ids.append(tokenizer.eos_token_id)
        stream.extend(ids[:pack])
    rows = [stream[index:index + pack + 1] for index in range(0, len(stream) - pack, pack)]
    if not rows:
        raise ValueError("shard is too short to fill one packed sequence")
    return rows


def apply_compute_dtype(model, mx, dtype_name: str) -> str:
    """
    Cast the frozen base to the compute dtype; LoRA weights and AdamW stay float32.

    AdamW's eps (1e-8) is zero in float16, so fp16 trainables NaN on the second update.
    LoRALinear casts its output back to the activation dtype. Packed 4-bit codes stay uint32.
    """
    dtype = {"float32": mx.float32, "float16": mx.float16, "bfloat16": mx.bfloat16}[dtype_name]
    from mlx.utils import tree_flatten, tree_unflatten

    trainable = {name for name, _ in tree_flatten(model.trainable_parameters())}
    floating = (mx.float32, mx.float16, mx.bfloat16)
    pairs = []
    for name, value in tree_flatten(model.parameters()):
        if getattr(value, "dtype", None) not in floating:
            continue
        target = mx.float32 if name in trainable else dtype
        if value.dtype != target:
            pairs.append((name, value.astype(target)))
    if pairs:
        model.update(tree_unflatten(pairs))
    mx.eval(model.parameters())
    return dtype_name


def mlx_to_numpy(value, mx) -> np.ndarray:
    """Cast in MLX first. NumPy cannot wrap a bfloat16 Metal buffer."""
    if not isinstance(value, np.ndarray):
        value = value.astype(mx.float32)
        mx.eval(value)
    return np.asarray(value, dtype=np.float32)


class ResidentLoraClient:
    def __init__(self, plan: dict, spec: dict, records: list[dict], *, partition: str = "federated"):
        if partition not in {"federated", "full"}:
            raise ValueError("partition must be federated (IID shards) or full (all prefix lines)")
        self.plan, self.spec, self.partition = plan, spec, partition
        if partition == "full":
            self.records = list(records)
        else:
            self.records = [records[i] for i in shard_indices(plan, spec["id"], len(records))]
        self.packed = None
        self.cursor = 0
        self.updates = 0
        self.model = None
        self._compiled_step = None
        self.last_steps = []

    def setup(self) -> dict:
        engine = self.spec["device"] in {"gpu_ane", "ane"}
        required = {"mlx": "0.32.4", "mlx-lm": "0.32.2"}
        if engine:
            required["aneforge"] = "0.4.0"
        for package, expected in required.items():
            if version(package) != expected:
                msg = f"{package} must be pinned to {expected}; run uv sync"
                raise BackendUnavailable(msg)
        import mlx.core as mx
        import mlx.optimizers as optim
        from mlx import nn
        from mlx_lm.tuner.trainer import default_loss, grad_checkpoint
        from mlx_lm.tuner.utils import build_schedule, linear_to_lora_layers
        from mlx_lm.utils import load

        from macreduce.train.finetune import resolve_schedule
        from macreduce.train.memory import apply_memory_limit, resolve_memory_limit

        self.mx, self.optim = mx, optim
        mx.set_default_device(mx.gpu)
        apply_memory_limit(resolve_memory_limit("auto"))
        mx.random.seed(self.plan["seed"])
        self.model, self.tokenizer = load(self.plan["model"], revision=self.plan["model_revision"])
        self.model.freeze()
        recipe = self.plan["recipe"]
        linear_to_lora_layers(self.model, -1, {
            "rank": recipe["rank"], "scale": recipe["scale"], "dropout": recipe["dropout"],
        }, use_dora=False)
        apply_compute_dtype(self.model, mx, self.spec["compute_dtype"])
        if engine:
            # gpu_ane keeps blocks 0-26 on the GPU; ane runs every decoder block on the engine.
            # Embedding, final norm, head, loss and AdamW stay on the GPU in both.
            from macreduce.ane.policy import resolve_ane_compress
            from macreduce.ane.stack import enable_ane_suffix

            blocks = 1 if self.spec["device"] == "gpu_ane" else len(self.model.layers)
            compress = resolve_ane_compress(self.spec.get("ane_compress"))
            enable_ane_suffix(self.model, self.plan["max_seq_length"], layers=blocks,
                              compress=compress)
        if self.spec["grad_checkpoint"]:
            grad_checkpoint(self.model.layers[0])
        schedule = resolve_schedule(recipe["lr_schedule"], self.plan["learning_rate"],
                                    self.plan["rounds"] * self.plan["local_steps"])
        rate = build_schedule(schedule) if schedule is not None else self.plan["learning_rate"]
        self.optimizer = optim.AdamW(learning_rate=rate, weight_decay=recipe["weight_decay"])
        self.optimizer.init(self.model.trainable_parameters())
        self.loss_and_grad = nn.value_and_grad(self.model, default_loss)
        self.model.train()
        mx.eval(self.model.parameters())
        if self.plan["pack_sequences"]:
            self.packed = packed_rows(self.records, self.tokenizer, self.plan["max_seq_length"])
        self._compile_step()
        # Two real optimizer updates on the round's own path, then roll back. The first
        # AdamW update can be finite while the second is not (fp16 eps underflow).
        from tempfile import TemporaryDirectory

        before = self.placement()
        initial = self.snapshot()
        with TemporaryDirectory() as tmp:
            self.save(Path(tmp))
            try:
                self.train_round(initial, steps=2)
            finally:
                self.restore(Path(tmp))
        after = self.placement()
        if engine and not (
            after["forward_calls"] > before["forward_calls"]
            and after["backward_calls"] > before["backward_calls"]
        ):
            msg = f"{self.spec['device']} preflight did not execute ANE forward and backward"
            raise BackendUnavailable(msg)
        return self.snapshot()

    def placement(self):
        if self.spec["device"] == "gpu":
            return {"device": "gpu", "compute_dtype": self.spec["compute_dtype"]}
        engine = self.model.model._ane_stack
        return {"device": self.spec["device"], "compute_dtype": self.spec["compute_dtype"],
                "ane_mask": "0x4", "suffix_layers": engine.suffix_layers, "gpu_blocks": engine.cut,
                "ane_compress": engine.compress,
                "forward_calls": engine.calls["forward"], "backward_calls": engine.calls["backward"],
                "backward_retries": sum(stats.backward_retries for stats in engine.stats)}

    def _finite(self, tree):
        from mlx.utils import tree_flatten

        return all(np.isfinite(mlx_to_numpy(value, self.mx)).all() for _, value in tree_flatten(tree))

    def snapshot(self):
        from mlx.utils import tree_flatten

        self.mx.eval(self.model.trainable_parameters())
        return {name: mlx_to_numpy(value, self.mx)
                for name, value in tree_flatten(self.model.trainable_parameters())}

    def load_adapter(self, state):
        from mlx.utils import tree_flatten

        current = dict(tree_flatten(self.model.trainable_parameters()))
        if set(current) != set(state):
            raise ValueError("broadcast adapter keys differ from the local model")
        pairs = []
        for key, value in state.items():
            array = np.asarray(value)
            if array.shape != current[key].shape or not np.isfinite(array).all():
                raise ValueError("broadcast adapter shape/value mismatch")
            pairs.append((key, self.mx.array(array).astype(current[key].dtype)))
        self.model.load_weights(pairs, strict=False)
        self.mx.eval(self.model.parameters())

    def _batch(self, count: int):
        source = self.packed if self.packed is not None else self.records
        indices = sample_indices(len(source), self.cursor, count, self.plan["seed"])
        self.cursor += len(indices)
        chosen = [source[index] for index in indices]
        if self.packed is not None:
            pack = self.plan["max_seq_length"]
            batch = np.array(chosen, dtype=np.int32)
            lengths = np.array([(0, pack + 1)] * len(chosen), dtype=np.int32)
            return batch, lengths
        return collate(chosen, self.tokenizer, self.plan["max_seq_length"])

    def _grad(self, batch, lengths):
        (loss, tokens), grads = self.loss_and_grad(
            self.model, self.mx.array(batch), self.mx.array(lengths)
        )
        self.mx.eval(loss, tokens, grads)
        return loss, grads, int(tokens)

    def train_round(self, start: dict | None, steps: int | None = None,
                    learning_rate: float | None = None) -> tuple[dict, dict]:
        from mlx.utils import tree_map

        started = time.perf_counter()
        self.mx.reset_peak_memory()
        if start is not None:
            self.load_adapter(start)
        tokens_total, loss_total = 0, 0.0
        steps = self.plan["local_steps"] if steps is None else steps
        if learning_rate is not None:
            self.optimizer.learning_rate = float(learning_rate)
        self.last_steps = []
        step_started = time.perf_counter()
        bar = tqdm(total=steps, desc=self.spec["id"], unit="step", dynamic_ncols=True)
        try:
            for _step in range(steps):
                if self._compiled_step is not None:
                    batch, lengths = self._batch(self.spec["microbatch"])
                    loss, tokens, norm = self._compiled_step(self.mx.array(batch),
                                                             self.mx.array(lengths))
                    self.mx.eval(loss, tokens, norm, self.model.parameters(), self.optimizer.state)
                    used = int(tokens)
                    step_loss = float(mlx_to_numpy(loss, self.mx).item())
                    if used < 1 or not math.isfinite(step_loss):
                        message = (f"nonfinite local update at step {_step + 1}/{steps} "
                                   f"loss={step_loss!r} tokens={used}")
                        raise RuntimeError(message)
                    tokens_total += used
                    loss_total += step_loss * used
                    self.updates += 1
                    step_started = self._record_step(step_loss, used, step_started, norm)
                    bar.set_postfix(loss=f"{step_loss:.4f}", tokens=tokens_total, refresh=False)
                    bar.update(1)
                    continue
                accumulated = None
                update_tokens, update_loss = 0, 0.0
                for _ in range(self.spec["accumulation"]):
                    batch, lengths = self._batch(self.spec["microbatch"])
                    loss, grad, tokens = self._grad(batch, lengths)
                    step_loss = float(mlx_to_numpy(loss, self.mx).item())
                    if tokens < 1 or not math.isfinite(step_loss) or not self._finite(grad):
                        message = (f"nonfinite local update at step {_step + 1}/{steps} "
                                   f"loss={step_loss!r} tokens={tokens}")
                        raise RuntimeError(message)
                    weighted = tree_map(lambda value, tokens=tokens: value * tokens, grad)
                    accumulated = weighted if accumulated is None else tree_map(
                        lambda left, right: left + right, accumulated, weighted
                    )
                    update_tokens += tokens
                    update_loss += step_loss * tokens
                    tokens_total += tokens
                    loss_total += float(mlx_to_numpy(loss, self.mx).item()) * tokens
                grad = tree_map(
                    lambda value, update_tokens=update_tokens: value / update_tokens, accumulated
                )
                clip = self.plan["recipe"]["max_grad_norm"]
                grad, norm = self.optim.clip_grad_norm(grad, math.inf if clip is None else clip)
                self.optimizer.update(self.model, grad)
                self.mx.eval(self.model.parameters(), self.optimizer.state)
                self.updates += 1
                step_started = self._record_step(update_loss / update_tokens, update_tokens,
                                                 step_started, norm)
                bar.set_postfix(loss=f"{loss_total / tokens_total:.4f}", tokens=tokens_total,
                                refresh=False)
                bar.update(1)
            bar.colour = "green"
        finally:
            bar.close()
        after = self.snapshot()
        if not all(np.isfinite(value).all() for value in after.values()):
            raise RuntimeError("nonfinite adapter after local optimizer update")
        return after, {"tokens": tokens_total, "loss": loss_total / tokens_total,
                       "optimizer_updates": self.updates, "cursor": self.cursor,
                       "compute_s": time.perf_counter() - started,
                       "peak_memory_bytes": int(self.mx.get_peak_memory()),
                       "process_maxrss_bytes": int(
                           resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
                       "client": self.spec["id"],
                       "pack_sequences": self.plan["pack_sequences"],
                       "placement": self.placement()}

    def _record_step(self, loss: float, tokens: int, started: float, grad_norm) -> float:
        now = time.perf_counter()
        self.last_steps.append({"update": self.updates, "loss": loss, "tokens": tokens,
                                "seconds": now - started,
                                "learning_rate": float(self.optimizer.learning_rate),
                                "grad_norm": float(mlx_to_numpy(grad_norm, self.mx)),
                                "t": time.time()})
        return now

    def save(self, path: Path):
        from macreduce.train.loop import _arrays

        path.mkdir(parents=True, exist_ok=True)
        adapter = _arrays(self.model.trainable_parameters())
        moments, dtypes = _arrays(self.optimizer.state, dtypes=True)
        self.mx.eval(adapter, moments)
        self.mx.save_safetensors(str(path / "adapter.safetensors"), adapter)
        self.mx.save_safetensors(str(path / "optimizer.safetensors"), moments)
        (path / "trainer.json").write_text(json.dumps({
            "cursor": self.cursor, "updates": self.updates, "dtypes": dtypes,
        }))

    def restore(self, path: Path):
        from mlx.utils import tree_unflatten

        info = json.loads((path / "trainer.json").read_text())
        self.model.load_weights(str(path / "adapter.safetensors"), strict=False)
        moments = self.mx.load(str(path / "optimizer.safetensors"))
        if set(moments) != set(info["dtypes"]):
            raise ValueError("optimizer checkpoint keys differ from its manifest")
        self.optimizer.state = tree_unflatten([
            (key, value.astype(getattr(self.mx, info["dtypes"][key])))
            for key, value in moments.items()
        ])
        # Flattening omits empty frozen-module containers. Rebuild those using
        # the public init API while retaining all restored nonempty moments.
        self.optimizer.init(self.model.trainable_parameters())
        self.mx.eval(self.model.parameters(), self.optimizer.state)
        self.cursor, self.updates = info["cursor"], info["updates"]
        self._compile_step()

    def _compile_step(self):
        self._compiled_step = None
        if not (self.plan["pack_sequences"] and self.spec["accumulation"] == 1
                and self.spec["device"] == "gpu" and self.spec.get("compile_step", True)):
            return
        state = [self.model.state, self.optimizer.state]
        clip = self.plan["recipe"]["max_grad_norm"]

        @partial(self.mx.compile, inputs=state, outputs=state)
        def fused(tokens, lengths):
            (loss, tokens_used), grad = self.loss_and_grad(self.model, tokens, lengths)
            grad, norm = self.optim.clip_grad_norm(grad, math.inf if clip is None else clip)
            self.optimizer.update(self.model, grad)
            return loss, tokens_used, norm

        self._compiled_step = fused
