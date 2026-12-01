"""
Trailing Qwen decoder blocks on the Neural Engine, one compiled program per block.

A rank-8 product is under the engine's dispatch floor, and one call per
linear flushes the GPU graph. This path compiles each trailing decoder block
into its own forward and backward program: the frozen base is baked, and the
LoRA factors are the live inputs. Blocks before the cut stay 4-bit QLoRA on
the GPU. Embedding, the final norm, and the head stay on the GPU. A program
whose device mask is not ``0x4`` raises, and every requested block must
compile: nothing falls back to fewer blocks.

Each Neural Engine block is its own ``mx.custom_function``, chained in a
Python loop. MLX autograd then hands block i's backward the input block i saw
and the cotangent from block i+1, so no activations are cached here. The
hidden state stays float32 between Neural Engine blocks and is cast back to
the model dtype after the last one.

Every block is compiled once per sequence bucket. A row is padded only to the
smallest bucket that holds it. One block also compiles 64/128/256 because most
unpacked WikiText rows are short. More blocks compile only the full context by
default: each bucket adds a forward and a backward program per block, and
federation rows are packed to the full context.

This module places the blocks and connects them to MLX. The block math is in
``qwen_block``; compiling and running one block's programs, including the
backward's fp16 cotangent scaling, is in ``backprop``.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .backprop import BlockProgram, LayerStats
from .forge import ANE_MASK
from .qwen_block import layer_spec, lora_leaves, mask_for, rope_tables

_ENGINE = None
_ORIGINAL = None
# Shorter compiled lengths for a single block. max_seq_length is always compiled as the last bucket.
_BUCKETS = (64, 128, 256)


@dataclass
class _Bucket:
    """One padded sequence length: a program per Neural Engine block, in block order."""

    length: int
    programs: list = field(default_factory=list)
    calls: dict = field(default_factory=lambda: {"forward": 0, "backward": 0})

    def release(self) -> None:
        for program in self.programs:
            program.release()
        self.programs = []


def ane_stats() -> dict:
    engine = _ENGINE
    if engine is None:
        return {"status": "absent", "qwen_suffix_blocks": 0}
    return {
        "status": "ok",
        "qwen_suffix_blocks": engine.suffix_layers,
        "gpu_blocks": engine.cut,
        "sequence": engine.max_seq,
        "buckets": sorted(engine.buckets),
        "bucket_calls": {str(length): dict(bucket.calls) for length, bucket in sorted(engine.buckets.items())},
        "device_mask": hex(ANE_MASK),
        "forward_calls": engine.calls["forward"],
        "backward_calls": engine.calls["backward"],
        "compile_seconds": engine.compile_seconds,
        "layers": [stats.as_dict() for stats in engine.stats],
        "summary": engine.summary,
        "ane_compress": engine.compress,
    }


def enable_ane_suffix(model, max_seq_length: int, *, layers: int = 1, buckets=None,
                      compress: str | None = None) -> dict:
    """
    Compile the last ``layers`` decoder blocks for the Neural Engine and patch Qwen.

    ``buckets`` lists shorter padded lengths to compile beside ``max_seq_length``.
    ``None`` keeps 64/128/256 for one block and only ``max_seq_length`` for more.
    """
    global _ENGINE  # noqa: PLW0603
    if max_seq_length < 2:
        raise ValueError("max sequence length must be at least 2")
    inner = getattr(model, "model", None)
    if inner is None or type(inner).__name__ != "Qwen3Model":
        raise RuntimeError("the GPU plus Neural Engine path expects a Qwen3 model")
    count = _ane_layer_count(len(model.layers), layers)
    shorter = _default_buckets(count) if buckets is None else tuple(buckets)
    lengths = _bucket_lengths(int(max_seq_length), shorter)
    existing = getattr(inner, "_ane_stack", None)
    if existing is not None:
        wanted = (count, int(max_seq_length), lengths, compress)
        have = (existing.suffix_layers, existing.max_seq, existing.lengths, existing.compress)
        if wanted != have:
            msg = f"the neural engine stack is already compiled as {have}, not {wanted}"
            raise RuntimeError(msg)
        return ane_stats()
    engine = SuffixEngine(model, max_seq_length, count, lengths, compress=compress)
    engine.compile()
    _ENGINE = engine
    inner._ane_stack = engine
    _patch_qwen()
    return ane_stats()


class SuffixEngine:
    """A forward and a backward program per trailing decoder block, per sequence bucket."""

    def __init__(self, model, max_seq_length: int, layers: int = 1, lengths=None,
                 compress: str | None = None):
        args = model.model.args
        self.model = model
        self.max_seq = int(max_seq_length)
        self.n_layers = len(model.layers)
        self.dim = int(args.hidden_size)
        self.heads = int(args.num_attention_heads)
        self.kv_heads = int(args.num_key_value_heads)
        self.head_dim = int(args.head_dim)
        self.ffn = int(args.intermediate_size)
        self.eps = float(args.rms_norm_eps)
        self.rope_base = float(args.rope_theta)
        scaling = args.rope_scaling
        self.rope_scaling = scaling if isinstance(scaling, dict) and scaling.get("rope_type") == "llama3" else None
        self.suffix_layers = _ane_layer_count(self.n_layers, layers)
        self.cut = self.n_layers - self.suffix_layers
        if lengths is None:
            lengths = _bucket_lengths(self.max_seq, _default_buckets(self.suffix_layers))
        self.lengths = list(lengths)
        self.buckets: dict[int, _Bucket] = {}
        self.lora_shapes: list[list[tuple[int, ...]]] = []
        self.stats: list[LayerStats] = []
        self.functions: list = []
        self.compile_seconds: float | None = None
        self.summary = ""
        self.calls = {"forward": 0, "backward": 0}
        self.compress = compress
        self._reported: set[str] = set()

    def compile(self) -> None:
        import aneforge as af

        first = self.cut
        last = self.n_layers - 1
        blocks = f"block {first}" if first == last else f"blocks {first}-{last}"
        print(
            f"compiling neural engine stack: {self.suffix_layers} {blocks}, sequences {_lengths_text(self.lengths)}",
            flush=True,
        )
        self.buckets = {length: _Bucket(length) for length in self.lengths}
        started = time.perf_counter()
        try:
            for offset, layer in enumerate(self.model.layers[self.cut :]):
                self._compile_layer(af, offset, layer)
        except Exception:
            self._release_buckets()
            raise
        self.compile_seconds = time.perf_counter() - started
        self.functions = [_layer_function(self, offset) for offset in range(self.suffix_layers)]
        self.summary = _summary(self.cut, self.n_layers, sorted(self.buckets))

    def bucket_for(self, length: int) -> _Bucket:
        """The compiled bucket a row of ``length`` tokens is padded to."""
        return self.buckets[_pick_bucket(sorted(self.buckets), length)]

    def _release_buckets(self) -> None:
        for bucket in self.buckets.values():
            bucket.release()
        self.buckets = {}

    def forward(self, offset: int, hidden, loras):
        return self._rows(offset, hidden, loras, None)

    def backward(self, offset: int, hidden, loras, cotangent):
        return self._rows(offset, hidden, loras, cotangent)

    def _engine_call(self, kind: str, fn):
        started = time.perf_counter()
        value = fn()
        if kind not in self._reported:
            self._reported.add(kind)
            elapsed = (time.perf_counter() - started) * 1e3
            print(f"neural engine block {kind} {elapsed:.1f} ms", flush=True)
        return value

    def run_model(self, inner, inputs, input_embeddings):
        from mlx_lm.models.base import create_attention_mask

        hidden = input_embeddings if input_embeddings is not None else inner.embed_tokens(inputs)
        mask = create_attention_mask(hidden, None)
        for layer in inner.layers[: self.cut]:
            hidden = layer(hidden, mask, None)
        dtype = hidden.dtype
        for offset, function in enumerate(self.functions):
            hidden = function(hidden, *lora_leaves([inner.layers[self.cut + offset]]))
        return inner.norm(hidden.astype(dtype))

    def _compile_layer(self, af, offset: int, layer) -> None:
        """Compile one block at every bucket. Only the full context is mandatory."""
        index = self.cut + offset
        spec = layer_spec(layer)
        self.lora_shapes.append(spec["lora_shapes"])
        stats = LayerStats(index)
        started = time.perf_counter()
        for length in sorted(self.buckets, reverse=True):
            try:
                cos, sin = rope_tables(length, self.head_dim, self.rope_base, self.rope_scaling)
                program = BlockProgram.build(
                    af, spec, length, self.dim, self._block_cfg(), cos, sin,
                    compress=self.compress)
            except Exception as exc:
                if length == self.max_seq:
                    msg = (
                        f"block {index} did not compile for the neural engine at sequence {length}: "
                        f"{type(exc).__name__}: {exc}"
                    )
                    raise RuntimeError(msg) from exc
                # A shorter bucket must exist for every block, so it is dropped for all of them;
                # its rows still run on the Neural Engine, padded to the next bucket up.
                print(
                    f"neural engine stack skipped sequence {length} "
                    f"(block {index}: {type(exc).__name__}: {exc})",
                    flush=True,
                )
                self.buckets.pop(length).release()
                continue
            self.buckets[length].programs.append(program)
        stats.compile_seconds = time.perf_counter() - started
        self.stats.append(stats)

    def _block_cfg(self) -> dict:
        return {
            "heads": self.heads,
            "kv_heads": self.kv_heads,
            "head_dim": self.head_dim,
            "eps": self.eps,
        }

    def _rows(self, offset: int, hidden, loras, cotangent):
        """Run one block over every row of a batch. Forward returns float32 for the next block."""
        import mlx.core as mx

        host = _host(hidden)
        batch, length, _dim = host.shape
        if length > self.max_seq:
            msg = f"sequence {length} is longer than the compiled stack {self.max_seq}"
            raise ValueError(msg)
        shapes = self.lora_shapes[offset]
        if len(loras) != len(shapes):
            msg = f"expected {len(shapes)} LoRA tensors, got {len(loras)}"
            raise RuntimeError(msg)
        bucket = self.bucket_for(length)
        program = bucket.programs[offset]
        stats = self.stats[offset]
        kind = "forward" if cotangent is None else "backward"
        if offset == 0:
            # Rows through the whole stack, counted once at its first block.
            bucket.calls[kind] += batch
            self.calls[kind] += batch
        padded = _pad(host, bucket.length)
        factors = [_host(value) for value in loras]
        mask = mask_for(length, bucket.length)
        upstream = None if cotangent is None else _pad(_host(cotangent), bucket.length)
        rows = []
        accumulated = [np.zeros(shape, np.float32) for shape in shapes]
        for index in range(batch):
            if upstream is None:
                produced = self._engine_call(
                    "forward",
                    lambda index=index: program.run_forward(padded[index], mask, factors),
                )
                produced = produced.reshape(bucket.length, self.dim)
                stats.note_forward(produced[:length])
                rows.append(produced)
                continue
            pieces = self._engine_call(
                "backward",
                lambda index=index: program.run_backward(padded[index], mask, factors, upstream[index], stats),
            )
            rows.append(pieces[0].reshape(bucket.length, self.dim))
            for slot, grad in enumerate(pieces[1:]):
                accumulated[slot] += grad.reshape(shapes[slot])
        stacked = np.stack(rows, axis=0)[:, :length]
        if cotangent is None:
            return mx.array(stacked)
        stats.note_gradients(stacked, accumulated)
        hidden_grad = mx.array(stacked).astype(hidden.dtype)
        grads = [mx.array(value).astype(source.dtype) for value, source in zip(accumulated, loras, strict=True)]
        return (hidden_grad, *grads)


def _layer_function(engine: SuffixEngine, offset: int):
    """One Neural Engine block as an MLX function whose VJP runs that block's backward program."""
    import mlx.core as mx

    @mx.custom_function
    def ane_block(hidden, *loras):
        return engine.forward(offset, hidden, loras)

    @ane_block.vjp
    def _ane_block_vjp(primals, cotangent, output):
        del output
        hidden, *loras = primals
        return engine.backward(offset, hidden, loras, cotangent)

    return ane_block


def _ane_layer_count(n_layers: int, layers: int) -> int:
    """How many trailing decoder blocks go on the Neural Engine. Every one of them must compile."""
    if n_layers < 1:
        raise ValueError("the model has no decoder blocks")
    count = int(layers)
    if not 1 <= count <= n_layers:
        msg = f"neural engine blocks must be between 1 and {n_layers}, got {layers}"
        raise ValueError(msg)
    return count


def _default_buckets(layers: int) -> tuple[int, ...]:
    """
    Shorter lengths to compile beside the full context.

    Every bucket adds a forward and a backward program per block. On this M4 one
    block took about 2.5 s to compile per bucket, and federation packs rows to
    the full context, so more than one block compiles only that length.
    """
    return tuple(_BUCKETS) if layers == 1 else ()


def _bucket_lengths(max_seq: int, shorter=None) -> list[int]:
    """The padded lengths to compile: each shorter bucket below ``max_seq``, then ``max_seq``."""
    if max_seq < 1:
        raise ValueError("max sequence length must be positive")
    shorter = _BUCKETS if shorter is None else shorter
    for length in shorter:
        if int(length) < 1:
            msg = f"bucket lengths must be positive, got {length}"
            raise ValueError(msg)
    return sorted({int(length) for length in shorter if int(length) < max_seq} | {max_seq})


def _pick_bucket(lengths: list[int], length: int) -> int:
    """The smallest compiled length that holds ``length`` tokens."""
    for candidate in sorted(lengths):
        if candidate >= length:
            return candidate
    msg = f"sequence {length} is longer than every compiled suffix {sorted(lengths)}"
    raise ValueError(msg)


def _lengths_text(lengths: list[int]) -> str:
    return "/".join(str(length) for length in sorted(lengths))


def _summary(cut: int, n_layers: int, lengths: list[int]) -> str:
    if cut == 0:
        ane = f"blocks 0-{n_layers - 1}"
    elif n_layers - cut == 1:
        ane = f"block {cut}"
    else:
        ane = f"blocks {cut}-{n_layers - 1}"
    sequence = _lengths_text(lengths)
    if cut == 0:
        return f"qwen {ane} on the neural engine, embedding and head on the gpu, sequence {sequence}"
    return (
        f"qwen blocks 0-{cut - 1} on the gpu, {ane} on the neural engine, sequence {sequence}"
    )


def _patch_qwen() -> None:
    global _ORIGINAL  # noqa: PLW0603
    from mlx_lm.models.qwen3 import Qwen3Model

    if getattr(Qwen3Model, "_macreduce_suffix", False):
        return
    _ORIGINAL = Qwen3Model.__call__

    def _call(self, inputs, cache=None, input_embeddings=None):
        engine = getattr(self, "_ane_stack", None)
        if engine is None:
            return _ORIGINAL(self, inputs, cache, input_embeddings)
        if cache is not None:
            raise RuntimeError("the neural engine stack is the training prefill, not a cached decode")
        return engine.run_model(self, inputs, input_embeddings)

    Qwen3Model.__call__ = _call
    Qwen3Model._macreduce_suffix = True


def _host(array) -> np.ndarray:
    import mlx.core as mx

    mx.eval(array)
    return np.array(array.astype(mx.float32), copy=True)


def _pad(array: np.ndarray, sequence: int) -> np.ndarray:
    length = array.shape[1]
    if length == sequence:
        return array
    pad = np.zeros((array.shape[0], sequence - length, array.shape[2]), np.float32)
    return np.concatenate([array, pad], axis=1)
