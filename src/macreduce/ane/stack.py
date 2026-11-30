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
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from functools import lru_cache

import numpy as np

from .forge import ANE_MASK

_ENGINE = None
_ORIGINAL = None
_PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)
# The LoRA inputs of one block, in feed order.
_FACTORS = tuple(f"{name}.{part}" for _parent, name in _PROJECTIONS for part in ("lora_a", "lora_b"))
# Shorter compiled lengths for a single block. max_seq_length is always compiled as the last bucket.
_BUCKETS = (64, 128, 256)


@dataclass
class _Program:
    """The forward and backward programs of one decoder block at one padded length."""

    forward: object = None
    backward: object = None
    bwd_hidden: object = None
    bwd_mask: object = None
    bwd_loras: tuple = ()
    bwd_upstream: object = None

    def release(self) -> None:
        _release(self.forward)
        _release(self.backward)
        self.forward = None
        self.backward = None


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


@dataclass
class _LayerStats:
    """
    Telemetry for one Neural Engine block.

    A value that has not been observed stays ``None``; it is never reported as zero.
    Peaks cover real tokens only, not the padded tail. Gradient norms are those of
    the most recent backward call, summed over its rows.
    """

    layer: int
    compile_seconds: float | None = None
    forward_rows: int = 0
    backward_rows: int = 0
    backward_peaks: dict = field(default_factory=dict)
    backward_retries: int = 0
    output_peak: float | None = None
    cotangent_peak: float | None = None
    hidden_grad_norm: float | None = None
    lora_grad_norms: dict | None = None

    def note_forward(self, output: np.ndarray) -> None:
        self.forward_rows += 1
        self.output_peak = _running_max(self.output_peak, _peak(output))

    def note_backward(self, target: float, retries: int, upstream: np.ndarray) -> None:
        self.backward_rows += 1
        key = str(target)
        self.backward_peaks[key] = self.backward_peaks.get(key, 0) + 1
        self.backward_retries += int(retries)
        self.cotangent_peak = _running_max(self.cotangent_peak, _peak(upstream))

    def note_gradients(self, hidden: np.ndarray, factors: list[np.ndarray]) -> None:
        self.hidden_grad_norm = float(np.linalg.norm(hidden))
        self.lora_grad_norms = {
            name: float(np.linalg.norm(value)) for name, value in zip(_FACTORS, factors, strict=True)
        }

    def as_dict(self) -> dict:
        return asdict(self)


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
    }


def enable_ane_suffix(model, max_seq_length: int, *, layers: int = 1, buckets=None) -> dict:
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
        wanted = (count, int(max_seq_length), lengths)
        have = (existing.suffix_layers, existing.max_seq, existing.lengths)
        if wanted != have:
            msg = f"the neural engine stack is already compiled as {have}, not {wanted}"
            raise RuntimeError(msg)
        return ane_stats()
    engine = SuffixEngine(model, max_seq_length, count, lengths)
    engine.compile()
    _ENGINE = engine
    inner._ane_stack = engine
    _patch_qwen()
    return ane_stats()


class SuffixEngine:
    """A forward and a backward program per trailing decoder block, per sequence bucket."""

    def __init__(self, model, max_seq_length: int, layers: int = 1, lengths=None):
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
        self.stats: list[_LayerStats] = []
        self.functions: list = []
        self.compile_seconds: float | None = None
        self.summary = ""
        self.calls = {"forward": 0, "backward": 0}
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
            hidden = function(hidden, *_lora_leaves([inner.layers[self.cut + offset]]))
        return inner.norm(hidden.astype(dtype))

    def _compile_layer(self, af, offset: int, layer) -> None:
        """Compile one block at every bucket. Only the full context is mandatory."""
        index = self.cut + offset
        spec = _layer_spec(layer)
        self.lora_shapes.append(spec["lora_shapes"])
        stats = _LayerStats(index)
        started = time.perf_counter()
        for length in sorted(self.buckets, reverse=True):
            try:
                program = self._compile_program(af, spec, length)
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

    def _compile_program(self, af, spec: dict, length: int) -> _Program:
        program = _Program()
        cos, sin = _rope(length, self.head_dim, self.rope_base, self.rope_scaling)
        try:
            hidden, mask, loras, _, out = self._tensors(af, spec, length, cos, sin, with_upstream=False)
            program.forward = af.compile(out)
            _require_ane(program.forward, "forward")
            hidden, mask, loras, upstream, out = self._tensors(af, spec, length, cos, sin, with_upstream=True)
            from aneforge.autograd import backward_from

            leaves = [hidden, *loras]
            grads = backward_from(upstream, out, leaves, stop=[*leaves, mask])
            from aneforge._compile import compile_multi

            program.backward = compile_multi([grads[leaf] for leaf in leaves])
            _require_ane(program.backward, "backward")
        except Exception:
            program.release()
            raise
        program.bwd_hidden = hidden
        program.bwd_mask = mask
        program.bwd_loras = tuple(loras)
        program.bwd_upstream = upstream
        return program

    def _tensors(self, af, spec: dict, length: int, cos, sin, *, with_upstream: bool):
        hidden = af.input((length, self.dim))
        mask = af.input((length, length))
        loras = [af.input(shape) for shape in spec["lora_shapes"]]
        out = _stack(hidden, mask, loras, [spec], self._block_cfg(), cos, sin)
        upstream = af.input(out.shape) if with_upstream else None
        return hidden, mask, loras, upstream, out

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
        mask = _mask_for(length, bucket.length)
        upstream = None if cotangent is None else _pad(_host(cotangent), bucket.length)
        rows = []
        accumulated = [np.zeros(shape, np.float32) for shape in shapes]
        for index in range(batch):
            feed = [padded[index], mask, *factors]
            if upstream is None:
                produced = self._engine_call(
                    "forward",
                    lambda feed=feed: np.asarray(program.forward(*feed), dtype=np.float32),
                )
                produced = produced.reshape(bucket.length, self.dim)
                stats.note_forward(produced[:length])
                rows.append(produced)
                continue
            pieces = self._engine_call(
                "backward",
                lambda index=index: self._run_backward(
                    program, padded[index], mask, factors, upstream[index], stats
                ),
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

    def _run_backward(self, program, row, mask, factors, upstream, stats=None):
        tried = []
        for target, scale in _candidate_scales(upstream):
            scaled = np.asarray(upstream * np.float32(scale), dtype=np.float32)
            if not np.isfinite(scaled).all():
                tried.append(target)
                continue
            try:
                values = program.backward(*self._backward_feed(program, row, mask, factors, scaled))
            except Exception:  # noqa: BLE001
                tried.append(target)
                continue
            pieces = [
                np.asarray(values[name], dtype=np.float32) / np.float32(scale)
                for _, name in program.backward.output_ports
            ]
            if all(np.isfinite(piece).all() for piece in pieces):
                layer = None if stats is None else stats.layer
                self._note_peak(target, layer)
                if stats is not None:
                    stats.note_backward(target, len(tried), upstream)
                return pieces
            tried.append(target)
        where = "" if stats is None else f" of block {stats.layer}"
        msg = f"neural engine backward{where} is not finite at peaks {tried}"
        raise RuntimeError(msg)

    def _note_peak(self, target: float, layer) -> None:
        if target == _BACKWARD_PEAKS[0]:
            return
        key = f"peak-{layer}-{target}"
        if key in self._reported:
            return
        self._reported.add(key)
        where = "" if layer is None else f" (block {layer})"
        print(f"neural engine backward peak {target}{where}", flush=True)

    def _backward_feed(self, program, row, mask, factors, upstream):
        known = {
            id(program.bwd_hidden): row,
            id(program.bwd_mask): mask,
            id(program.bwd_upstream): upstream,
        }
        for tensor, value in zip(program.bwd_loras, factors, strict=False):
            known[id(tensor)] = value
        feed = []
        for tensor in program.backward.input_tensors:
            if id(tensor) in known:
                feed.append(known[id(tensor)])
                continue
            value = np.asarray(tensor.attrs["value"], dtype=np.float32)
            feed.append(value.reshape(tensor.shape))
        return feed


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


def _running_max(current: float | None, value: float) -> float:
    return value if current is None else max(current, value)


def _peak(array: np.ndarray) -> float:
    return float(np.max(np.abs(array))) if array.size else 0.0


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


def _stack(hidden, mask, loras, specs, cfg, cos, sin):
    cursor = 0
    value = hidden
    for spec in specs:
        value, cursor = _block(value, mask, loras, cursor, spec, cfg, cos, sin)
    if cursor != len(loras):
        raise RuntimeError("LoRA inputs were not consumed by the suffix")
    return value


def _block(hidden, mask, loras, cursor, spec, cfg, cos, sin):
    import aneforge as af

    heads = cfg["heads"]
    kv_heads = cfg["kv_heads"]
    head_dim = cfg["head_dim"]
    seq = hidden.shape[0]
    groups = heads // kv_heads
    normed = hidden.rms_norm(spec["attn_norm"], cfg["eps"])
    query, cursor = _project(normed, spec["weights"]["q"], spec["scales"][0], loras, cursor)
    key, cursor = _project(normed, spec["weights"]["k"], spec["scales"][1], loras, cursor)
    value, cursor = _project(normed, spec["weights"]["v"], spec["scales"][2], loras, cursor)
    query = query.reshape(seq, heads, head_dim)
    key = key.reshape(seq, kv_heads, head_dim)
    value = value.reshape(seq, kv_heads, head_dim)
    query = query.reshape(seq * heads, head_dim).rms_norm(spec["q_norm"], cfg["eps"]).reshape(seq, heads, head_dim)
    key = key.reshape(seq * kv_heads, head_dim).rms_norm(spec["k_norm"], cfg["eps"]).reshape(seq, kv_heads, head_dim)
    query = query.transpose((1, 0, 2)).reshape(1, heads, seq, head_dim)
    key = key.transpose((1, 0, 2)).reshape(1, kv_heads, seq, head_dim)
    value = value.transpose((1, 0, 2)).reshape(1, kv_heads, seq, head_dim)
    query = af.llm.rope(query, cos, sin)
    key = af.llm.rope(key, cos, sin)
    key = _repeat_kv(key, groups)
    value = _repeat_kv(value, groups)
    scores = (query @ key.transpose((0, 1, 3, 2))) * (head_dim**-0.5) + mask
    mixed = (scores.softmax(-1) @ value).reshape(heads, seq, head_dim)
    mixed = mixed.transpose((1, 0, 2)).reshape(seq, heads * head_dim)
    attended, cursor = _project(mixed, spec["weights"]["o"], spec["scales"][3], loras, cursor)
    hidden = hidden + attended
    normed = hidden.rms_norm(spec["mlp_norm"], cfg["eps"])
    gate, cursor = _project(normed, spec["weights"]["gate"], spec["scales"][4], loras, cursor)
    up, cursor = _project(normed, spec["weights"]["up"], spec["scales"][5], loras, cursor)
    down, cursor = _project(gate.silu() * up, spec["weights"]["down"], spec["scales"][6], loras, cursor)
    return hidden + down, cursor


def _project(hidden, weight, scale, loras, cursor):
    left = loras[cursor]
    right = loras[cursor + 1]
    base = hidden.linear(weight)
    update = ((hidden @ left) @ right) * float(scale)
    return base + update, cursor + 2


def _repeat_kv(key, groups: int):
    if groups == 1:
        return key
    _batch, kv_heads, seq, head_dim = key.shape
    matrix = np.repeat(np.eye(kv_heads, dtype=np.float16), groups, axis=0)
    mixed = key.reshape(kv_heads, seq, head_dim).transpose((1, 2, 0)).linear(matrix)
    return mixed.transpose((2, 0, 1)).reshape(1, kv_heads * groups, seq, head_dim)


def _layer_spec(layer) -> dict:
    weights = {}
    scales = []
    shapes = []
    names = ("q", "k", "v", "o", "gate", "up", "down")
    for name, proj in zip(names, _projections(layer), strict=False):
        weights[name] = _dense(proj)
        scales.append(float(proj.scale))
        shapes.append(tuple(int(dim) for dim in proj.lora_a.shape))
        shapes.append(tuple(int(dim) for dim in proj.lora_b.shape))
    return {
        "weights": weights,
        "scales": scales,
        "lora_shapes": shapes,
        "attn_norm": _vector(layer.input_layernorm.weight),
        "mlp_norm": _vector(layer.post_attention_layernorm.weight),
        "q_norm": _vector(layer.self_attn.q_norm.weight),
        "k_norm": _vector(layer.self_attn.k_norm.weight),
    }


def _projections(layer):
    found = []
    for parent, name in _PROJECTIONS:
        module = getattr(layer, parent)
        found.append(getattr(module, name))
    return found


def _lora_leaves(layers):
    leaves = []
    for layer in layers:
        for proj in _projections(layer):
            leaves.append(proj.lora_a)
            leaves.append(proj.lora_b)
    return leaves


def _dense(proj) -> np.ndarray:
    import mlx.core as mx

    linear = proj.linear if hasattr(proj, "linear") else proj
    if hasattr(linear, "scales"):
        weight = mx.dequantize(
            linear.weight,
            scales=linear.scales,
            biases=getattr(linear, "biases", None),
            group_size=linear.group_size,
            bits=linear.bits,
            mode=linear.mode,
        )
    else:
        weight = linear.weight
    return _vector(weight)


def _vector(array) -> np.ndarray:
    import mlx.core as mx

    mx.eval(array)
    return np.ascontiguousarray(np.array(array.astype(mx.float32), copy=True))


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


_BACKWARD_PEAKS = (1.0, 0.25, 0.0625, 0.015625)


def _candidate_scales(upstream: np.ndarray) -> list[tuple[float, float]]:
    """
    Scales that bring the cotangent peak down this ladder.

    A WikiText cotangent on block 27 peaks near 1e-3. Left there, the fp16
    query gradient pointed the wrong way. Peak 1 matched float32, and peak
    0.25 did too. Peak 16 overflowed, and a later training batch overflowed
    at peak 1, so the backward tries the smaller peaks before it gives up.
    """
    if upstream.size == 0:
        return [(1.0, 1.0)]
    peak = float(np.max(np.abs(upstream)))
    if not np.isfinite(peak):
        raise RuntimeError("neural engine cotangent is not finite")
    if peak == 0.0:
        return [(1.0, 1.0)]
    return [(target, target / peak) for target in _BACKWARD_PEAKS]


def _loss_scale(upstream: np.ndarray) -> float:
    """The first backward scale, which targets a cotangent peak of 1."""
    return _candidate_scales(upstream)[0][1]


def _attention_mask(length: int, sequence: int) -> np.ndarray:
    mask = np.triu(np.full((sequence, sequence), -1e4, np.float32), 1)
    if length < sequence:
        mask[:, length:] = -1e4
    return mask


@lru_cache(maxsize=64)
def _mask_for(length: int, sequence: int) -> np.ndarray:
    """A shared, read-only copy of ``_attention_mask``; rows of one length reuse it."""
    mask = _attention_mask(length, sequence)
    mask.flags.writeable = False
    return mask


def _rope(sequence: int, head_dim: int, base: float, scaling):
    import aneforge as af

    return af.llm.rope_tables(sequence, head_dim, base=base, scaling=scaling)


def _require_ane(program, kind: str) -> None:
    masks = _device_masks(program)
    if not masks or any(mask != ANE_MASK for mask in masks):
        msg = f"{kind} program compiled off the Neural Engine: {[hex(item) for item in masks]}"
        raise RuntimeError(msg)


def _device_masks(program) -> list[int]:
    compiled = getattr(program, "_prog", None)
    if compiled is None:
        compiled = getattr(program, "prog", None)
    if compiled is not None and hasattr(compiled, "_device_mask"):
        return [int(compiled._device_mask)]
    masks = []
    for stage in getattr(program, "_stages", ()):
        inner = stage.get("prog") if isinstance(stage, dict) else None
        if inner is not None and hasattr(inner, "_device_mask"):
            masks.append(int(inner._device_mask))
    return masks


def _release(program) -> None:
    if program is None:
        return
    try:
        program.release()
    except Exception:  # noqa: BLE001
        return
