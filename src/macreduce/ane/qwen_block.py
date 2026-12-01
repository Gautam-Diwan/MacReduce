"""
One Qwen3 decoder block written in aneforge ops, plus the host data it is built from.

This is the Neural Engine's copy of the block math in ``mlx_lm.models.qwen3``,
so changes to one must be checked against the other and against the CPU
reference. The frozen base comes from the MLX 4-bit weights, dequantized
here, so the Neural Engine and the GPU clients train against the same base.
Each projection adds a rank-r LoRA update whose factors are live program
inputs, fed in ``FACTORS`` order.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

PROJECTIONS = (
    ("self_attn", "q_proj"),
    ("self_attn", "k_proj"),
    ("self_attn", "v_proj"),
    ("self_attn", "o_proj"),
    ("mlp", "gate_proj"),
    ("mlp", "up_proj"),
    ("mlp", "down_proj"),
)
# The LoRA inputs of one block, in feed order.
FACTORS = tuple(f"{name}.{part}" for _parent, name in PROJECTIONS for part in ("lora_a", "lora_b"))


def layer_spec(layer) -> dict:
    """The baked weights, norms, LoRA scales, and LoRA shapes of one MLX decoder block."""
    weights = {}
    scales = []
    shapes = []
    names = ("q", "k", "v", "o", "gate", "up", "down")
    for name, proj in zip(names, projections(layer), strict=False):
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


def projections(layer):
    found = []
    for parent, name in PROJECTIONS:
        module = getattr(layer, parent)
        found.append(getattr(module, name))
    return found


def lora_leaves(layers):
    """The LoRA factors of ``layers`` as MLX arrays, in the order the programs take them."""
    leaves = []
    for layer in layers:
        for proj in projections(layer):
            leaves.append(proj.lora_a)
            leaves.append(proj.lora_b)
    return leaves


def decoder_graph(hidden, mask, loras, specs, cfg, cos, sin):
    """Chain the blocks in ``specs`` on aneforge tensors; every LoRA input must be consumed."""
    cursor = 0
    value = hidden
    for spec in specs:
        value, cursor = _block(value, mask, loras, cursor, spec, cfg, cos, sin)
    if cursor != len(loras):
        raise RuntimeError("LoRA inputs were not consumed by the suffix")
    return value


def rope_tables(sequence: int, head_dim: int, base: float, scaling):
    import aneforge as af

    return af.llm.rope_tables(sequence, head_dim, base=base, scaling=scaling)


def attention_mask(length: int, sequence: int) -> np.ndarray:
    """Causal mask over ``sequence`` positions that also hides every key after ``length``."""
    mask = np.triu(np.full((sequence, sequence), -1e4, np.float32), 1)
    if length < sequence:
        mask[:, length:] = -1e4
    return mask


@lru_cache(maxsize=64)
def mask_for(length: int, sequence: int) -> np.ndarray:
    """A shared, read-only copy of ``attention_mask``; rows of one length reuse it."""
    mask = attention_mask(length, sequence)
    mask.flags.writeable = False
    return mask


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
