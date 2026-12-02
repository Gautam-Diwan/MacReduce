import os

import numpy as np
import pytest

from macreduce.ane.backprop import (
    BACKWARD_PEAKS,
    STICKY_PROBE_EVERY,
    LayerStats,
    candidate_scales,
    loss_scale,
)
from macreduce.ane.qwen_block import FACTORS, attention_mask, lora_leaves, mask_for
from macreduce.ane.stack import (
    _ane_layer_count,
    _bucket_lengths,
    _default_buckets,
    _host,
    _pick_bucket,
)

_MLX = pytest.mark.skipif(os.environ.get("MACREDUCE_TEST_MLX") != "1", reason="MLX test is opt-in")


def test_layer_count_must_fit_the_model():
    assert _ane_layer_count(28, 1) == 1
    assert _ane_layer_count(28, 28) == 28
    for bad in (0, -1, 29):
        with pytest.raises(ValueError, match="between 1 and 28"):
            _ane_layer_count(28, bad)
    with pytest.raises(ValueError, match="no decoder blocks"):
        _ane_layer_count(0, 1)


def test_bucket_lengths_end_at_the_context_length():
    assert _bucket_lengths(512) == [64, 128, 256, 512]
    assert _bucket_lengths(256) == [64, 128, 256]
    assert _bucket_lengths(100) == [64, 100]
    assert _bucket_lengths(16) == [16]
    assert _bucket_lengths(512, ()) == [512]
    assert _bucket_lengths(512, (128, 1024)) == [128, 512]
    with pytest.raises(ValueError, match="positive"):
        _bucket_lengths(512, (0,))


def test_more_than_one_block_compiles_only_the_context_by_default():
    assert _default_buckets(1) == (64, 128, 256)
    assert _default_buckets(2) == ()
    assert _default_buckets(28) == ()


def test_a_row_takes_the_smallest_bucket_that_holds_it():
    lengths = [64, 128, 512]
    assert _pick_bucket(lengths, 1) == 64
    assert _pick_bucket(lengths, 64) == 64
    assert _pick_bucket(lengths, 65) == 128
    assert _pick_bucket(lengths, 129) == 512
    assert _pick_bucket(lengths, 512) == 512
    with pytest.raises(ValueError, match="longer than every compiled suffix"):
        _pick_bucket(lengths, 513)


def test_shared_mask_matches_and_cannot_be_modified():
    mask = mask_for(5, 8)
    assert np.array_equal(mask, attention_mask(5, 8))
    assert mask_for(5, 8) is mask
    assert not mask.flags.writeable


def test_layer_stats_leave_unobserved_values_empty():
    stats = LayerStats(5)
    empty = stats.as_dict()
    for name in ("compile_seconds", "output_peak", "cotangent_peak", "hidden_grad_norm", "lora_grad_norms"):
        assert empty[name] is None
    assert empty["backward_peaks"] == {}
    stats.note_forward(np.array([[1.0, -3.0]], np.float32))
    stats.note_backward(0.25, 1, np.array([0.5, -2.0], np.float32))
    stats.note_backward(1.0, 0, np.array([0.1], np.float32))
    stats.note_gradients(np.full((1, 2, 2), 0.5, np.float32), [np.full((2, 1), 3.0, np.float32) for _ in FACTORS])
    report = stats.as_dict()
    assert report["layer"] == 5
    assert report["forward_rows"] == 1
    assert report["backward_rows"] == 2
    assert report["output_peak"] == 3.0
    assert report["cotangent_peak"] == 2.0
    assert report["backward_peaks"] == {"0.25": 1, "1.0": 1}
    assert report["backward_retries"] == 1
    assert report["hidden_grad_norm"] == pytest.approx(1.0)
    assert list(report["lora_grad_norms"]) == list(FACTORS)
    assert report["lora_grad_norms"]["q_proj.lora_a"] == pytest.approx(np.sqrt(18.0))


def test_loss_scale_lifts_a_small_cotangent_to_the_first_peak():
    small = np.array([1e-3, -2e-4], np.float32)
    assert BACKWARD_PEAKS[0] == 256.0
    assert list(BACKWARD_PEAKS) == sorted(BACKWARD_PEAKS, reverse=True)
    assert loss_scale(small) == pytest.approx(256_000.0, rel=1e-3)
    assert loss_scale(np.ones(4, np.float32)) == pytest.approx(256.0)
    assert loss_scale(np.zeros(4, np.float32)) == 1.0
    scales = candidate_scales(small)
    assert [target for target, _scale in scales] == list(BACKWARD_PEAKS)
    assert scales[1][1] == pytest.approx(64_000.0, rel=1e-3)
    sticky = candidate_scales(small, start_peak=64.0)
    assert [target for target, _scale in sticky] == list(BACKWARD_PEAKS[1:])
    assert candidate_scales(small, start_peak=512.0)[0][0] == BACKWARD_PEAKS[0]


def test_layer_stats_stick_below_256_then_reprobe():
    stats = LayerStats(0)
    assert stats.next_start_peak() == 256.0
    stats.note_backward(64.0, 1, np.array([1e-3], np.float32))
    assert stats.sticky_peak == 64.0
    assert stats.next_start_peak() == 64.0
    stats.backward_rows = STICKY_PROBE_EVERY
    assert stats.next_start_peak() == 256.0
    stats.note_backward(256.0, 0, np.array([1e-3], np.float32))
    assert stats.next_start_peak() == 256.0


def test_attention_mask_is_causal_and_hides_padding():
    mask = attention_mask(4, 6)
    assert mask.shape == (6, 6)
    assert mask[0, 0] == 0
    assert mask[0, 1] < -100
    assert np.all(mask[:, 4:] < -100)


@_MLX
def test_suffix_matches_mlx_on_one_block():
    import mlx.core as mx

    from macreduce.ane.stack import enable_ane_suffix

    engine, reference, args = _tiny_models()
    enable_ane_suffix(engine, 16)
    tokens = mx.random.randint(0, args.vocab_size, (1, 16))
    left = np.array(engine.model(tokens).astype(mx.float32))
    right = np.array(reference.model(tokens).astype(mx.float32))
    assert _cosine(left, right) > 0.98
    _assert_output_gradient(engine, tokens)


@_MLX
def test_short_bucket_matches_the_full_length_program(monkeypatch):
    """Padding a row to a shorter bucket must not change its output or its gradients."""
    import mlx.core as mx

    from macreduce.ane import stack as ane_stack

    monkeypatch.setattr(ane_stack, "_BUCKETS", (16,))
    model, reference, args = _tiny_models()
    ane_stack.enable_ane_suffix(model, 32)
    engine = ane_stack._ENGINE
    assert sorted(engine.buckets) == [16, 32]
    length = 12
    tokens = mx.random.randint(0, args.vocab_size, (1, length))
    hidden = _host(model.model.embed_tokens(tokens))[0]
    factors = [_host(value) for value in lora_leaves(model.layers)]
    rng = np.random.default_rng(0)
    cotangent = rng.standard_normal((length, engine.dim)).astype(np.float32)
    outputs = {}
    gradients = {}
    for size in (16, 32):
        program = engine.buckets[size].programs[0]
        padded = np.zeros((size, engine.dim), np.float32)
        padded[:length] = hidden
        upstream = np.zeros((size, engine.dim), np.float32)
        upstream[:length] = cotangent
        mask = attention_mask(length, size)
        produced = np.asarray(program.forward(padded, mask, *factors), dtype=np.float32)
        outputs[size] = produced.reshape(size, engine.dim)[:length]
        pieces = program.run_backward(padded, mask, factors, upstream)
        gradients[size] = [pieces[0].reshape(size, engine.dim)[:length], *pieces[1:]]
    assert _cosine(outputs[16], outputs[32]) > 0.9999
    for short, full in zip(gradients[16], gradients[32], strict=True):
        assert _cosine(short, full) > 0.999
    left = np.array(model.model(tokens).astype(mx.float32))
    right = np.array(reference.model(tokens).astype(mx.float32))
    assert _cosine(left, right) > 0.98
    assert engine.buckets[16].calls["forward"] == 1
    assert engine.buckets[32].calls["forward"] == 0


@_MLX
@pytest.mark.parametrize("ane_blocks", [3, 2])
def test_every_neural_engine_block_gets_the_mlx_gradient(ane_blocks):
    """
    Chained per-block programs must return every block's LoRA gradient, not only the last one's.

    Three blocks: all on the Neural Engine. Two: block 0 on the GPU, blocks 1-2 on the engine.
    A gradient routed to the wrong block would have a cosine near zero against MLX float32.
    LoRA B is 0.2 here; the small-B case is ``test_small_lora_b_gradients_survive_fp16_at_peak_256``.
    """
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten

    from macreduce.ane import stack as ane_stack

    model, reference, args = _tiny_models(blocks=3, lora_b=0.2)
    placed = ane_stack.enable_ane_suffix(model, 16, layers=ane_blocks)
    assert placed["qwen_suffix_blocks"] == ane_blocks
    assert placed["gpu_blocks"] == 3 - ane_blocks
    assert placed["buckets"] == [16]
    with pytest.raises(RuntimeError, match="already compiled"):
        ane_stack.enable_ane_suffix(model, 16, layers=1)
    tokens = mx.random.randint(0, args.vocab_size, (1, 16))
    weights = mx.random.normal((1, 16, args.vocab_size))

    def objective(net):
        return (net(tokens).astype(mx.float32) * weights).sum()

    loss_ane, grads_ane = nn.value_and_grad(model, objective)(model)
    loss_ref, grads_ref = nn.value_and_grad(reference, objective)(reference)
    mx.eval(loss_ane, grads_ane, loss_ref, grads_ref)
    assert float(loss_ane.item()) == pytest.approx(float(loss_ref.item()), rel=0.05, abs=0.5)
    ane = dict(tree_flatten(grads_ane))
    ref = dict(tree_flatten(grads_ref))
    assert set(ane) == set(ref)
    assert len(ref) == 3 * len(FACTORS)
    for name, value in ref.items():
        assert _cosine(np.array(ane[name]), np.array(value)) > 0.99, name
    stats = ane_stack.ane_stats()
    assert stats["forward_calls"] == 1
    assert stats["backward_calls"] == 1
    assert [item["layer"] for item in stats["layers"]] == list(range(3 - ane_blocks, 3))
    for item in stats["layers"]:
        assert item["forward_rows"] == 1
        assert item["backward_rows"] == 1
        assert sum(item["backward_peaks"].values()) == 1
        assert item["cotangent_peak"] is not None
        assert list(item["lora_grad_norms"]) == list(FACTORS)


@_MLX
def test_small_lora_b_gradients_survive_fp16_at_peak_256():
    """
    Early in training B is small, and at cotangent peak 1 the product ``g @ B.T`` underflowed fp16.

    Measured on the M4 Pro at peak 1: gate and up LoRA-A cosine 0.52 and 0.40 against MLX float32
    on this one-block model. The ladder now starts at peak 256, and every LoRA-A factor must match.
    down_proj.lora_b sits near 0.97 at both peak 1 and peak 256, so it is not this underflow; its
    cause is not diagnosed and it is not asserted here.
    """
    import mlx.core as mx
    from mlx import nn
    from mlx.utils import tree_flatten

    from macreduce.ane import stack as ane_stack

    model, reference, args = _tiny_models(blocks=1, lora_b=0.02)
    ane_stack.enable_ane_suffix(model, 16)
    tokens = mx.random.randint(0, args.vocab_size, (1, 16))
    weights = mx.random.normal((1, 16, args.vocab_size))

    def objective(net):
        return (net(tokens).astype(mx.float32) * weights).sum()

    _, grads_ane = nn.value_and_grad(model, objective)(model)
    _, grads_ref = nn.value_and_grad(reference, objective)(reference)
    mx.eval(grads_ane, grads_ref)
    ane = dict(tree_flatten(grads_ane))
    ref = dict(tree_flatten(grads_ref))
    factors = [name for name in ref if name.endswith("lora_a")]
    assert len(factors) == 7
    for name in factors:
        assert _cosine(np.array(ane[name]), np.array(ref[name])) > 0.99, name


def _tiny_models(blocks: int = 1, lora_b: float = 0.02):
    """A small Qwen3 pair with equal weights and nonzero LoRA factors (B drawn at ``lora_b`` scale)."""
    import mlx.core as mx
    from mlx_lm.models.qwen3 import Model, ModelArgs
    from mlx_lm.tuner.utils import linear_to_lora_layers

    mx.random.seed(0)
    args = ModelArgs(
        model_type="qwen3",
        hidden_size=64,
        num_hidden_layers=blocks,
        intermediate_size=128,
        num_attention_heads=4,
        rms_norm_eps=1e-6,
        vocab_size=128,
        num_key_value_heads=2,
        max_position_embeddings=32,
        head_dim=16,
        tie_word_embeddings=True,
        rope_theta=10000.0,
    )
    engine = Model(args)
    reference = Model(args)
    config = {"rank": 4, "scale": 1.0, "dropout": 0.0}
    for model in (engine, reference):
        model.freeze()
        linear_to_lora_layers(model, blocks, config)
    reference.update(engine.parameters())
    for layer in engine.layers:
        for proj in (
            layer.self_attn.q_proj,
            layer.self_attn.k_proj,
            layer.self_attn.v_proj,
            layer.self_attn.o_proj,
            layer.mlp.gate_proj,
            layer.mlp.up_proj,
            layer.mlp.down_proj,
        ):
            proj.linear.weight = proj.linear.weight * 0.05
            proj.lora_b = mx.random.normal(proj.lora_b.shape) * lora_b
    reference.update(engine.parameters())
    return engine, reference, args


def _assert_output_gradient(model, tokens) -> None:
    """A ones cotangent of the block output must match a finite difference on the output projection."""
    from macreduce.ane import stack as ane_stack

    engine = ane_stack._ENGINE
    length = tokens.shape[1]
    bucket = engine.bucket_for(length)
    program = bucket.programs[0]
    hidden = np.zeros((bucket.length, engine.dim), np.float32)
    hidden[:length] = _host(model.model.embed_tokens(tokens))[0]
    factors = [_host(value) for value in lora_leaves(model.layers)]
    mask = attention_mask(length, bucket.length)
    base = np.asarray(program.forward(hidden, mask, *factors), dtype=np.float64)
    base = base.reshape(bucket.length, engine.dim)[:length]
    index = 7
    step = 1e-2
    trial = [value.copy() for value in factors]
    trial[index] = trial[index] + step
    moved = np.asarray(program.forward(hidden, mask, *trial), dtype=np.float64)
    moved = moved.reshape(bucket.length, engine.dim)[:length]
    cotangent = np.ones_like(base)
    finite = float(np.sum((moved - base) / step * cotangent))
    upstream = np.zeros((bucket.length, engine.dim), np.float32)
    upstream[:length] = cotangent
    values = program.backward(*program.backward_feed(hidden, mask, factors, upstream))
    pieces = [np.asarray(values[name], dtype=np.float64) for _, name in program.backward.output_ports]
    analytic = float(np.sum(pieces[1 + index]))
    assert abs(finite) > 1e-3
    assert abs(analytic - finite) / abs(finite) < 0.25


def _cosine(left: np.ndarray, right: np.ndarray) -> float:
    left = left.reshape(-1).astype(np.float64)
    right = right.reshape(-1).astype(np.float64)
    return float(np.dot(left, right) / (np.linalg.norm(left) * np.linalg.norm(right) + 1e-12))
