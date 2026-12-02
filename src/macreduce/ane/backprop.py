"""
Backpropagation through one decoder block on the Neural Engine.

``BlockProgram`` holds the two programs of one block at one padded length.
The forward program maps the block input to its output. The backward program
is generated at compile time by aneforge's ``backward_from`` from the same
block graph and compiled with ``compile_multi``. It takes only the block input,
the mask, the LoRA factors, and the upstream cotangent, so it recomputes the
forward internals itself, and it returns the input gradient plus one gradient
per LoRA factor. The frozen base gets no gradient.

The engine computes in fp16, so the host rescales each cotangent before the
backward call (``candidate_scales``) and divides the results back. An overflow
on this M4 shows up as inf (measured for add, multiply, matmul, and
reduce_sum), so a nonfinite result retries the next, smaller peak.
``LayerStats`` records which peaks were used and the last finite peak so the
next row can skip rungs that already overflowed. Any program whose device mask
is not ``0x4`` raises (``require_ane``).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from .forge import ANE_MASK
from .qwen_block import FACTORS, decoder_graph

BACKWARD_PEAKS = (256.0, 64.0, 16.0, 4.0, 1.0, 0.25, 0.0625, 0.015625)
STICKY_PROBE_EVERY = 32


def candidate_scales(
    upstream: np.ndarray, *, start_peak: float | None = None
) -> list[tuple[float, float]]:
    """
    Scales that bring the cotangent peak down this ladder.

    A WikiText cotangent on block 27 peaks near 1e-3. Left there, the fp16
    query gradient pointed the wrong way. Peak 1 was still too small for the
    LoRA-A gradient while B is small: the product ``g @ B.T`` underflowed.
    Measured on all 28 blocks of Qwen3-0.6B, ten steps into the baseline
    warmup, the LoRA-A cosine against float32 fell to -0.27 at peak 1 and
    stayed at or above 0.990 at peak 256. Peak 256 overflowed 1 to 5 of the 28
    blocks per 512-token row, and those blocks fell back one or two rungs. An
    older recipe (LoRA scale 20) overflowed at peak 16 and once at peak 1, so
    the ladder continues down to 1/64.

    The five-client split already started each call at 256 and still paid
    ~6300 retries because overflowing blocks retried 256 every row. After the
    first finite peak for a block, later calls start at that peak and re-probe
    256 every ``STICKY_PROBE_EVERY`` rows.
    """
    if upstream.size == 0:
        return [(1.0, 1.0)]
    peak = float(np.max(np.abs(upstream)))
    if not np.isfinite(peak):
        raise RuntimeError("neural engine cotangent is not finite")
    if peak == 0.0:
        return [(1.0, 1.0)]
    targets = BACKWARD_PEAKS
    if start_peak is not None:
        capped = tuple(target for target in BACKWARD_PEAKS if target <= start_peak)
        if capped:
            targets = capped
    return [(target, target / peak) for target in targets]


def loss_scale(upstream: np.ndarray) -> float:
    """The first backward scale, which targets the first peak of the ladder."""
    return candidate_scales(upstream)[0][1]


@dataclass
class LayerStats:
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
    sticky_peak: float | None = None
    output_peak: float | None = None
    cotangent_peak: float | None = None
    hidden_grad_norm: float | None = None
    lora_grad_norms: dict | None = None

    def next_start_peak(self) -> float:
        """First ladder peak to try; 256 until a block overflows, then sticky."""
        if self.sticky_peak is None:
            return BACKWARD_PEAKS[0]
        if self.backward_rows > 0 and self.backward_rows % STICKY_PROBE_EVERY == 0:
            return BACKWARD_PEAKS[0]
        return float(self.sticky_peak)

    def note_forward(self, output: np.ndarray) -> None:
        self.forward_rows += 1
        self.output_peak = _running_max(self.output_peak, _peak(output))

    def note_backward(self, target: float, retries: int, upstream: np.ndarray) -> None:
        key = str(target)
        if target != BACKWARD_PEAKS[0] and key not in self.backward_peaks:
            print(f"neural engine backward peak {target} (block {self.layer})", flush=True)
        self.backward_rows += 1
        self.backward_peaks[key] = self.backward_peaks.get(key, 0) + 1
        self.backward_retries += int(retries)
        self.sticky_peak = float(target)
        self.cotangent_peak = _running_max(self.cotangent_peak, _peak(upstream))

    def note_gradients(self, hidden: np.ndarray, factors: list[np.ndarray]) -> None:
        self.hidden_grad_norm = float(np.linalg.norm(hidden))
        self.lora_grad_norms = {
            name: float(np.linalg.norm(value)) for name, value in zip(FACTORS, factors, strict=True)
        }

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass
class BlockProgram:
    """The forward and backward programs of one decoder block at one padded length."""

    forward: object = None
    backward: object = None
    bwd_hidden: object = None
    bwd_mask: object = None
    bwd_loras: tuple = ()
    bwd_upstream: object = None

    @classmethod
    def build(cls, af, spec: dict, length: int, dim: int, cfg: dict, cos, sin,
              compress: str | None = None) -> BlockProgram:
        """Compile both programs for ``spec`` at ``length``; both must land on the Neural Engine."""
        program = cls()
        extra = {} if compress is None else {"compress": compress}
        try:
            hidden, mask, loras, _, out = _tensors(af, spec, length, dim, cfg, cos, sin, with_upstream=False)
            program.forward = af.compile(out, **extra)
            require_ane(program.forward, "forward")
            hidden, mask, loras, upstream, out = _tensors(af, spec, length, dim, cfg, cos, sin, with_upstream=True)
            from aneforge.autograd import backward_from

            leaves = [hidden, *loras]
            grads = backward_from(upstream, out, leaves, stop=[*leaves, mask])
            from aneforge._compile import compile_multi

            program.backward = compile_multi([grads[leaf] for leaf in leaves], **extra)
            require_ane(program.backward, "backward")
        except Exception:
            program.release()
            raise
        program.bwd_hidden = hidden
        program.bwd_mask = mask
        program.bwd_loras = tuple(loras)
        program.bwd_upstream = upstream
        return program

    def run_forward(self, row, mask, factors) -> np.ndarray:
        return np.asarray(self.forward(row, mask, *factors), dtype=np.float32)

    def run_backward(self, row, mask, factors, upstream, stats: LayerStats | None = None) -> list[np.ndarray]:
        """``[d_input, *d_factors]`` for one row, at the first ladder peak that stays finite."""
        tried = []
        start = None if stats is None else stats.next_start_peak()
        for target, scale in candidate_scales(upstream, start_peak=start):
            scaled = np.asarray(upstream * np.float32(scale), dtype=np.float32)
            if not np.isfinite(scaled).all():
                tried.append(target)
                continue
            try:
                values = self.backward(*self.backward_feed(row, mask, factors, scaled))
            except Exception:  # noqa: BLE001
                tried.append(target)
                continue
            pieces = [
                np.asarray(values[name], dtype=np.float32) / np.float32(scale)
                for _, name in self.backward.output_ports
            ]
            if all(np.isfinite(piece).all() for piece in pieces):
                if stats is not None:
                    stats.note_backward(target, len(tried), upstream)
                return pieces
            tried.append(target)
        where = "" if stats is None else f" of block {stats.layer}"
        msg = f"neural engine backward{where} is not finite at peaks {tried}"
        raise RuntimeError(msg)

    def backward_feed(self, row, mask, factors, upstream) -> list:
        """The backward inputs in port order. Norm gammas come back as fed value inputs."""
        known = {
            id(self.bwd_hidden): row,
            id(self.bwd_mask): mask,
            id(self.bwd_upstream): upstream,
        }
        for tensor, value in zip(self.bwd_loras, factors, strict=False):
            known[id(tensor)] = value
        feed = []
        for tensor in self.backward.input_tensors:
            if id(tensor) in known:
                feed.append(known[id(tensor)])
                continue
            value = np.asarray(tensor.attrs["value"], dtype=np.float32)
            feed.append(value.reshape(tensor.shape))
        return feed

    def release(self) -> None:
        _release(self.forward)
        _release(self.backward)
        self.forward = None
        self.backward = None


def require_ane(program, kind: str) -> None:
    masks = _device_masks(program)
    if not masks or any(mask != ANE_MASK for mask in masks):
        msg = f"{kind} program compiled off the Neural Engine: {[hex(item) for item in masks]}"
        raise RuntimeError(msg)


def _tensors(af, spec: dict, length: int, dim: int, cfg: dict, cos, sin, *, with_upstream: bool):
    hidden = af.input((length, dim))
    mask = af.input((length, length))
    loras = [af.input(shape) for shape in spec["lora_shapes"]]
    out = decoder_graph(hidden, mask, loras, [spec], cfg, cos, sin)
    upstream = af.input(out.shape) if with_upstream else None
    return hidden, mask, loras, upstream, out


def _running_max(current: float | None, value: float) -> float:
    return value if current is None else max(current, value)


def _peak(array: np.ndarray) -> float:
    return float(np.max(np.abs(array))) if array.size else 0.0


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
