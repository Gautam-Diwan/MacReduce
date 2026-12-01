"""
Per-chip Neural Engine compile policy.

The ANE dataplane is fp16 on every Apple Silicon generation (ANEForge 0.4.0
``_targets`` / numerics). There is no fp32 or bf16 compute path. Frozen weights
can still stream in a compressed encoding; encodings that the chip cannot stream
fold back to dense fp16 and buy no bandwidth.
"""

from __future__ import annotations

# Requested encodings. ``auto`` is resolved on the host at compile time.
ANE_COMPRESS = ("auto", "int4", "int8", "sparse", "blockwise")


def resolve_ane_compress(requested: str | None) -> str | None:
    """
    Pick a compressed-weight encoding that this Mac's ANE can stream.

    M1 (A13) streams int4 LUT and structured sparse only. M2 streams those plus
    int8. Later families, including M4, accept the full set; int8 is the default
    there. ``None`` keeps dense fp16 constants (the previous compile).
    """
    if requested is None:
        return None
    if requested != "auto":
        if requested not in ANE_COMPRESS:
            msg = f"ane_compress must be one of {ANE_COMPRESS} or omitted"
            raise ValueError(msg)
        return requested
    from aneforge import _targets as targets

    streams = targets.native_streams(targets.detect_family())
    if "int8" in streams:
        return "int8"
    if "int4" in streams:
        return "int4"
    return None
