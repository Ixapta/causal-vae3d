"""Benchmark contract: every baseline x GPU x profile with fixed measurement rules.

Nothing here is measured: numbers come from an activation-size model and are tagged MODELED.
Untiled full-volume and upstream-default ratios stay separate: upstream defaults often stream,
so the former overstates the gain.
"""

import hashlib
import json
from dataclasses import dataclass
from enum import StrEnum

from causal_vae3d.decoder_profiles import (
    PROFILES,
    ChunkPhase,
    DecodeProgram,
    DecoderProfile,
    OpKind,
    kernel_shapes,
    trace_shapes,
)

WIDTH, HEIGHT = 1280, 720
BYTES_PER_VALUE = 2  # BF16
TILE_PIXELS = 512


class Evidence(StrEnum):
    MEASURED = "MEASURED"
    MODELED = "MODELED"


class DecodeExtent(StrEnum):
    FULL_VOLUME = "full_volume"
    UPSTREAM_DEFAULT = "upstream_default"
    SPATIAL_TILES = "upstream_default_frames_in_spatial_tiles"


# id: (invocation, extent, note)
BASELINES = {
    "vllm_omni_channels_last": (
        "vLLM-Omni --vae-fast-path=channels_last", DecodeExtent.UPSTREAM_DEFAULT,
        "Wan only and not bit-exact per upstream help text; elsewhere the upstream default.",
    ),
    "tiled_decode_cudnn9": (
        "ComfyUI / Diffusers tiled_decode with cuDNN 9.x", DecodeExtent.SPATIAL_TILES,
        "Blended overlaps, not exact. Modeled per 512 px tile.",
    ),
    "upstream_default": (
        "Diffusers vae.decode, default settings", DecodeExtent.UPSTREAM_DEFAULT,
        "Streams latent frames where the upstream class does.",
    ),
    "untiled_full_volume": (
        "Whole latent in one decoder pass", DecodeExtent.FULL_VOLUME,
        "Exactness reference; may exceed device memory.",
    ),
}  # fmt: skip

# id: (compute target, vendor-nominal memory in GiB)
GPUS = {
    "rtx_3090": ("sm_86", 24),
    "rtx_3060": ("sm_86", 12),
    "modal_h100": ("sm_90a", 80),
    "modal_b200": ("sm_100a", 180),
}

SOFTWARE = ("driver", "cuda", "cudnn", "torch", "diffusers", "comfyui", "vllm_omni", "python")
PROTOCOL = {
    "dtype": "BF16",
    "warmup_runs": 3,
    "measured_repeats": 10,
    "latency_statistics": ["median", "p95"],
    "timing_start": "device synchronized, weights and latent resident on the GPU",
    "timing_end": "device synchronized, last output frame resident on the GPU",
    "timing_excludes": ["model load", "kernel compilation", "host transfer", "video encode"],
    "peak_memory_metric": "NVML per-process peak minus the idle CUDA context, sampled per repeat",
}


@dataclass(frozen=True)
class BenchmarkContract:
    canonical_json: str
    sha256: str


def _modeled(value: float) -> dict[str, object]:
    return {"value": value, "evidence": Evidence.MODELED}


def _call_peak(program: DecodeProgram, extent: tuple[int, int, int], phase: ChunkPhase, stateful: bool) -> int:
    """Peak live elements of one decoder call."""
    shapes = trace_shapes(program, extent, phase)
    sizes = [c * t * h * w for c, t, h, w in shapes]
    residuals: list[int] = []
    peak = rings = 0
    for index, op in enumerate(program.ops):
        peak = max(peak, sizes[index] + sizes[index + 1] + sum(residuals))
        c, _, h, w = shapes[index]
        rings += c * (op.kernel[0] - 1) * h * w
        if op.kind is OpKind.RESIDUAL_OPEN:
            residuals.append(sizes[index])
        if op.kind is OpKind.RESIDUAL_CLOSE:
            residuals.pop()
    return peak + rings * int(stateful)


def _latent_extent(profile: DecoderProfile) -> tuple[int, int, int]:
    scale = profile.spatial_scale
    return (profile.contract_frames - 1) // profile.temporal_scale + 1, -(-HEIGHT // scale), -(-WIDTH // scale)


def modeled_peak_bytes(profile: DecoderProfile, extent: DecodeExtent) -> int:
    """Weights, one call's live activations, and the assembled output if decode is split."""
    program, whole = profile.program, _latent_extent(profile)
    frames, height, width = whole
    if extent is not DecodeExtent.FULL_VOLUME:
        frames = min(profile.upstream_default_latents or frames, frames)
    if extent is DecodeExtent.SPATIAL_TILES:
        side = TILE_PIXELS // profile.spatial_scale
        height, width = min(height, side), min(width, side)
    streams = frames < whole[0]
    phases = (ChunkPhase.FIRST, ChunkPhase.LATER)[: 1 + int(streams)]
    call = (frames, height, width)
    peak = max(_call_peak(program, call, phase, streams and program.is_causal) for phase in phases)
    channels, t, h, w = trace_shapes(program, whole)[-1]
    assembled = channels * t * h * w * int(call != whole)
    kernels = [shape for op in program.ops for shape in kernel_shapes(program, op).values()]
    weights = sum(c_in * c_out * kt * ks * ks for c_in, c_out, kt, ks in kernels)
    return BYTES_PER_VALUE * (peak + assembled + weights)


def _profile_entry(profile: DecoderProfile) -> dict[str, object]:
    frames, height, width = _latent_extent(profile)
    return {
        "upstream_class": profile.upstream_class,
        "provenance": profile.provenance,
        "frames": profile.contract_frames,
        "resolution": [WIDTH, HEIGHT],
        "latent_shape": [profile.program.latent_channels, frames, height, width],
    }


def _entry(baseline_id: str, gpu_id: str, profile: DecoderProfile) -> dict[str, object]:
    peak = modeled_peak_bytes(profile, BASELINES[baseline_id][1])
    untiled = modeled_peak_bytes(profile, DecodeExtent.FULL_VOLUME)
    default = modeled_peak_bytes(profile, DecodeExtent.UPSTREAM_DEFAULT)
    return {
        "baseline": baseline_id,
        "gpu": gpu_id,
        "profile": profile.profile_id,
        "peak_bytes": _modeled(peak),
        "ratio_untiled_full_volume_over_peak": _modeled(round(untiled / peak, 6)),
        "ratio_upstream_default_over_peak": _modeled(round(default / peak, 6)),
        "measured_latency_ms": None,
        "measured_peak_bytes": None,
        "software_versions": dict.fromkeys(SOFTWARE),
    }


def build_benchmark_contract() -> BenchmarkContract:
    document = {
        "schema": "ixapta.vae-bench-contract.v1",
        "protocol": PROTOCOL,
        "baselines": {
            name: {"invocation": invocation, "extent": extent, "note": note}
            for name, (invocation, extent, note) in BASELINES.items()
        },
        "gpus": {name: {"target": sm, "memory_gib": _modeled(size)} for name, (sm, size) in GPUS.items()},
        "profiles": {name: _profile_entry(profile) for name, profile in PROFILES.items()},
        "entries": [_entry(b, g, p) for b in BASELINES for g in GPUS for p in PROFILES.values()],
    }
    text = json.dumps(document, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return BenchmarkContract(text, hashlib.sha256(text.encode("ascii")).hexdigest())
