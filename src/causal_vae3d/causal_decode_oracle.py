"""Deterministic reference decode: untiled full volume, chunked causal, and cropped tile.

Kernels are fixed-order elementwise float32 operations (no BLAS, no shape-dependent reduction
order), so a sample's bits never depend on chunk or tile geometry. Arrays are (C, T, H, W).

BF16 is emulated: ops accumulate in float32 (statistics in float64) and round their output once.
"""

from collections.abc import Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from functools import reduce
from itertools import product

import numpy as np

from causal_vae3d.decoder_profiles import (
    AttentionPlacement,
    ChannelLayout,
    ChunkPhase,
    DecodeProgram,
    NormKind,
    Op,
    OpKind,
    Shortcut,
    TemporalPadding,
    kernel_shapes,
    leading_drop,
    trace_shapes,
)
from causal_vae3d.halo_geometry import GroupStatistics, Region, canonical_group_statistics

Array = np.ndarray
Params = dict[str, Array]
Weights = tuple[Params, ...]  # one per op

GROUP_EPS, PIXEL_EPS, RMS_FLOOR = 1e-6, 1e-8, 1e-12


class DecodeDType(StrEnum):
    FP32 = "FP32"
    BF16 = "BF16"


class RingPhase(StrEnum):
    FIRST_FRAME_BYPASS = "first_frame_bypass"  # time_conv has seen only the bypassed frame 0
    STREAMING = "streaming"


@dataclass(frozen=True)
class RingEntry:
    """cache_x of one causal convolution: the last kt-1 inputs, oldest first.

    length counts real frames; the slots before them hold the profile's padding.
    """

    op_index: int
    frames: Array
    length: int
    phase: RingPhase


@dataclass(frozen=True)
class DecodeResult:
    values: Array
    dtype: DecodeDType
    rings: tuple[RingEntry, ...]


@dataclass(frozen=True)
class ChunkedDecodeResult:
    result: DecodeResult
    ring_history: tuple[tuple[RingEntry, ...], ...]  # ring state after every chunk


def to_bf16(values: Array) -> Array:
    """Round float32 to the nearest bfloat16 value (ties to even), kept in float32 storage."""
    single = np.ascontiguousarray(values, dtype=np.float32)
    bits = single.view(np.uint32)
    rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & np.uint32(0xFFFF0000)
    return np.where(np.isnan(single), single, rounded.astype(np.uint32).view(np.float32))


_ROUNDERS = {DecodeDType.FP32: np.float32, DecodeDType.BF16: to_bf16}
_AFFINE = {NormKind.CHANNEL_RMS: {"gamma": 1.0}, NormKind.PIXEL_RMS: {}}
_GROUP_AFFINE = {"gamma": 1.0, "beta": 0.0}


def _op_params(program: DecodeProgram, op: Op, stream: list[int]) -> Params:
    rng, params = np.random.Generator(np.random.PCG64(stream)), {}
    for prefix, (c_in, c_out, kt, ks) in kernel_shapes(program, op).items():
        scale = (c_in * kt * ks * ks) ** -0.5
        params[f"{prefix}kernel"] = rng.standard_normal((c_out, c_in, kt, ks, ks)) * scale
        params[f"{prefix}bias"] = rng.standard_normal(c_out) * 0.1
    if op.kind is OpKind.NORM:
        for name, center in _AFFINE.get(program.norm_kind, _GROUP_AFFINE).items():
            params[name] = center + 0.1 * rng.standard_normal(op.c_in)
    return {name: values.astype(np.float32) for name, values in params.items()}


def build_weights(program: DecodeProgram, seed: int = 20251) -> Weights:
    """Seeded synthetic weights; each op draws from its own stream."""
    return tuple(_op_params(program, op, [seed, index]) for index, op in enumerate(program.ops))


def build_latent(program: DecodeProgram, extent: tuple[int, int, int], seed: int = 20251) -> Array:
    rng = np.random.Generator(np.random.PCG64([seed, 0x1A7E]))
    return rng.standard_normal((program.latent_channels, *extent)).astype(np.float32)


@dataclass
class _Run:
    """State of one chunk's pass, positioned at one op."""

    program: DecodeProgram
    latent: Array
    phase: ChunkPhase
    rings: dict[int, RingEntry]
    branches: list[Array] = field(default_factory=list)
    index: int = 0
    op: Op | None = None
    params: Params = field(default_factory=dict)

    def convolve(self, x: Array, prefix: str = "") -> Array:
        """Valid correlation of pre-padded input; taps accumulate in (t, y, x, channel) order."""
        kernel = self.params[f"{prefix}kernel"]
        c_out, c_in, *taps = kernel.shape
        size = [n - k + 1 for n, k in zip(x.shape[1:], taps, strict=True)]
        out = np.empty((c_out, *size), dtype=np.float32)
        out[:] = self.params[f"{prefix}bias"][:, None, None, None]
        term = np.empty_like(out)
        for t, i, j, c in product(*map(range, taps), range(c_in)):
            window = x[c, t : t + size[0], i : i + size[1], j : j + size[2]]
            out += np.multiply(kernel[:, c, t, i, j][:, None, None, None], window, out=term)
        return out

    def with_history(self, x: Array) -> Array:
        """Prepend cache_x (or its first-chunk padding) and record the new ring state."""
        slots, held = self.op.kernel[0] - 1, self.rings.get(self.index)
        if held:
            history = held.frames
        elif self.program.temporal_padding is TemporalPadding.CAUSAL_ZERO:
            history = np.zeros((x.shape[0], slots, *x.shape[2:]), dtype=np.float32)
        else:
            history = np.repeat(x[:, :1], slots, axis=1)
        joined = np.concatenate([history, x], axis=1)
        length = min(slots, (held.length if held else 0) + x.shape[1])
        phase = RingPhase.STREAMING if length else RingPhase.FIRST_FRAME_BYPASS
        self.rings[self.index] = RingEntry(self.index, joined[:, x.shape[1] :].copy(), length, phase)
        return joined


def _conv(run: _Run, x: Array) -> Array:
    kt, ks = run.op.kernel
    if kt > 1 and run.program.is_causal:
        x = run.with_history(x)
    elif kt > 1:
        x = np.pad(x, ((0, 0), (kt // 2, kt // 2), (0, 0), (0, 0)), mode="edge")
    side = (ks // 2, ks // 2)
    return run.convolve(np.pad(x, ((0, 0), (0, 0), side, side), mode=run.program.spatial_padding.value))


def _time_expand(run: _Run, x: Array) -> Array:
    """Wan upsample3d: frame 0 passes through untouched and never enters the conv history."""
    bypass = leading_drop(run.program, run.op.factor[0], x.shape[1], run.phase)
    streamed = _gather(run.convolve(run.with_history(x[:, bypass:])), run.op)
    return np.concatenate([x[:, :bypass], streamed], axis=1)


def _gather(x: Array, op: Op) -> Array:
    """Expand by op.factor; op.layout picks the input channel behind each output sub-position."""
    ft, fs = op.factor
    cells = ft * fs * fs
    channels, frames, height, width = x.shape
    out = np.empty((op.c_out, frames * ft, height * fs, width * fs), dtype=np.float32)
    c = np.arange(op.c_out)
    for i, j, k in product(range(ft), range(fs), range(fs)):
        sub = i * fs * fs + j * fs + k
        source = {
            ChannelLayout.REPLICATE: c,
            ChannelLayout.SHUFFLE_THW: c * cells + sub,
            ChannelLayout.SHUFFLE_TWH: c * cells + i * fs * fs + k * fs + j,
            ChannelLayout.FACTOR_MAJOR: sub * op.c_out + c,
            ChannelLayout.REPEAT_INTERLEAVE: (c * cells + sub) * channels // (op.c_out * cells),
            ChannelLayout.SHUFFLE_REPEAT: c % max(channels // cells, 1) * cells + sub,
        }[op.layout]
        out[:, i::ft, j::fs, k::fs] = x[source]
    return out


def _expand(run: _Run, x: Array) -> Array:
    return _gather(x, run.op)[:, leading_drop(run.program, run.op.factor[0], x.shape[1], run.phase) :]


def apply_group_norm(x: Array, statistics: GroupStatistics, gamma: Array, beta: Array) -> Array:
    """Normalizes any sub-region of the volume the statistics cover."""
    repeats = x.shape[0] // statistics.mean.shape[0]
    mean, var = (np.repeat(s, repeats, axis=0)[:, :, None, None] for s in (statistics.mean, statistics.var))
    unit = ((x.astype(np.float64) - mean) / np.sqrt(var + GROUP_EPS)).astype(np.float32)
    return unit * gamma[:, None, None, None] + beta[:, None, None, None]


def _sum(terms: Sequence[Array]) -> Array:
    return reduce(np.add, terms)


def _channel_rms(run: _Run, x: Array) -> Array:
    norm = np.maximum(np.sqrt(_sum([c * c for c in x])), np.float32(RMS_FLOOR))
    return x / norm * (np.float32(x.shape[0] ** 0.5) * run.params["gamma"][:, None, None, None])


def _pixel_rms(run: _Run, x: Array) -> Array:
    return x / np.sqrt(_sum([c * c for c in x]) / np.float32(x.shape[0]) + np.float32(PIXEL_EPS))


def _group(run: _Run, x: Array) -> Array:
    statistics = canonical_group_statistics(x, run.program.norm_groups, run.program.norm_scope)
    return apply_group_norm(x, statistics, run.params["gamma"], run.params["beta"])


def _group_latent_conditioned(run: _Run, x: Array) -> Array:
    """CogVideoX spatial norm: the latent, nearest-resized to x, modulates the group norm."""
    z = run.latent
    lone = leading_drop(run.program, 2, x.shape[1], run.phase)  # 1 when frame 0 maps to itself
    ratio = (x.shape[1] - lone) // max(z.shape[1] - lone, 1)
    t = [f if f < lone else lone + (f - lone) // ratio for f in range(x.shape[1])]
    y, u = (np.arange(x.shape[a]) * z.shape[a] // x.shape[a] for a in (2, 3))
    resized = z[:, t][:, :, y][:, :, :, u]
    return _group(run, x) * run.convolve(resized, "scale_") + run.convolve(resized, "shift_")


_NORMS = {
    NormKind.CHANNEL_RMS: _channel_rms,
    NormKind.PIXEL_RMS: _pixel_rms,
    NormKind.GROUP: _group,
    NormKind.GROUP_LATENT_CONDITIONED: _group_latent_conditioned,
}


def _attend(q: Array, k: Array, v: Array, allowed: Array) -> Array:
    """Single-head attention over (C, N) tokens; allowed is a boolean (N, N) mask."""
    scores = _sum([np.multiply.outer(a, b) for a, b in zip(q, k, strict=True)])
    scores = np.where(allowed, scores * np.float32(q.shape[0] ** -0.5), np.float32(-np.inf))
    weights = np.exp(scores - scores.max(axis=1, keepdims=True))
    weights = weights / np.cumsum(weights, axis=1)[:, -1:]
    return _sum([weights[:, n] * v[:, n : n + 1] for n in range(v.shape[1])])


def _attention(run: _Run, x: Array) -> Array:
    channels, frames, height, width = x.shape
    qkv = run.convolve(x, "qkv_")
    window = frames if run.program.attention is AttentionPlacement.MID_BLOCK_CAUSAL_VOLUME else 1
    frame_of = np.repeat(np.arange(window), height * width)
    allowed = frame_of[:, None] >= frame_of[None, :]
    mixed = [
        _attend(*np.split(qkv[:, t : t + window].reshape(3 * channels, -1), 3), allowed)
        for t in range(0, frames, window)
    ]
    return run.convolve(np.concatenate(mixed, axis=1).reshape(x.shape), "proj_")


def _open(run: _Run, x: Array) -> Array:
    run.branches.append(x)
    return x


_SHORTCUTS = {
    Shortcut.IDENTITY: lambda run, branch: branch,
    Shortcut.PROJECT: _Run.convolve,
    Shortcut.EXPAND: _expand,
}


def _close(run: _Run, x: Array) -> Array:
    return x + _SHORTCUTS[run.op.shortcut](run, run.branches.pop())


_HANDLERS = {
    OpKind.CONV: _conv,
    OpKind.NORM: lambda run, x: _NORMS[run.program.norm_kind](run, x),
    OpKind.ACT: lambda run, x: x / (np.float32(1.0) + np.exp(-x)),
    OpKind.ATTENTION: _attention,
    OpKind.EXPAND: _expand,
    OpKind.TIME_EXPAND: _time_expand,
    OpKind.RESIDUAL_OPEN: _open,
    OpKind.RESIDUAL_CLOSE: _close,
}


def _decode_partition(
    program: DecodeProgram, latent: Array, weights: Weights, partition: Sequence[int], dtype: DecodeDType
) -> ChunkedDecodeResult:
    if latent.ndim != 4 or latent.shape[0] != program.latent_channels or 0 in latent.shape:
        raise ValueError(f"latent must be ({program.latent_channels}, T, H, W), got {latent.shape}")
    if sum(partition) != latent.shape[1] or min(partition) < 1:
        raise ValueError(f"partition {partition} does not cover {latent.shape[1]} latent frames")
    if program.temporal_padding is TemporalPadding.SINGLE_FRAME and latent.shape[1] != 1:
        raise ValueError("single-frame decoders accept exactly one latent frame")
    rounder = _ROUNDERS[dtype]
    rounded = [{name: rounder(array) for name, array in params.items()} for params in weights]
    rings: dict[int, RingEntry] = {}
    outputs, history, start = [], [], 0
    for frames in partition:
        x = rounder(latent[:, start : start + frames])
        run = _Run(program, x, ChunkPhase.LATER if start else ChunkPhase.FIRST, rings)
        for run.index, (run.op, run.params) in enumerate(zip(program.ops, rounded, strict=True)):
            x = rounder(_HANDLERS[run.op.kind](run, x))
        outputs.append(x)
        history.append(tuple(rings.values()))
        start += frames
    result = DecodeResult(np.concatenate(outputs, axis=1), dtype, history[-1])
    return ChunkedDecodeResult(result, tuple(history))


def decode_untiled(
    program: DecodeProgram, latent: Array, weights: Weights, dtype: DecodeDType = DecodeDType.FP32
) -> DecodeResult:
    """Reference decode in one pass, or in the profile's own chunk schedule (CogVideoX)."""
    partition = program.reference_partition(latent.shape[1])
    return _decode_partition(program, latent, weights, partition, dtype).result


def decode_chunked(
    program: DecodeProgram, latent: Array, weights: Weights, partition: Sequence[int],
    dtype: DecodeDType = DecodeDType.FP32,
) -> ChunkedDecodeResult:  # fmt: skip
    """Streaming decode carrying one cache_x ring per causal convolution."""
    if not program.streams_exactly:
        raise ValueError("program has non-causal padding or statistics that cross chunk boundaries")
    return _decode_partition(program, latent, weights, partition, dtype)


def decode_naive_tile(
    program: DecodeProgram, latent: Array, weights: Weights, crop: Region, tile: Region
) -> Array:
    """FP32 decode of a latent crop as if it were the volume, cut to the output tile.

    Like stock tiled decoders, padding and group statistics come from the crop.
    """
    whole = trace_shapes(program, latent.shape[1:])[-1]
    decoded = decode_untiled(program, latent[crop.slices], weights).values
    y = crop.y.lo * whole[2] // latent.shape[2]
    x = crop.x.lo * whole[3] // latent.shape[3]
    return decoded[:, tile.t.lo : tile.t.hi, tile.y.lo - y : tile.y.hi - y, tile.x.lo - x : tile.x.hi - x]
