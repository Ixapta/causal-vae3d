"""Frozen decoder profile table: every target VAE decoder as a flat op program.

RESIDUAL_OPEN and RESIDUAL_CLOSE bracket branches, so executors need only a stack. Arrays are
(C, T, H, W). Output clamping and latent mean/std scaling stay outside the program.
"""

from collections.abc import Callable
from dataclasses import dataclass
from enum import StrEnum
from functools import partial

Shape = tuple[int, int, int, int]


class OpKind(StrEnum):
    CONV = "conv"
    NORM = "norm"
    ACT = "silu"
    ATTENTION = "attention"
    EXPAND = "expand"
    TIME_EXPAND = "time_expand"
    RESIDUAL_OPEN = "residual_open"
    RESIDUAL_CLOSE = "residual_close"


class ChannelLayout(StrEnum):
    REPLICATE = "replicate"  # nearest upsampling
    SHUFFLE_THW = "shuffle_thw"  # channel-to-space, width fastest
    SHUFFLE_TWH = "shuffle_twh"  # unpatchify order, height fastest
    FACTOR_MAJOR = "factor_major"  # Wan time_conv: sub-frame index is the major channel axis
    REPEAT_INTERLEAVE = "repeat_interleave"  # Wan 2.2 DupUp3D shortcut
    SHUFFLE_REPEAT = "shuffle_repeat"  # LTX-2 upsampler shortcut


class Shortcut(StrEnum):
    IDENTITY = "identity"
    PROJECT = "project_1x1x1"
    EXPAND = "expand"


class TemporalPadding(StrEnum):
    CAUSAL_ZERO = "causal_zero"
    CAUSAL_REPLICATE_FIRST = "causal_replicate_first"
    SYMMETRIC_REPLICATE = "symmetric_replicate"
    SINGLE_FRAME = "single_frame"


class SpatialPadding(StrEnum):
    """Values are np.pad modes."""

    ZERO = "constant"
    REFLECT = "reflect"
    REPLICATE = "edge"


class NormKind(StrEnum):
    CHANNEL_RMS = "channel_rms"
    PIXEL_RMS = "pixel_rms"
    GROUP = "group"
    GROUP_LATENT_CONDITIONED = "group_latent_conditioned"


class NormScope(StrEnum):
    POINTWISE = "pointwise"
    FRAME = "frame"
    DECODE_CHUNK = "decode_chunk"
    FULL_VOLUME = "full_volume"


class AttentionPlacement(StrEnum):
    NONE = "none"
    MID_BLOCK_FRAME = "mid_block_per_frame"
    MID_BLOCK_CAUSAL_VOLUME = "mid_block_causal_volume"


class FirstFrameRule(StrEnum):
    DROP_LEADING = "drop_leading"  # first latent frame yields one frame
    ODD_LENGTH_DROP = "odd_length_drop"  # CogVideoX: only odd-length chunks keep a lone first frame
    SINGLE_FRAME = "single_frame"


class ChunkPhase(StrEnum):
    FIRST = "first"
    LATER = "later"


GROUP_NORMS = frozenset({NormKind.GROUP, NormKind.GROUP_LATENT_CONDITIONED})


@dataclass(frozen=True)
class Op:
    """kernel is (temporal, spatial); factor is (temporal, spatial) expansion."""

    kind: OpKind
    c_in: int
    c_out: int
    kernel: tuple[int, int] = (1, 1)
    factor: tuple[int, int] = (1, 1)
    layout: ChannelLayout = ChannelLayout.REPLICATE
    shortcut: Shortcut = Shortcut.IDENTITY


@dataclass(frozen=True)
class DecodeProgram:
    latent_channels: int
    ops: tuple[Op, ...]
    temporal_padding: TemporalPadding
    spatial_padding: SpatialPadding
    norm_kind: NormKind
    norm_scope: NormScope
    attention: AttentionPlacement
    first_frame_rule: FirstFrameRule
    norm_groups: int = 1
    decode_chunk_latents: int = 0  # nonzero: the reference itself decodes in chunks of this size

    @property
    def is_causal(self) -> bool:
        return self.temporal_padding in {TemporalPadding.CAUSAL_ZERO, TemporalPadding.CAUSAL_REPLICATE_FIRST}

    @property
    def streams_exactly(self) -> bool:
        """True when arbitrary temporal chunking reproduces the full-volume decode."""
        return (
            self.is_causal
            and self.norm_scope in {NormScope.POINTWISE, NormScope.FRAME}
            and self.attention is not AttentionPlacement.MID_BLOCK_CAUSAL_VOLUME
        )

    def reference_partition(self, latent_frames: int) -> tuple[int, ...]:
        """Chunk lengths of the reference decode."""
        size = self.decode_chunk_latents or latent_frames
        count = max(latent_frames // size, 1)
        return (latent_frames - size * (count - 1),) + (size,) * (count - 1)


def leading_drop(program: DecodeProgram, factor_t: int, frames: int, phase: ChunkPhase) -> int:
    """Output frames removed from the front of a temporal expansion of one chunk."""
    applies = {
        FirstFrameRule.DROP_LEADING: phase is ChunkPhase.FIRST,
        FirstFrameRule.ODD_LENGTH_DROP: frames % 2 == 1,
        FirstFrameRule.SINGLE_FRAME: False,
    }
    return (factor_t - 1) * int(applies[program.first_frame_rule])


def trace_shapes(
    program: DecodeProgram, extent: tuple[int, int, int], phase: ChunkPhase = ChunkPhase.FIRST
) -> tuple[Shape, ...]:
    """Shape before every op, followed by the output shape. extent is latent (T, H, W)."""
    t, h, w = extent
    shapes: list[Shape] = [(program.latent_channels, t, h, w)]
    for op in program.ops:
        if op.kind in {OpKind.EXPAND, OpKind.TIME_EXPAND}:
            ft, fs = op.factor
            t = t * ft - leading_drop(program, ft, t, phase)
            h, w = h * fs, w * fs
        shapes.append((op.c_out, t, h, w))
    return tuple(shapes)


def kernel_shapes(program: DecodeProgram, op: Op) -> dict[str, tuple[int, int, int, int]]:
    """(c_in, c_out, temporal, spatial) of every convolution an op owns, keyed by name prefix."""
    c, z = op.c_in, program.latent_channels
    conditioned = program.norm_kind is NormKind.GROUP_LATENT_CONDITIONED
    return {
        OpKind.CONV: {"": (c, op.c_out, *op.kernel)},
        OpKind.TIME_EXPAND: {"": (c, op.c_out * op.factor[0], *op.kernel)},
        OpKind.ATTENTION: {"qkv_": (c, 3 * c, 1, 1), "proj_": (c, c, 1, 1)},
        OpKind.NORM: {"scale_": (z, c, 1, 1), "shift_": (z, c, 1, 1)} if conditioned else {},
        OpKind.RESIDUAL_CLOSE: {"": (c, op.c_out, 1, 1)} if op.shortcut is Shortcut.PROJECT else {},
    }.get(op.kind, {})


Ops = tuple[Op, ...]


def conv(c_in: int, c_out: int, kt: int = 3, ks: int = 3) -> Op:
    return Op(OpKind.CONV, c_in, c_out, kernel=(kt, ks))


def expand(c_in: int, c_out: int, ft: int, fs: int, layout: ChannelLayout) -> Op:
    return Op(OpKind.EXPAND, c_in, c_out, factor=(ft, fs), layout=layout)


def expanding_residual(body: Ops, c_out: int, ft: int, layout: ChannelLayout) -> Ops:
    c = body[0].c_in
    close = Op(OpKind.RESIDUAL_CLOSE, c, c_out, (1, 1), (ft, 2), layout, Shortcut.EXPAND)
    return (Op(OpKind.RESIDUAL_OPEN, c, c), *body, close)


def _norm_act(c: int) -> Ops:
    return (Op(OpKind.NORM, c, c), Op(OpKind.ACT, c, c))


def resnet(c_in: int, c_out: int, kt: int = 3) -> Ops:
    shortcut = Shortcut.IDENTITY if c_in == c_out else Shortcut.PROJECT
    body = (*_norm_act(c_in), conv(c_in, c_out, kt), *_norm_act(c_out), conv(c_out, c_out, kt))
    close = Op(OpKind.RESIDUAL_CLOSE, c_in, c_out, shortcut=shortcut)
    return (Op(OpKind.RESIDUAL_OPEN, c_in, c_in), *body, close)


def _resnets(c_in: int, c_out: int, count: int, kt: int = 3) -> Ops:
    return resnet(c_in, c_out, kt) + resnet(c_out, c_out, kt) * (count - 1)


def _stem(z: int, c: int, kt: int = 3) -> Ops:
    """post_quant_conv, conv_in and a resnet / attention / resnet mid block."""
    kinds = (OpKind.RESIDUAL_OPEN, OpKind.NORM, OpKind.ATTENTION, OpKind.RESIDUAL_CLOSE)
    attention = tuple(Op(kind, c, c) for kind in kinds)
    return (conv(z, z, 1, 1), conv(z, c, kt)) + resnet(c, c, kt) + attention + resnet(c, c, kt)


def wan_upsample(c: int, c_out: int, ft: int) -> Ops:
    time = Op(OpKind.TIME_EXPAND, c, c, (3, 1), (2, 1), ChannelLayout.FACTOR_MAJOR)
    return (time,) * (ft - 1) + nearest_upsample(c, c_out, 1, 1)


def nearest_upsample(c: int, c_out: int, ft: int, kt: int = 3) -> Ops:
    return (expand(c, c, ft, 2, ChannelLayout.REPLICATE), conv(c, c_out, kt))


def _ladder(base: int, levels: tuple, count: int, upsample: Callable[..., Ops], *kernel: int) -> Ops:
    """levels rows are (in, out, upsampled, ft), with widths in units of base."""
    ops: Ops = ()
    for c_in, c_out, after, ft in levels:
        ops += _resnets(c_in * base, c_out * base, count, *kernel)
        ops += upsample(c_out * base, after * base, ft, *kernel)
    ops += _resnets(levels[-1][2] * base, base, count, *kernel) + _norm_act(base)
    return ops + (conv(base, 3, *kernel),)


def _wan21(base: int, z: int) -> Ops:
    return _stem(z, 4 * base) + _ladder(base, ((4, 4, 2, 2), (2, 4, 2, 2), (2, 2, 1, 1)), 3, wan_upsample)


def _wan22(base: int, z: int) -> Ops:
    ops = _stem(z, 4 * base)
    for c_in, c_out, ft in ((4, 4, 2), (4, 4, 2), (4, 2, 1)):
        a, b = c_in * base, c_out * base
        body = _resnets(a, b, 3) + wan_upsample(b, b, ft)
        ops += expanding_residual(body, b, ft, ChannelLayout.REPEAT_INTERLEAVE)
    ops += _resnets(2 * base, base, 3) + _norm_act(base)
    return ops + (conv(base, 12), expand(12, 3, 1, 2, ChannelLayout.SHUFFLE_TWH))


def ltx2_upsample(c: int) -> Ops:
    body = (conv(c, 4 * c), expand(4 * c, c // 2, 2, 2, ChannelLayout.SHUFFLE_THW))
    return expanding_residual(body, c // 2, 2, ChannelLayout.SHUFFLE_REPEAT)


def _ltx2(base: int, z: int) -> Ops:
    ops = (conv(z, 8 * base),) + _resnets(8 * base, 8 * base, 5)
    for c in (8 * base, 4 * base, 2 * base):
        ops += ltx2_upsample(c) + _resnets(c // 2, c // 2, 5)
    return ops + _norm_act(base) + (conv(base, 48), expand(48, 3, 1, 4, ChannelLayout.SHUFFLE_TWH))


def _hunyuan(base: int, z: int) -> Ops:
    return _stem(z, 4 * base) + _ladder(base, ((4, 4, 4, 1), (4, 4, 4, 2), (4, 2, 2, 2)), 3, nearest_upsample)


def _cogvideox(base: int, z: int) -> Ops:
    levels = ((4, 4, 4, 2), (4, 2, 2, 2), (2, 2, 2, 1))
    upsample = partial(nearest_upsample, kt=1)
    # The mid block's two resnets precede the first level.
    return (conv(z, 4 * base),) + _resnets(4 * base, 4 * base, 2) + _ladder(base, levels, 4, upsample)


def _flux2(base: int, z: int) -> Ops:
    levels = ((4, 4, 4, 1), (4, 4, 4, 1), (4, 2, 2, 1))
    return _stem(z, 4 * base, 1) + _ladder(base, levels, 3, nearest_upsample, 1)


_P, _S, _N = TemporalPadding, SpatialPadding, NormKind
_A, _F = AttentionPlacement, FirstFrameRule
_WAN = (_P.CAUSAL_ZERO, _S.ZERO, _N.CHANNEL_RMS, NormScope.POINTWISE, _A.MID_BLOCK_FRAME, _F.DROP_LEADING)
_LTX2 = (_P.SYMMETRIC_REPLICATE, _S.REFLECT, _N.PIXEL_RMS, NormScope.POINTWISE, _A.NONE, _F.DROP_LEADING)
_HUNYUAN = (
    _P.CAUSAL_REPLICATE_FIRST, _S.REPLICATE, _N.GROUP, NormScope.FULL_VOLUME,
    _A.MID_BLOCK_CAUSAL_VOLUME, _F.DROP_LEADING,
)  # fmt: skip
_COGVIDEOX = (
    _P.CAUSAL_REPLICATE_FIRST, _S.ZERO, _N.GROUP_LATENT_CONDITIONED, NormScope.DECODE_CHUNK,
    _A.NONE, _F.ODD_LENGTH_DROP,
)  # fmt: skip
_FLUX2 = (_P.SINGLE_FRAME, _S.ZERO, _N.GROUP, NormScope.FRAME, _A.MID_BLOCK_FRAME, _F.SINGLE_FRAME)


@dataclass(frozen=True)
class DecoderProfile:
    profile_id: str
    upstream_class: str
    spatial_scale: int
    temporal_scale: int
    upstream_default_latents: int  # latent frames per upstream-default decoder call; 0 = all
    contract_frames: int
    provenance: str
    program: DecodeProgram
    reduced: DecodeProgram  # same ops and factors, small width


_SOURCE = "Read from diffusers main@0fe91f0 and vae/config.json on 2026-12-25, not run on real weights. "

# id, class, spatial, temporal, default latents, frames, builder, traits, (base, z), groups, chunk, note
_ROWS = (
    ("wan2.1", "AutoencoderKLWan", 8, 4, 1, 81, _wan21, _WAN, (96, 16), 1, 0,
     "Config Wan-AI/Wan2.1-T2V-1.3B-Diffusers. First latent frame bypasses time_conv."),
    ("wan2.2", "AutoencoderKLWan", 16, 4, 1, 81, _wan22, _WAN, (256, 48), 1, 0,
     "Config Wan-AI/Wan2.2-TI2V-5B-Diffusers. UNVERIFIED for other Wan 2.2 checkpoints."),
    ("ltx2", "AutoencoderKLLTX2Video", 32, 8, 0, 81, _ltx2, _LTX2, (128, 128), 1, 0,
     "Config Lightricks/LTX-2, which ships decoder_causal=false (class default true). "
     "LTX-2.5 is UNVERIFIED (config not public) and assumed to share this row."),
    ("hunyuanvideo", "AutoencoderKLHunyuanVideo", 8, 4, 5, 81, _hunyuan, _HUNYUAN, (128, 16), 32, 0,
     "Config hunyuanvideo-community/HunyuanVideo. Upstream default blends temporal tiles, unlike this row."),
    ("cogvideox", "AutoencoderKLCogVideoX", 8, 4, 3, 81, _cogvideox, _COGVIDEOX, (128, 16), 32, 2,
     "Config THUDM/CogVideoX-5b. Decodes in two-latent chunks; the remainder joins the first."),
    ("flux2", "AutoencoderKLFlux2", 8, 1, 1, 1, _flux2, _FLUX2, (128, 32), 32, 0,
     "Config black-forest-labs/FLUX.2-klein-4B. Excludes the pipeline's 2x2 latent unpatching."),
)  # fmt: skip


def _profile(row: tuple) -> DecoderProfile:
    *head, build, traits, (base, z), groups, chunk, note = row
    full = DecodeProgram(z, build(base, z), *traits, groups, chunk)
    reduced = DecodeProgram(4, build(4, 4), *traits, min(groups, 2), chunk)
    return DecoderProfile(*head, _SOURCE + note, full, reduced)


PROFILES: dict[str, DecoderProfile] = {row[0]: _profile(row) for row in _ROWS}
