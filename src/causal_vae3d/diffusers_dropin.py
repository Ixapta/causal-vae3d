"""Strip decoder for causal 3D video VAEs, recognized by structure. Arrays are [T, H, W, C].

After the first upsampler, each strip computes only the rows its output needs.
"""

import hashlib
import math
import warnings
import weakref
from collections import namedtuple
from dataclasses import dataclass, replace
from enum import StrEnum
from importlib import import_module
from importlib.util import find_spec
from itertools import pairwise, zip_longest
from types import SimpleNamespace as NS

import numpy as np

from causal_vae3d import v3_wavefront_bridge as v3

EXTENSION = "ixapta_vae3d_v3"


def _load_v3_ext(*, library_path=None, torch_mod=None):
    ext = v3.load_v3_c_abi_library(library_path=library_path, torch_mod=torch_mod)
    if ext is not None:
        return ext
    return import_module(EXTENSION) if find_spec(EXTENSION) else None


class WavefrontPreset(StrEnum):
    SPEED = "SPEED"
    BALANCED = "BALANCED"
    ULTRA_LOW_VRAM_8GB = "ULTRA_LOW_VRAM_8GB"


class TensorResidency(StrEnum):
    GPU_RESIDENT = "GPU_RESIDENT"
    PINNED_HOST_STREAM = "PINNED_HOST_STREAM"


class NormStrategy(StrEnum):
    AUTO_DETECT = "AUTO_DETECT"
    RMS_NORM_POINTWISE = "RMS_NORM_POINTWISE"
    GROUP_NORM_TWO_PASS_CANONICAL = "GROUP_NORM_TWO_PASS_CANONICAL"


class DecoderBackend(StrEnum):
    AUTO = "AUTO"
    CUDA_V3 = "CUDA_V3"
    NUMPY_REFERENCE = "NUMPY_REFERENCE"


class PatchLifecycle(StrEnum):
    ATTACHED = "ATTACHED"
    UNPATCHED = "UNPATCHED"


class VAEArchitectureKind(StrEnum):
    WAN_RMS_CAUSAL = "WAN_RMS_CAUSAL"
    GROUPNORM_TWO_PASS_CAUSAL = "GROUPNORM_TWO_PASS_CAUSAL"


class VAEPatchError(RuntimeError):
    pass


DecoderOutput = namedtuple("DecoderOutput", "sample")


@dataclass(frozen=True)
class WavefrontDecodeConfig:
    preset: WavefrontPreset
    num_strips: int
    sub_t: int  # latent frames per step
    trunk_residency: TensorResidency
    output_residency: TensorResidency
    norm_strategy: NormStrategy
    spatial_scale: int = 8
    temporal_scale: int = 4


def validate_decode_config(config):
    if not isinstance(config, WavefrontDecodeConfig):
        raise TypeError(f"expected a WavefrontDecodeConfig, got {config!r}")
    for name, kind in WavefrontDecodeConfig.__annotations__.items():
        value = getattr(config, name)
        if type(value) is not kind:
            raise TypeError(f"{name} must be of type {kind.__name__}, got {value!r}")
        if kind is int and value < 1:
            raise ValueError(f"{name} must be positive, got {value}")


_GPU, _HOST = TensorResidency
# (num_strips, sub_t) up to 480 rows, up to 720, and above
_SCHEDULES = {
    "SPEED": ((1, 4), (1, 4), (6, 4)),
    "BALANCED": ((2, 4), (3, 4), (6, 4)),
    "ULTRA_LOW_VRAM_8GB": ((3, 4), (6, 2), (9, 2)),
}


def resolve_preset_schedule(preset, *, h_lat, w_lat, t_lat, spatial_scale=8, temporal_scale=4):
    if min(h_lat, w_lat, t_lat) < 1:
        raise ValueError(f"empty latent {(t_lat, h_lat, w_lat)}")
    preset, rows = WavefrontPreset(preset), h_lat * spatial_scale
    strips, sub_t = _SCHEDULES[preset][(rows > 480) + (rows > 720)]
    places = _GPU if preset == "SPEED" else _HOST, _HOST if strips == 9 else _GPU
    rest = NormStrategy.AUTO_DETECT, spatial_scale, temporal_scale
    validate_decode_config(config := WavefrontDecodeConfig(preset, min(strips, h_lat), sub_t, *places, *rest))
    return config


def _get(node, *names):
    return next((v for n in names if (v := getattr(node, n, None)) is not None), None)


def _walk(node, seen, path=""):
    if id(node) in seen:
        return
    seen.add(id(node))
    yield path, node
    parts = {} if hasattr(node, "shape") else getattr(node, "__dict__", {})
    if hasattr(node, "_modules"):  # torch
        parts = node._parameters | node._buffers | node._modules
    elif isinstance(node, (list, tuple)):
        parts = dict(enumerate(node))
    for name, child in parts.items():
        yield from _walk(child, seen, f"{path}.{name}")


def _host(tensor):
    return np.asarray(tensor.detach().cpu().double() if hasattr(tensor, "detach") else tensor, np.float64)


def _digest(vae):
    digest = hashlib.sha256()
    for path, t in _walk([vae.decoder, _get(vae, "post_quant_conv", "conv2")], set()):
        if hasattr(t, "shape"):
            digest.update(f"{path} {t.dtype} {tuple(t.shape)}".encode())
            if hasattr(t, "detach"):
                t = t.detach().cpu().contiguous().flatten().view(import_module("torch").uint8).numpy()
            digest.update(np.ascontiguousarray(t))
    return digest.hexdigest()


def _torch_weight_signature(vae):
    """Changes with any versioned write to the weights. None if a weight has no version."""
    parts = _walk([vae.decoder, _get(vae, "post_quant_conv", "conv2")], set())
    tensors = [(path, t) for path, t in parts if hasattr(t, "shape")]
    if any(not hasattr(t, "data_ptr") or t.is_inference() for _, t in tensors):
        return None
    return [(path, id(t), t._version, t.data_ptr(), tuple(t.shape), t.dtype) for path, t in tensors]


def detect_vae_architecture(vae):
    (wan, grouped), kinds = VAEArchitectureKind, set()
    for _, node in _walk(_get(vae, "decoder"), set()):
        shape = getattr(_get(node, "gamma", "scale"), "shape", ())
        if hasattr(node, "num_groups"):
            kinds.add(grouped)
        elif max(shape, default=0) == math.prod(shape) > 1:
            kinds.add(wan)
    _need(len(kinds) == 1, f"need one kind of norm, got {sorted(kinds)}")
    return kinds.pop()


def _need(condition, message):
    if not condition:
        raise ValueError(message)


def _conv(m):
    inner = m if hasattr(m, "weight") else _get(m, "conv")
    c_out, c_in, *kernel = getattr(_get(inner, "weight"), "shape", (0, 0, 0))
    t, h, w = (1, 1, 1, *kernel)[-3:]
    _need({t, h} <= {1, 3} and h == w, f"unsupported kernel {kernel}")
    conv = NS(weight=inner.weight.reshape(c_out, c_in, t, h, w), bias=_get(inner, "bias"), causal=t == 3)
    conv.r, conv.first = h // 2, inner is not m  # first: history repeats the first frame
    conv.edge = "replicate" in (_get(m, "pad_mode"), _get(inner, "padding_mode"))
    return conv


def _graph(decoder, ops=None, latents=(), strips=((0, 1),)):
    """The decoder as nested functions (t, a, b) -> rows a to b of step t."""
    vae, h = decoder.vae, strips[-1][1]
    d, post = vae.decoder, _get(vae, "post_quant_conv", "conv2")
    g = NS(folded=decoder.folded, ops=ops, latents=latents, plan=strips, k=1, ft=1, h=h, strips=[(0, h)])
    g.grouped = detect_vae_architecture(vae) != "WAN_RMS_CAUSAL"
    g.conditioned = any(hasattr(node, "norm_layer") for _, node in _walk(d, set()))
    _need(post is None or not g.conditioned, "unsupported post_quant_conv")

    def x(t, a, b):
        return latents[t][:, a:b]

    x = x if post is None else _convolve(g, x, _conv(post))
    x = _convolve(g, x, _conv(_get(d, "conv_in", "conv1")))
    x = _visit(g, x, [_get(d, "mid_block", "middle"), _get(d, "up_blocks", "upsamples")])
    head = _get(d, "head") or (_get(d, "norm_out", "conv_norm_out"), _get(d, "conv_out"))
    x = _norm_conv(g, x, head[0], head[-1])
    s = math.isqrt(len(_conv(head[-1]).weight) // 3)  # patch size
    g.k *= s
    g.output = lambda t, a, b: _spread(ops, x(t, a // s, b // s), "cfji", 3, 1, s, s)
    return g


def _spread(ops, x, order, *sizes):
    """Split the channels: f goes into time, i into rows, j into columns."""
    (t, h, w, _), n = x.shape, dict(zip(order, sizes))
    x = ops.xp.einsum(f"thw{order}->tfhiwjc", x.reshape(t, h, w, *sizes))
    return x.reshape(t * n["f"], h * n["i"], w * n["j"], n["c"])


def _lone(g, frames, t):
    """1 if the leading frame of step t is not doubled in time."""
    return frames % 2 if g.conditioned else int(t == 0)


def _history(g, conv, gamma=None):
    """Prepends the last two frames of the previous step."""
    ring = None

    def push(t, x, skip=0):
        nonlocal ring
        if t == 0:
            ring = x[[0, 0]] * int(conv.first)
        x, ring = g.ops.ring(x[skip:], ring, gamma)
        return x

    return push if conv.causal else lambda t, x: x


def _hold(g, src, finish=list):
    """Compute all strips and steps before going on."""
    strips, k, n, pieces = g.strips, g.k, len(g.latents), []

    def get(t, a, b):
        nonlocal src, pieces
        if src:
            pieces = [g.ops.hold(src(i, k * y, k * end)) for y, end in strips for i in range(n)]
            src = None  # frees it
            pieces = finish(pieces)
        near = [(k * y, x) for (y, end), x in zip(strips, pieces[t::n]) if max(a, k * y) < min(b, k * end)]
        return g.ops.xp.concat([g.ops.fetch(x[:, max(a - y, 0) : b - y]) for y, x in near], 1)

    return get


def _tap(g, src):
    """src for a body, then fewer rows for its shortcut."""
    if g.grouped or g.k == 1:
        return _hold(g, src)
    last = [-1, 0, 0]

    def get(t, a, b):
        if t != last[0] or a < last[1] or b > last[2]:
            last[:] = t, a, b, src(t, a, b)
        return last[3][:, a - last[1] : b - last[1]]

    return get


def _convolve(g, src, conv, gamma=None):
    rows, push = g.h * g.k, _history(g, conv, gamma)

    def get(t, a, b):
        a, b = a - conv.r, b + conv.r
        top, end = max(0, a), min(rows, b)
        x = push(t, src(t, top, end))
        return g.ops.conv(x, conv, top - a, b - end)

    return get


def _norm_conv(g, src, norm, conv):
    conv = _conv(conv)
    if g.grouped:
        return _convolve(g, _group_norm(g, src, norm), conv)
    _need(conv.causal and not conv.first, "unsupported RMSNorm position")
    return _convolve(g, src, conv, _get(norm, "gamma", "scale"))


def _group_norm(g, src, m):
    norm, ops, k = _get(m, "norm_layer") or m, g.ops, g.k
    n = 1 if norm is m else len(g.latents)  # conditioned norms cover one step

    def finish(pieces):
        for i in range(n):
            pieces[i::n] = ops.group_norm(pieces[i::n], norm, norm is m)
        return pieces

    src = _hold(g, src, finish)
    if norm is m:
        return src
    scale, shift = _conv(m.conv_y), _conv(m.conv_b)

    def get(t, a, b):
        x, z = src(t, a, b), g.latents[t]
        one, n = _lone(g, len(x), t), len(x)
        z = z[[min(i, one) + max(i - one, 0) * (len(z) - one) // max(n - one, 1) for i in range(n)]]
        z = z[:, [y // k for y in range(a, b)]][:, :, [y // k for y in range(x.shape[2])]]
        return ops.silu(x * ops.conv(z, scale) + ops.conv(z, shift))

    return get


def _attention(g, src, m):
    _need(g.k == 1 and not g.conditioned and getattr(m, "heads", 1) == 1, "unsupported attention")
    ops, norm = g.ops, _get(m, "norm", "group_norm")
    *qkv, out = map(_conv, (m.to_qkv, m.proj) if hasattr(m, "to_qkv") else (m.to_q, m.to_k, m.to_v, m.to_out[0]))

    def finish(pieces):
        x = ops.xp.concat([ops.fetch(piece) for piece in pieces])
        y = ops.fetch(ops.group_norm([x], norm, False)[0]) if g.grouped else ops.rms(x, _get(norm, "gamma", "scale"))
        y, c = ops.xp.concat([ops.conv(y, conv) for conv in qkv], -1), x.shape[3]
        past = [slice(0 if g.grouped else i, i + 1) for i in range(len(x))]
        y = [ops.attend(y[i, ..., :c], y[p, ..., c : 2 * c], y[p, ..., 2 * c :]) for i, p in enumerate(past)]
        x = x + ops.conv(ops.xp.stack(y).reshape(x.shape), out)
        return [ops.hold(x[a:b]) for a, b in pairwise(np.cumsum([0, *map(len, pieces)]))]

    return _hold(g, src, finish)


def _res_parts(m):
    """The norms and convolutions of a resnet, and its shortcut convolution or None."""
    residual, side = _get(m, "residual"), _get(m, "conv_shortcut", "shortcut")
    parts = [residual[i] for i in (0, 2, 3, -1)] if residual else (m.norm1, m.conv1, m.norm2, m.conv2)
    return *parts, side if hasattr(_get(side, "conv") or side, "weight") else None


def _visit(g, src, m):
    if m is None:
        return src
    residual, short = _get(m, "residual"), _get(m, "avg_shortcut")
    if residual or hasattr(m, "norm1"):
        x = skip = _tap(g, src)
        *parts, side = _res_parts(m)
        x = _norm_conv(g, _norm_conv(g, x, *parts[:2]), *parts[2:])
        if side is not None:
            skip = _convolve(g, skip, _conv(side))
        return lambda t, a, b: x(t, a, b) + skip(t, a, b)
    if _get(m, "to_qkv", "to_q"):
        return _attention(g, src, m)
    if _get(m, "resample", "conv"):
        return _upsample(g, src, m)
    if parts := _get(m, "resnets", "upsamples"):
        if short is not None:
            src = _tap(g, src)
        parts = zip_longest(parts, _get(m, "attentions") or ())
        x = _visit(g, src, [*parts, _get(m, "upsamplers", "upsampler")])
        return x if short is None else _repeat(g, x, src, short)
    _need(hasattr(m, "__getitem__"), f"unknown decoder part {type(m).__name__}")
    for part in m:
        src = _visit(g, src, part)
    return src


def _repeat(g, x, skip, m):
    """Add the shortcut that repeats channels."""
    ft, fs, c = m.factor_t, m.factor_s, m.out_channels

    def get(t, a, b):
        y, z, n = x(t, a, b), skip(t, a // fs, -(-b // fs)), c * ft * fs * fs
        z = _spread(g.ops, z[..., [i * z.shape[3] // n for i in range(n)]], "cfij", c, ft, fs, fs)
        return y + z[(ft - 1) * (t == 0) :, a % fs : a % fs + b - a]

    return get


def _upsample(g, src, m):
    time, conv, ops = _get(m, "time_conv"), _conv((_get(m, "resample") or [m.conv])[-1]), g.ops
    ft, *fs = getattr(m, "upsample_factor", (1 + bool(_get(m, "compress_time")), 2, 2))
    _need(ft in (1, 2) and fs == [2, 2] and conv.r, f"unsupported upsampling {(ft, *fs)}")
    if g.k == 1:
        src, g.strips = _hold(g, src), g.plan
    if time:
        time, ft = _conv(time), 2
        push = _history(g, time)
    if id(m) not in g.folded:
        taps = map(v3.fold_nearest2x_conv3x3_to_2x2_np, np.moveaxis(_host(conv.weight), 2, 0))
        g.folded[id(m)] = np.stack([*taps], 2)
    bias, conv.weight, conv.bias = conv.bias, g.folded[id(m)], None

    def longer(t, a, b):
        x = src(t, a, b)
        lone = _lone(g, len(x), t)
        if not time:
            return x if ft == 1 else x[[i // 2 for i in range(lone, 2 * len(x))]]
        y = push(t, x, lone)
        y = [_spread(ops, ops.conv(y, time), "fcij", 2, x.shape[3], 1, 1)] if len(y) > 2 else []
        return ops.xp.concat([x[:lone], *y])

    x = _convolve(g, longer, conv)
    g.k, g.ft = 2 * g.k, ft * g.ft
    return lambda t, a, b: ops.unshuffle(x(t, a // 2, (b + 1) // 2), bias, a % 2, b - a)


class _NumpyOps:
    xp = np
    load = fetch = hold = staticmethod(_host)

    def conv(self, x, conv, top=0, bottom=0):
        w = self.load(conv.weight)
        x = np.pad(x, ((0, 0), (top, bottom), (conv.r, conv.r), (0, 0)), "edge" if conv.edge else "constant")
        t, h, wd = (n - k + 1 for n, k in zip(x.shape, w.shape[2:]))
        # Batch the pixels so matmul packs each strided weight slice only once per strip.
        y = sum(
            x[f : f + t, i : i + h, j : j + wd].reshape(-1, w.shape[1]) @ w[:, :, f, i, j].T
            for f, i, j in np.ndindex(w.shape[2:])
        ).reshape(t, h, wd, w.shape[0])
        return y if conv.bias is None else y + self.load(conv.bias)

    def ring(self, x, history, gamma=None):
        """x after the history, and the new history. gamma adds norm and SiLU."""
        x = self.xp.concat([history, x if gamma is None else self.silu(self.rms(x, gamma))])
        return x, x[[-2, -1]]

    def unshuffle(self, f, bias, y0, rows):
        return v3.unshuffle2x2_crop_bias_np(f, self.load(bias), out_y0=y0, h_out=rows)

    def silu(self, x):
        return x / (1 + self.xp.exp(-x))

    def rms(self, x, gamma):
        gamma = self.load(gamma).reshape(-1)
        return x / ((x * x).sum(-1, keepdims=True) ** 0.5).clip(1e-12) * (len(gamma) ** 0.5 * gamma)

    def group_norm(self, pieces, norm, silu):
        affine = self.load(norm.weight), self.load(norm.bias)
        out = v3.streaming_groupnorm_two_pass_np(pieces, *affine, num_groups=norm.num_groups, eps=norm.eps)
        return [self.silu(x) for x in out] if silu else out

    def attend(self, *qkv):
        q, k, v = (x.reshape(-1, x.shape[-1]) for x in qkv)
        scores = q @ k.T / q.shape[1] ** 0.5
        weights = np.exp(scores - scores.max(1, keepdims=True))
        return weights / weights.sum(1, keepdims=True) @ v

    def canvas(self, shape, residency):
        return np.empty(shape)


class _CudaOps(_NumpyOps):
    def __init__(self, dtype, ext=None):
        torch = self.xp = import_module("torch")
        self.f, self.loaded = torch.nn.functional, {}
        self.ext = ext if ext is not None else _load_v3_ext() or import_module(EXTENSION)
        self.dtype = torch.float32 if str(dtype)[-7:] in ("float32", "float64") else torch.bfloat16

    def load(self, tensor, dtype=None, layout=None):
        key = id(tensor), dtype, layout
        if key not in self.loaded:
            moved = self.fetch(self.xp.as_tensor(tensor).detach().to(dtype or self.dtype))
            moved = moved if layout is None else moved.to(memory_format=layout)
            self.loaded[key] = moved, tensor  # which keeps the id unique
        return self.loaded[key][0]

    def floats(self, tensor):
        return self.load(tensor, self.xp.float32).flatten()

    def fetch(self, x):
        return x.to("cuda").contiguous()

    def hold(self, x):
        return x.cpu().pin_memory() if self.residency is _HOST else x

    def conv(self, x, conv, top=0, bottom=0):
        x, pads = x.permute(3, 0, 1, 2)[None], (conv.r, conv.r, top, bottom, 0, 0)
        x = self.f.pad(x, pads, "replicate" if conv.edge else "constant")
        weight = self.load(conv.weight, layout=self.xp.channels_last_3d)
        x = self.f.conv3d(x, weight, None if conv.bias is None else self.load(conv.bias))
        return x[0].permute(1, 2, 3, 0).contiguous()

    def ring(self, x, history, gamma=None):
        if gamma is None:
            return super().ring(x, history)
        x, gamma, out = x.contiguous(), self.floats(gamma), x.new_empty((len(x) + 2, *x.shape[1:]))
        gain, copy = len(gamma) ** 0.5 * gamma, self.xp.empty_like(x)
        self.ext.ixapta_pack(9, x, None, None, copy, gain, history, out, 0)  # 9: copy, norm, SiLU, history
        return out, history

    def unshuffle(self, f, bias, y0, rows):
        out = f.new_empty((len(f), rows, 2 * f.shape[2] - 2, f.shape[3] // 4))
        self.ext.ixapta_unshuffle2x2_bias_only(f, self.floats(bias), out, y0)
        return out

    def group_norm(self, pieces, norm, silu):
        stats = self.xp.zeros(2 * norm.num_groups + 1, dtype=self.xp.float64, device="cuda")
        for x in pieces:
            self.ext.groupnorm_pass1_stats(self.fetch(x), stats)
        done, affine = [], (self.floats(norm.weight), self.floats(norm.bias))
        for x in map(self.fetch, pieces):
            out = self.xp.empty_like(x)
            self.ext.groupnorm_pass2_apply_pack(x, stats, *affine, norm.eps, silu, None, out)
            done.append(self.hold(out))
        return done

    def attend(self, *qkv):
        return self.f.scaled_dot_product_attention(*(x.reshape(1, -1, x.shape[-1]) for x in qkv))[0]

    def canvas(self, shape, residency):
        host = residency is _HOST
        return self.xp.empty(shape, dtype=self.dtype, device="cpu" if host else "cuda", pin_memory=host)


def _wan_parts(vae):
    """A Wan decoder taken apart, or None if its layout is another one."""
    d, mid = vae.decoder, _get(vae.decoder, "mid_block", "middle")
    blocks = [*(_get(d, "up_blocks") or ())]
    if not blocks:  # the original Wan code keeps one flat list
        blocks = [NS(resnets=[])]
        for m in _get(d, "upsamples") or ():
            if _get(m, "resample") is None:
                blocks[-1].resnets.append(m)
            else:
                blocks[-1].upsamplers = [m]
                blocks.append(NS(resnets=[]))
    if _get(mid, "resnets"):
        mid = [mid.resnets[0], *(_get(mid, "attentions") or ()), *mid.resnets[1:]]
    levels, ups = ([[*(_get(b, name) or ())] for b in blocks] for name in ("resnets", "upsamplers"))
    mid = [*(mid or ())]
    if len(mid) != 3 or [len(up) for up in ups] != [1, 1, 1, 0] or not all(levels):
        return None
    resnets = [*mid[::2], *(m for level in levels for m in level)]
    extras = [_get(b, "avg_shortcut", "upsampler") for b in blocks]
    if any(extras) or not all(_get(m, "residual") or hasattr(m, "norm1") for m in resnets):
        return None
    head = _get(d, "head") or (_get(d, "norm_out"), _get(d, "conv_out"))
    p = NS(mid=mid, levels=levels, resnets=resnets, post=_get(vae, "post_quant_conv", "conv2"))
    p.conv_in, p.norm_out, p.conv_out = _get(d, "conv_in", "conv1"), head[0], head[-1]
    p.norm, p.qkv, p.proj = (_get(mid[1], name) for name in ("norm", "to_qkv", "proj"))
    p.folds = [(_get(up, "resample") or [None])[-1] for (up,) in ups[:3]]
    p.times = [_get(up, "time_conv") for (up,) in ups[:3]]
    needed = [p.conv_in, p.norm_out, p.conv_out, p.norm, p.qkv, p.proj, *p.folds, *p.times[:2]]
    return None if any(m is None for m in needed) or p.times.pop() is not None else p


def _can_use_wan_v3_fast_path(vae, *, supported_channels=v3.V3_SUPPORTED_CHANNELS):
    """Whether _WanV3FastRuntime can decode this VAE. Only the structure counts."""
    if detect_vae_architecture(vae) != "WAN_RMS_CAUSAL" or (p := _wan_parts(vae)) is None:
        return False
    if max(map(len, p.levels[1:])) > 3:  # the strip plan has halo rows for three resnets per level
        return False
    norms, cubes, points = [p.norm, p.norm_out], [p.conv_in], [p.qkv, p.proj, *([] if p.post is None else [p.post])]
    for norm1, conv1, norm2, conv2, side in map(_res_parts, p.resnets):
        norms, cubes = [*norms, norm1, norm2], [*cubes, conv1, conv2]
        if side is not None:
            points.append(side)
        elif _conv(conv1).weight.shape[1] != _conv(conv2).weight.shape[0]:
            return False
    kinds = {(3, 3, 3): [*cubes, p.conv_out], (1, 1, 1): points, (1, 3, 3): p.folds, (3, 1, 1): p.times}
    for kernel, modules in kinds.items():
        if any(tuple(c.weight.shape[2:]) != kernel or c.first or c.edge for c in map(_conv, modules)):
            return False
    shapes = [getattr(_get(m, "gamma", "scale"), "shape", (0,)) for m in norms]
    if any(hasattr(_get(m, "bias"), "shape") for m in norms):  # diffusers has 0.0 for none
        return False
    widths = {*map(math.prod, shapes), *(_conv(m).weight.shape[0] for m in cubes)}
    doubled = all(c_out == 2 * c_in for c_out, c_in, *_ in (_conv(m).weight.shape for m in p.times))
    return doubled and _conv(p.conv_out).weight.shape[0] == 3 and widths <= set(supported_channels)


def _prep(tensor, device, dtype):
    """A weight as the kernels take it. The VAE itself is only read."""
    return import_module("torch").as_tensor(tensor).detach().to(device=device, dtype=dtype).contiguous()


def _prep_pair(conv, weight, layout, device, dtype):
    torch, bias = import_module("torch"), np.zeros(conv.weight.shape[0]) if conv.bias is None else conv.bias
    weight = _prep(weight, device, dtype).to(memory_format=getattr(torch, layout))
    return weight, _prep(bias, device, torch.float32)


def _prep_conv3d_nobias(mod, device, dtype):
    conv = _conv(mod)
    return _prep_pair(conv, conv.weight, "channels_last_3d", device, dtype)


def _prep_folded_conv2d(mod, device, dtype):
    conv = _conv(mod)
    folded = v3.fold_nearest2x_conv3x3_to_2x2_np(_host(conv.weight)[:, :, 0])
    return _prep_pair(conv, folded, "channels_last", device, dtype)


def _prep_linear_1x1(mod, device, dtype):
    conv = _conv(mod)
    weight = _prep(conv.weight, device, dtype).reshape(tuple(conv.weight.shape[:2]))
    return weight, None if conv.bias is None else _prep(conv.bias, device, dtype)


def _extract_norm_gamma(mod, device):
    weight, scale = _get(mod, "gamma", "scale"), getattr(mod, "scale", None)
    factor = scale if isinstance(scale, (int, float)) else math.prod(weight.shape) ** 0.5
    return _prep(weight, device, import_module("torch").float32).reshape(-1) * factor


def _carve(buffer, *shape):
    return buffer[: math.prod(shape)].view(shape)


def _ring_size(slot):
    return -(-2 * math.prod(slot[1:]) // 8) * 8  # the BF16 kernels need 16-byte alignment


class _WanV3FastRuntime:
    """Wan decoder on the fused kernels: the whole trunk, then strip by strip, one latent frame at a time.

    The kernels add the biases, so a convolution result y travels as (y, bias, shortcut or None, next ring).
    """

    def __init__(self, vae, dtype, device="cuda", ext=None):
        torch = self.torch = import_module("torch")
        self.f, self.dtype, self.device = torch.nn.functional, dtype, device
        self.ext = ext if ext is not None else _load_v3_ext() or import_module(EXTENSION)
        p = _wan_parts(vae)

        def cubes(*mods):
            return [_prep_conv3d_nobias(m, device, dtype) for m in mods]

        def points(*mods):
            return [None if m is None else _prep_linear_1x1(m, device, dtype) for m in mods]

        def gammas(*mods):
            return [_extract_norm_gamma(m, device) for m in mods]

        def resnet(m):
            r, (norm1, conv1, norm2, conv2, side) = NS(), _res_parts(m)
            (r.norm1, r.norm2), (r.conv1, r.conv2), (r.short,) = gammas(norm1, norm2), cubes(conv1, conv2), points(side)
            return r

        self.post, self.qkv, self.proj = points(p.post, p.qkv, p.proj)
        self.conv_in, self.conv_out, *self.times = cubes(p.conv_in, p.conv_out, *p.times)
        self.norm, self.norm_out = gammas(p.norm, p.norm_out)
        self.mid0, self.mid1 = resnet(p.mid[0]), resnet(p.mid[2])
        self.levels = [[*map(resnet, level)] for level in p.levels]
        self.folds = [_prep_folded_conv2d(m, device, dtype) for m in p.folds]

    def _conv3d_nobias(self, x_packed_thwc, w_cl3d, pad_hw=1):
        x = x_packed_thwc.permute(3, 0, 1, 2)[None]
        y = self.f.conv3d(x, w_cl3d, None, stride=1, padding=(0, pad_hw, pad_hw))
        return y[0].permute(1, 2, 3, 0).contiguous()  # copies only if it has to

    def _conv2d_folded(self, x_low_thwc, w_folded_cl2d):
        x = x_low_thwc.permute(0, 3, 1, 2)
        return self.f.conv2d(x, w_folded_cl2d, None, stride=1, padding=1).permute(0, 2, 3, 1).contiguous()

    def _run_resnet(self, y_prev, prev_cbias, res_prev, r, rings, ridx, arena_packed, skip_buf):
        t, *hwc = y_prev.shape
        mode = (9, 2, 4, 1)[2 * (res_prev is not None) + (prev_cbias is not None)]
        x, packed = _carve(skip_buf, t, *hwc), _carve(arena_packed, t + 2, *hwc)
        self.ext.ixapta_pack(mode, y_prev, prev_cbias, res_prev, x, r.norm1, rings[ridx], packed, 0)
        del y_prev  # the last reference, so the convolutions can reuse the memory
        return self._run_body(x, packed, r, rings, ridx, arena_packed)

    def _run_resnet_from_folded(self, f_in, conv2d_bias, out_y0, h_out, w_out, r, rings, ridx, arena_packed, skip_buf):
        t, c = f_in.shape[0], f_in.shape[3] // 4
        x, packed = _carve(skip_buf, t, h_out, w_out, c), _carve(arena_packed, t + 2, h_out, w_out, c)
        self.ext.ixapta_unshuffle2x2_pack(f_in, conv2d_bias, x, r.norm1, rings[ridx], packed, out_y0)
        del f_in
        return self._run_body(x, packed, r, rings, ridx, arena_packed)

    def _run_body(self, x, packed, r, rings, ridx, arena_packed):
        skip = x if r.short is None else self.f.linear(x, *r.short)
        y = self._conv3d_nobias(packed, r.conv1[0])
        packed = _carve(arena_packed, y.shape[0] + 2, *y.shape[1:])
        self.ext.ixapta_pack(0, y, r.conv1[1], None, None, r.norm2, rings[ridx + 1], packed, 0)
        del y
        return self._conv3d_nobias(packed, r.conv2[0]), r.conv2[1], skip, ridx + 2

    def _chain(self, state, resnets, rings, *buffers):
        state = [*state]
        for r in resnets:  # popping y leaves the only reference to _run_resnet
            state = [*self._run_resnet(state.pop(0), state[0], state[1], r, rings, state[2], *buffers)]
        return state

    def _level(self, folded, bias, y0, h, w, resnets, rings, ridx, *buffers):
        """folded is a list of one, for the same reason."""
        state = self._run_resnet_from_folded(folded.pop(), bias, y0, h, w, resnets[0], rings, ridx, *buffers)
        return self._chain(state, resnets[1:], rings, *buffers)

    def _finish(self, y, bias, skip, out):
        self.ext.ixapta_pack(8, y, bias, skip, out, None, None, out, 0)
        return out

    def _double(self, packed, time, arena_packed):
        """time_conv, whose channels become twice the frames."""
        y = self._conv3d_nobias(packed, time[0], 0)
        out = _carve(arena_packed, 2 * y.shape[0], *y.shape[1:3], y.shape[3] // 2)
        self.ext.fused_time_unshuffle_bias(y, time[1], out)
        return out

    # The causal convolutions in order, as (frames per step, rows, columns, channels). Each has a ring.
    def _res_slots(self, resnets, *thw):
        return [(*thw, len(gamma)) for r in resnets for gamma in (r.norm1, r.norm2)]

    def _trunk_slots(self, h, w):
        resnets = self.mid0, self.mid1, *self.levels[0]
        return [(1, h, w, self.conv_in[0].shape[1]), *self._res_slots(resnets, 1, h, w)]

    def _tail_slots(self, p, w, t_sub):
        (up0, up1), h2, h1 = (time[0].shape[1] for time in self.times), p.b2 - p.a2, p.b1 - p.a1
        slots = [(1, p.b8 - p.a8, w, up0), *self._res_slots(self.levels[1], 2, p.b4 - p.a4, 2 * w)]
        slots += [(2, p.b4_out - p.a4_out, 2 * w, up1), *self._res_slots(self.levels[2], t_sub, h2, 4 * w)]
        return [*slots, *self._res_slots(self.levels[3], t_sub, h1, 8 * w), (t_sub, h1, 8 * w, len(self.norm_out))]

    def _rings(self, storage, slots):
        """Every history starts as zeros."""
        rings, at = [], 0
        for slot in slots:
            rings.append(_carve(storage[at:], 2, *slot[1:]))
            at += _ring_size(slot)
        storage[:at].zero_()
        return rings

    def _run_trunk(self, z_single_ncdhw, host_trunk, trunk, tail_rings_storage, *buffers):
        """Fill trunk, [T, H, W, C], with the input of the first upsampler."""
        z, (arena_packed, skip_buf) = z_single_ncdhw[0].permute(1, 2, 3, 0).contiguous(), buffers
        if self.post is not None:
            z = self.f.linear(z, *self.post)
        frames, h, w, c_z = z.shape
        rings = self._rings(tail_rings_storage, self._trunk_slots(h, w))
        for i in range(frames):
            if c_z % 8 == 0 or self.dtype == self.torch.float32:
                packed = _carve(arena_packed, 3, h, w, c_z)
                self.ext.causal_pack_crop(z[i : i + 1], rings[0], packed, 0)
            else:
                packed = self.torch.cat([rings[0], z[i : i + 1]])
                rings[0].copy_(packed[1:])
            state = self._conv3d_nobias(packed, self.conv_in[0]), self.conv_in[1], None, 1
            y, bias, skip, ridx = self._chain(state, [self.mid0], rings, *buffers)
            x, normed_attn = _carve(skip_buf, *y.shape), _carve(arena_packed, *y.shape)
            self.ext.ixapta_pack(3, y, bias, skip, x, self.norm, None, normed_attn, 0)
            qkv = self.f.linear(normed_attn, *self.qkv).reshape(1, 1, h * w, -1).chunk(3, -1)
            y = self.f.linear(self.f.scaled_dot_product_attention(*qkv).reshape(y.shape), *self.proj)
            y, bias, skip, _ = self._chain((y, None, x, ridx), [self.mid1, *self.levels[0]], rings, *buffers)
            out = self._finish(y, bias, skip, skip if host_trunk else trunk[i : i + 1])
            if host_trunk:
                trunk[i : i + 1].copy_(out, non_blocking=True)

    def _run_strip(self, p, trunk, t_sub, dst, dst_y0, rings, *buffers):
        """Decode the rows of one strip into dst, [3, T, H, W]."""
        (_, res1, res2, res3), (fold0, fold1, fold2) = self.levels, self.folds
        w, t_out_cursor, arena_packed = trunk.shape[2], 0, buffers[0]
        size1, size2, size3 = (p.b4 - p.a4, 2 * w), (p.b2 - p.a2, 4 * w), (p.b1 - p.a1, 8 * w)
        for i in range(trunk.shape[0]):
            x = trunk[i : i + 1, p.a8 : p.b8].to(device=self.device, non_blocking=True)
            if i > 0:  # the first latent frame is one video frame, the others are four
                packed = _carve(arena_packed, 3, *x.shape[1:])
                self.ext.ixapta_pack(7, x, None, None, None, None, rings[0], packed, 0)
                x = self._double(packed, self.times[0], arena_packed)
            at = fold0[1], p.up0_out_y0, *size1, res1, rings, 1, *buffers
            y, bias, skip, ridx = self._level([self._conv2d_folded(x, fold0[0])], *at)
            if i == 0:
                x, y0 = self._finish(y, bias, skip, skip), p.up1_first_out_y0
            else:
                packed = _carve(arena_packed, y.shape[0] + 2, p.b4_out - p.a4_out, *y.shape[2:])
                self.ext.ixapta_pack(5, y, bias, skip, None, None, rings[ridx], packed, p.up1_tc_src_y0)
                x, y0 = self._double(packed, self.times[1], arena_packed), p.up1_stream_out_y0
            del y, skip
            f, first = self._conv2d_folded(x, fold1[0]), ridx + 1
            for ts in range(0, f.shape[0], t_sub):
                at = fold1[1], y0, *size2, res2, rings, first, *buffers
                y, bias, skip, ridx = self._level([f[ts : ts + t_sub]], *at)
                x = self._finish(y, bias, skip, skip)
                del y, skip
                at = fold2[1], p.up2_out_y0, *size3, res3, rings, ridx, *buffers
                y, bias, skip, ridx = self._level([self._conv2d_folded(x, fold2[0])], *at)
                packed = _carve(arena_packed, y.shape[0] + 2, *y.shape[1:])
                self.ext.ixapta_pack(6, y, bias, skip, None, self.norm_out, rings[ridx], packed, 0)
                del y, skip
                rgb, crop = self._conv3d_nobias(packed, self.conv_out[0]), (p.final_crop_y0, 0, p.final_out_h, 8 * w)
                self.ext.clamp_bias_crop_scatter(rgb, self.conv_out[1], dst, *crop, t_out_cursor, dst_y0, 0)
                t_out_cursor += rgb.shape[0]

    def decode(self, z_ncdhw, config):
        """Latents [B, C, T, H, W] to clamped video. sub_t counts video frames, up to the four of a latent frame."""
        host_trunk, host_output = (r is _HOST for r in (config.trunk_residency, config.output_residency))
        t_sub, gpu = min(4, max(1, config.sub_t)), {"dtype": self.dtype, "device": self.device}
        pinned = {"dtype": self.dtype, "device": "cpu", "pin_memory": True}
        with self.torch.no_grad():
            z, empty = _prep(z_ncdhw, self.device, self.dtype), self.torch.empty
            batch, _, t_lat, h_lat, w_lat = z.shape
            t_out, w_out = 4 * t_lat - 3, 8 * w_lat
            plans = v3.compute_strip_plan_v3(h_lat, config.num_strips, spatial_scale=8)
            tails = [self._tail_slots(p, w_lat, t_sub) for p in plans]
            stages = [self._trunk_slots(h_lat, w_lat), *tails]
            slots = [slot for stage in stages for slot in stage]
            tail_rings_storage = empty(max(sum(map(_ring_size, stage)) for stage in stages), **gpu)
            arena_packed = empty(max((t + 2) * math.prod(hwc) for t, *hwc in slots), **gpu)
            skip_buf = empty(max(map(math.prod, slots)), **gpu)
            trunk = empty((t_lat, h_lat, w_lat, self.times[0][0].shape[1]),**(pinned if host_trunk else gpu))
            out_video = empty((batch, 3, t_out, 8 * h_lat, w_out), **(pinned if host_output else gpu))
            if host_output:
                strip_out_gpu = empty(3 * t_out * max(p.final_out_h for p in plans) * w_out, **gpu)
            for b in range(batch):
                self._run_trunk(z[b : b + 1], host_trunk, trunk, tail_rings_storage, arena_packed, skip_buf)
                for p, tail in zip(plans, tails):
                    dst, dst_y0, rings = out_video[b], p.final_dst_y0, self._rings(tail_rings_storage, tail)
                    if host_output:
                        dst, dst_y0 = _carve(strip_out_gpu, 3, t_out, p.final_out_h, w_out), 0
                    self._run_strip(p, trunk, t_sub, dst, dst_y0, rings, arena_packed, skip_buf)
                    if host_output:
                        rows = out_video[b, :, :, p.final_dst_y0 :][:, :, : p.final_out_h]
                        for c, t in np.ndindex(3, t_out):  # each piece is contiguous, so none is staged
                            rows[c, t].copy_(dst[c, t], non_blocking=True)
            if host_output:
                self.torch.cuda.synchronize()
        return out_video


class IxiCausalVAE3DDecoder:
    def __init__(self, vae, *, preset=WavefrontPreset.BALANCED, config=None, backend=DecoderBackend.AUTO):
        self.vae, self.preset, self.backend = vae, WavefrontPreset(preset), DecoderBackend(backend)
        self.weight_sha256, self.folded = _digest(vae), {}
        self._torch_weight_sig, self._fast_runtimes = _torch_weight_signature(vae), {}
        self.graph, self.config = _graph(self), config
        self.plan([1] * 5)  # checks config

    @property
    def vae(self):
        """Standalone decoders own the VAE. Cached ComfyUI decoders can borrow it."""
        return self._vae() if isinstance(self._vae, weakref.ref) else self._vae

    @vae.setter
    def vae(self, owner):
        self._vae = owner

    def plan(self, latent_shape, config=None):
        (_, _, t, h, w), g, (auto, rms, two_pass) = latent_shape, self.graph, NormStrategy
        config = config or self.config
        if config is None:
            scales = {"spatial_scale": g.k, "temporal_scale": g.ft}
            config = resolve_preset_schedule(self.preset, h_lat=h, w_lat=w, t_lat=t, **scales)
        validate_decode_config(config)
        norm = two_pass if g.grouped else rms
        same = (config.spatial_scale, config.temporal_scale) == (g.k, g.ft)
        _need(same and config.norm_strategy in (auto, norm), f"the VAE has {norm}, scales {g.k} and {g.ft}")
        return replace(config, norm_strategy=norm)

    def _arithmetic(self, z):
        gpu = self.backend == "CUDA_V3" or self.backend == "AUTO" and hasattr(z, "detach")
        if gpu and find_spec("torch") and import_module("torch").cuda.is_available():
            ext = _load_v3_ext()
            if ext is not None:
                return _CudaOps(_conv(_get(self.vae.decoder, "conv_in", "conv1")).weight.dtype, ext=ext)
        needs = f"GPU decoding needs CUDA, torch and either {v3.V3_C_ABI_LIBRARY} or {EXTENSION}"
        if self.backend == "CUDA_V3":
            raise RuntimeError(needs)
        if gpu:
            warnings.warn(f"slow NumPy decode: {needs}", RuntimeWarning, 4)
        return _NumpyOps()

    def _fast_runtime(self, ops):
        """None if this VAE or backend has no fast path."""
        key = getattr(ops, "dtype", None), "cuda"
        if key not in self._fast_runtimes:
            fits = isinstance(ops, _CudaOps) and _can_use_wan_v3_fast_path(self.vae)
            self._fast_runtimes[key] = _WanV3FastRuntime(self.vae, *key, ext=ops.ext) if fits else None
        return self._fast_runtimes[key]

    def decode(self, z, *, config=None):
        """Latents [B, C, T, H, W] to video [B, 3, T, H, W] in [-1, 1]."""
        config = self.plan(z.shape, config)
        touched = self._torch_weight_sig is None or _torch_weight_signature(self.vae) != self._torch_weight_sig
        if touched and _digest(self.vae) != self.weight_sha256:
            raise VAEPatchError("the decoder weights changed")
        ops, g, (batch, _, frames, h, w) = self._arithmetic(z), self.graph, z.shape
        if runtime := self._fast_runtime(ops):
            video = runtime.decode(z, config)
            return video.to(z.dtype) if hasattr(z, "detach") else _host(video).astype(z.dtype)
        ops.residency, size = config.trunk_residency, config.sub_t
        first = frames % size or size
        if g.conditioned:  # its norms need the VAE's own chunks
            size = getattr(self.vae, "num_latent_frames_batch_size", 2)
            first = min(frames, size + frames % size)
        cuts = [0, *range(first, frames + 1, size)]
        ends = [max(g.ft * cut - (g.ft - 1) * _lone(g, first, 0), 0) for cut in cuts]
        plans = v3.compute_strip_plan_v3(h, config.num_strips, spatial_scale=g.k)
        strips = [(p.final_dst_y0 // g.k, (p.final_dst_y0 + p.final_out_h) // g.k) for p in plans]
        canvas = ops.canvas((batch, 3, ends[-1], g.k * h, g.k * w), config.output_residency)
        for latent, video in zip(ops.xp.moveaxis(ops.load(z), 1, 4), canvas):
            output = _graph(self, ops, [latent[a:b] for a, b in pairwise(cuts)], strips).output
            for a, b in strips:
                rows = g.k * a, g.k * b
                for t, (t0, t1) in enumerate(pairwise(ends)):
                    video[:, t0:t1, slice(*rows)] = ops.xp.moveaxis(output(t, *rows), 3, 0).clip(-1, 1)
        if not hasattr(z, "detach"):
            return _host(canvas).astype(z.dtype)
        return canvas.to(z.dtype) if hasattr(canvas, "to") else z.new_tensor(canvas)

    def __call__(self, z, return_dict=True, *, return_mode=None):
        sample = self.decode(z)
        modes = {"DECODER_OUTPUT": DecoderOutput(sample), "TUPLE": (sample,), "TENSOR": sample}
        return modes[return_mode or ("DECODER_OUTPUT" if return_dict else "TUPLE")]


@dataclass
class VAEPatchHandle:
    decoder: IxiCausalVAE3DDecoder
    own: dict  # the decode set on the instance, if any
    lifecycle: PatchLifecycle = PatchLifecycle.ATTACHED


def patch_causal_vae3d_decoder(vae, *, preset=WavefrontPreset.BALANCED, config=None, backend=DecoderBackend.AUTO):
    """Replace vae.decode on this instance only. config wins over preset."""
    if isinstance(vae.decode, IxiCausalVAE3DDecoder):
        raise VAEPatchError("this VAE is already patched")
    own = {k: v for k, v in vars(vae).items() if k == "decode"}
    vae.decode = decoder = IxiCausalVAE3DDecoder(vae, preset=preset, config=config, backend=backend)
    return VAEPatchHandle(decoder, own)


def unpatch_causal_vae3d_decoder(handle):
    if handle.lifecycle is PatchLifecycle.ATTACHED:
        own = vars(handle.decoder.vae)
        if own.get("decode") is not handle.decoder:
            raise VAEPatchError("vae.decode was replaced")
        del own["decode"]
        own.update(handle.own)
        handle.lifecycle = PatchLifecycle.UNPATCHED
    return handle.lifecycle
