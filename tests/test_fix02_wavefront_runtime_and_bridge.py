import json
from contextlib import nullcontext
from functools import partial
from pathlib import Path
from types import SimpleNamespace as NS

import numpy as np
import pytest

from causal_vae3d import diffusers_dropin as dd
from causal_vae3d import v3_wavefront_bridge as v3

GPU, HOST = dd.TensorResidency
REF, raw = dd._NumpyOps(), np.asarray
# The steps of each ixapta_pack mode: Bias, Add res, write X_out, Norm, SiLU, Ring
STEPS = "BNSR BAXNSR BXNSR BAXN AXNSR BAR BANSR R BAX".split()


class Fake(np.ndarray):
    """float64 values with the labels of a torch tensor."""

    dtype, device, layout, _version = "float64", "cpu", None, 0
    permute, contiguous = np.ndarray.transpose, np.ndarray.copy
    detach = numpy = cpu = double = lambda self: self
    is_contiguous, is_inference = (lambda self: self.flags.c_contiguous), lambda self: False
    data_ptr, zero_ = (lambda self: self.ctypes.data), lambda self: self.fill(0)
    chunk = np.split

    def __array_finalize__(self, source):
        self.__dict__.update(getattr(source, "__dict__", {}))

    def to(self, dtype=None, device=None, memory_format=None, non_blocking=False):
        new = dtype or self.dtype, device or self.device, memory_format or self.layout
        same = new == (self.dtype, self.device, self.layout)
        return self if same else fake(self.copy(), **dict(zip(("dtype", "device", "layout"), new)))

    def copy_(self, source, non_blocking=False):
        assert self.shape == source.shape
        self[...] = source

    def view(self, *shape):
        return self if shape == ("uint8",) else self.reshape(*shape)


def fake(values, **labels):
    out = raw(values, np.float64).view(Fake)
    out.__dict__.update(labels)
    return out


def fake_torch(trace):
    def conv(x, w, r):
        assert (x.device, x.dtype) == (w.device, w.dtype) == ("cuda", "bfloat16")
        return fake(REF.conv(raw(x), NS(weight=w, bias=None, edge=False, r=r), r, r), **x.__dict__)

    def conv3d(x, w, bias, stride, padding):
        assert w.layout == "channels_last_3d"
        return conv(x[0].permute(1, 2, 3, 0), w, padding[1]).permute(3, 0, 1, 2)[None]

    def conv2d(x, w, bias, stride, padding):
        assert w.layout == "channels_last"
        return conv(x.permute(0, 2, 3, 1), w[:, :, None], padding).permute(0, 3, 1, 2)

    def empty(shape, dtype, device, pin_memory=False):
        trace.append(("empty", device, pin_memory))
        return fake(np.full(shape, np.nan), dtype=dtype, device=device)

    names = "float32 bfloat16 uint8 channels_last channels_last_3d".split()
    torch = NS(**dict(zip(names, names)), no_grad=nullcontext, empty=empty)
    f = NS(conv3d=conv3d, conv2d=conv2d, linear=lambda x, w, b: (x @ w.T + b).copy())
    f.scaled_dot_product_attention = lambda *qkv: fake(REF.attend(*map(raw, qkv)), **qkv[0].__dict__)
    torch.nn = NS(functional=f)
    torch.cuda = NS(is_available=lambda: True, synchronize=lambda: trace.append(("synchronize",)))
    torch.as_tensor = lambda t: t if isinstance(t, Fake) else fake(t)
    torch.cat = lambda parts: fake(np.concatenate(parts), **parts[0].__dict__)
    return torch


def fake_extension(trace):
    """The trace gets the frames and the integers of every call."""

    def ixapta_pack(mode, y, bias, res, x_out, gamma, ring, out, y0):
        steps = STEPS[mode]
        assert [s in steps for s in "BAXNR"] == [a is not None for a in (bias, res, x_out, gamma, ring)]
        x = sum(raw(a) for a in (y, bias, res) if a is not None)[:, y0 : y0 + out.shape[1]]
        if "X" in steps:
            x_out.copy_(x)
        x = REF.rms(x, gamma / len(gamma) ** 0.5) if "N" in steps else x
        x = REF.silu(x) if "S" in steps else x
        if "R" in steps:
            x, ring[:] = REF.ring(x, np.array(ring))
        out.copy_(x)

    def ixapta_unshuffle2x2_pack(f, bias, x_out, gamma, ring, out, y0):
        y = REF.unshuffle(f, 0 * bias, y0, out.shape[1])
        ixapta_pack(2, y, bias, None, x_out, gamma, ring, out, 0)

    def fused_time_unshuffle_bias(x, bias, out):
        out[::2], out[1::2] = np.split(raw(x + bias), 2, 3)

    def causal_pack_crop(x, ring, out, y0):
        ixapta_pack(7, x, None, None, None, None, ring, out, y0)

    def clamp_bias_crop_scatter(src, bias, out, y0, x0, h, w, t1, y1, x1):
        x = np.moveaxis(raw(src + bias)[:, y0 : y0 + h, x0 : x0 + w], 3, 0)
        out[:, t1 : t1 + len(src), y1 : y1 + h, x1 : x1 + w].copy_(x.clip(-1, 1))

    def call(kernel, *args):
        tensors = [a for a in args if isinstance(a, Fake)]
        for t in tensors:  # biases and gammas are always float32
            assert t.is_contiguous() and (t.device, t.dtype) == ("cuda", "float32" if t.ndim == 1 else "bfloat16")
        trace.append((kernel.__name__, len(tensors[0]), *(a for a in args if isinstance(a, int))))
        kernel(*args)

    kernels = ixapta_pack, ixapta_unshuffle2x2_pack, fused_time_unshuffle_bias, causal_pack_crop, clamp_bias_crop_scatter
    return NS(**{k.__name__: partial(call, k) for k in kernels})


def wan_vae(widths, make, c_z=8, grouped=False):
    """The layout of Wan 2.1, whose upsamplers halve the channels."""

    def conv(c, d, *kernel):
        return NS(weight=make(d, c, *kernel), bias=make(d))

    def norm(c):
        rms = NS(gamma=make(c, 1, 1, 1), scale=c**0.5, bias=0.0)
        return NS(num_groups=4, eps=1e-6, weight=make(c), bias=make(c)) if grouped else rms

    def resnet(c, d):
        r = NS(norm1=norm(c), conv1=conv(c, d, 3, 3, 3), norm2=norm(d), conv2=conv(d, d, 3, 3, 3))
        r.conv_shortcut = None if c == d else conv(c, d, 1, 1, 1)
        return r

    blocks, c, first = [], widths[0], widths[0]
    for i, d in enumerate(widths):
        up = NS(resample=[conv(d, d // 2, 3, 3)], time_conv=conv(d, 2 * d, 3, 1, 1) if i < 2 else None)
        blocks.append(NS(resnets=[resnet(c, d), resnet(d, d), resnet(d, d)], upsamplers=[up][: 3 - i]))
        c = d // 2
    attention = NS(norm=norm(first), to_qkv=conv(first, 3 * first, 1, 1), proj=conv(first, first, 1, 1))
    d = NS(up_blocks=blocks, conv_in=conv(c_z, first, 3, 3, 3), norm_out=norm(d), conv_out=conv(d, 3, 3, 3, 3))
    d.mid_block = NS(resnets=[resnet(first, first) for _ in "12"], attentions=[attention])
    return NS(decoder=d, post_quant_conv=conv(c_z, c_z, 1, 1, 1), decode=None)


@pytest.fixture
def host(monkeypatch):
    """A fake CUDA host for 8 and 16 channels: its trace, and a maker of weights."""
    trace, rng, fits = [], np.random.default_rng(7), dd._can_use_wan_v3_fast_path
    monkeypatch.setattr(dd, "import_module", {"torch": fake_torch(trace), dd.EXTENSION: fake_extension(trace)}.get)
    monkeypatch.setattr(dd, "find_spec", bool)
    monkeypatch.setattr(dd, "_can_use_wan_v3_fast_path", partial(fits, supported_channels={8, 16}))
    return trace, lambda *s: fake(rng.normal(size=s) / np.prod(s[1:]) ** 0.5, dtype="bfloat16")


@pytest.mark.parametrize("strips, sub_t, trunk, output, c_z", [
    (1, 4, GPU, GPU, 8), (2, 2, HOST, GPU, 4), (3, 1, HOST, HOST, 8)
])  # fmt: skip
def test_fast_decode(tmp_path, host, monkeypatch, strips, sub_t, trunk, output, c_z):
    trace, make = host
    vae, z = wan_vae((16, 16, 16, 8), make, c_z), np.random.default_rng(3).normal(size=(2, c_z, 3, 6, 1))
    config = dd.resolve_preset_schedule("SPEED", h_lat=6, w_lat=1, t_lat=3)
    expected = dd.IxiCausalVAE3DDecoder(vae, config=config, backend="NUMPY_REFERENCE").decode(z)
    config = dd.replace(config, num_strips=strips, sub_t=sub_t, trunk_residency=trunk, output_residency=output)
    handle = dd.patch_causal_vae3d_decoder(vae, config=config, backend="CUDA_V3")
    video = vae.decode(z).sample
    error = abs(video - expected).max()
    assert video.shape == (2, 3, 9, 48, 8) and error <= 1e-10

    seen = {name: [event[1:] for event in trace if event[0] == name] for name, *_ in trace}
    homes = GPU, GPU, GPU, trunk, output, *[GPU] * (output is HOST)  # one set for both videos and all strips
    assert seen["empty"] == [("cpu", True) if home is HOST else ("cuda", False) for home in homes]
    assert {mode for _, mode, _ in seen["ixapta_pack"]} == {*range(9)} and "fused_time_unshuffle_bias" in seen
    assert ("causal_pack_crop" in seen) == (c_z == 8) and ("synchronize" in seen) == (output is HOST)
    steps = [1, 1, 1] + 2 * [2, *[sub_t] * (8 // sub_t)]  # frames into each upsampler of a strip
    assert [frames for frames, _ in seen["ixapta_unshuffle2x2_pack"]] == 2 * strips * steps
    rows = [0] if output is HOST else range(0, 48, 48 // strips)
    starts = {event[5:7] for event in seen["clamp_bias_crop_scatter"]}
    assert starts == {(t, y) for t in (0, *range(1, 9, sub_t)) for y in rows}

    decoder, weight = handle.decoder, vae.decoder.conv_in.weight
    assert dd._digest(vae) == decoder.weight_sha256
    with monkeypatch.context() as patch:  # neither hashed nor prepared again
        patch.setattr(dd, "_digest", None)
        patch.setattr(dd, "_WanV3FastRuntime", None)
        assert np.array_equal(vae.decode(z).sample, video)
    weight[0] += 1
    weight._version += 1
    with pytest.raises(dd.VAEPatchError, match="weights changed"):
        vae.decode(z)
    assert dd.unpatch_causal_vae3d_decoder(handle) == "UNPATCHED" and vae.decode is None
    (tmp_path / "witness.json").write_text(json.dumps([float(error), len(trace), decoder.weight_sha256]))


def test_only_structure_counts(host):
    fits = dd._can_use_wan_v3_fast_path.func
    for widths in ((384, 384, 192, 96), (1024, 512, 256, 128)):  # Wan 2.1 and 2.2
        vae = wan_vae(widths, lambda *shape: np.broadcast_to(0.5, shape))
        assert fits(vae) is True and fits(vae, supported_channels={96}) is False
        vae.decoder.up_blocks[1].resnets *= 2  # needs more halo rows than strips have
        assert fits(vae) is False
    decoder = dd.IxiCausalVAE3DDecoder(wan_vae((16, 16, 16, 8), host[1], grouped=True), backend="CUDA_V3")
    assert fits(decoder.vae) is False and decoder._fast_runtime(decoder._arithmetic(0)) is None


def test_native_root(tmp_path):
    assert v3._resolve_native_root() == v3._NATIVE_ROOT == Path(__file__).resolve().parents[1] / "native"
    assert v3.assemble_v3_nvcc_argv(tmp_path)[-1] == str(v3._SOURCE) and v3._SOURCE.is_file()
    package, checkout = tmp_path / "lib/site-packages/causal_vae3d", tmp_path / "lib/native"
    source, find = package / "native/v3/ixapta_vae3d_v3_ops.cu", partial(v3._resolve_native_root, package / "bridge.py")
    source.parent.mkdir(parents=True)
    checkout.mkdir()
    assert find() == checkout  # the package has no sources yet
    source.touch()
    assert find() == package / "native"
    assert v3.assemble_v3_nvcc_argv(tmp_path, native_root=find())[-1] == str(source)
    build = partial(v3.run_v3_cuda_build_gate, native_root=find(), toolchain=tmp_path)
    assert build(tmp_path / "out").status == "TOOLCHAIN_ABSENT"
    with pytest.raises(ValueError, match="outside the repository"):
        build(package / "out")
