import ctypes
import gc
import sysconfig
import weakref
from copy import copy
from math import prod
from types import SimpleNamespace as NS
from unittest.mock import Mock

import numpy as np
import pytest

import setup
from comfyui_nodes import causal_vae3d_nodes as nodes
from causal_vae3d import diffusers_dropin as dd
from causal_vae3d import v3_wavefront_bridge as v3

SYMBOLS = (
    "ixapta_v3_abi_version", "ixapta_v3_pack_launch", "ixapta_v3_unshuffle2x2_pack_launch",
    "ixapta_v3_unshuffle2x2_bias_launch", "ixapta_v3_time_unshuffle_bias_launch", "ixapta_v3_causal_pack_crop_launch",
    "ixapta_v3_clamp_bias_crop_scatter_launch", "ixapta_v3_groupnorm_pass1_stats_launch",
    "ixapta_v3_groupnorm_pass2_apply_pack_launch",
)


def test_build_commands(tmp_path, monkeypatch):
    class Build:
        build_lib = tmp_path / "lib"

        def run(self):
            self.ran = True

        def get_outputs(self, include_bytecode):
            return []

    nvcc = tmp_path / "bin/nvcc"
    nvcc.parent.mkdir()
    nvcc.touch(0o755)
    monkeypatch.setenv("CUDA_HOME", str(tmp_path))
    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.setattr(setup, "find_spec", pytest.fail)
    assert setup.find_nvcc() == str(nvcc)
    env = {"IXAPTA_VAE3D_CUDA_ARCHES": "8.6;8.9"}
    kwargs = setup.build_setup_kwargs("CUDA_V3_C_ABI", env=env, base_build_py=Build)
    assert kwargs["options"]["bdist_wheel"]["plat_name"] == sysconfig.get_platform()
    assert "ext_modules" not in kwargs and set(kwargs["cmdclass"]) == {"build_py"}
    build = kwargs["cmdclass"]["build_py"]()
    output = Build.build_lib / setup.PACKAGE / "_native" / "libixapta_vae3d_v3.so"
    run = Mock()
    monkeypatch.setattr(setup.subprocess, "run", run)
    for key in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"):
        monkeypatch.setenv(key, "--invalid")
    build.run()
    assert build.ran and output.parent.is_dir() and str(output) in build.get_outputs()
    (argv,), options = run.call_args
    assert options["check"] and not {"NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS"} & options["env"].keys()
    expected = (
        str(nvcc), "--shared", "-Xcompiler", "-fPIC", "--std=c++20", "--optimize=3", "--ptxas-options=--opt-level=3",
        "--generate-code=arch=compute_86,code=sm_86", "--generate-code=arch=compute_89,code=sm_89",
    )
    end = "-o", str(output), str(v3._SOURCE)
    assert argv == (*expected, *end)
    bridge = v3.assemble_v3_c_abi_nvcc_argv(output, arches=("sm_86", "sm_89"), toolchain=nvcc.parent)
    assert bridge == (*expected, "-DIXAPTA_VAE3D_V3_COMPILE_TIER=0", *end)
    assert all("TORCH_EXT" not in flag for flag in (*argv, *bridge))
    run.return_value = NS(returncode=1, stderr="compiler error")
    with pytest.raises(RuntimeError, match="compiler error"):
        v3.build_v3_c_abi_library(tmp_path, toolchain=nvcc.parent)
    for arches, opt in [((), 3), (("sm_75",), 3), (("sm_86",), True), (("sm_86",), 4)]:
        with pytest.raises(ValueError):
            v3.assemble_v3_c_abi_nvcc_argv(output, arches=arches, opt_level=opt)
        with pytest.raises(ValueError):
            setup.c_abi_nvcc_argv(output, [int(a[3:]) for a in arches], opt, nvcc_path=nvcc)
    monkeypatch.setattr(setup, "find_nvcc", lambda: None)
    with pytest.raises(RuntimeError, match="needs nvcc"):
        setup.build_setup_kwargs("CUDA_V3_C_ABI", base_build_py=Build)


def test_build_and_load(tmp_path, monkeypatch):
    with pytest.raises(RuntimeError, match="nvcc"):
        v3.build_v3_c_abi_library(tmp_path, toolchain=tmp_path)
    if (v3._TOOLCHAIN / "nvcc").is_file():
        monkeypatch.setenv("NVCC_PREPEND_FLAGS", "--invalid")
        monkeypatch.setenv("NVCC_APPEND_FLAGS", "--invalid")
        path = v3.build_v3_c_abi_library(
            tmp_path, arches=("sm_86",), opt_level=0, compile_tier=v3.V3CompileTier.TIER1_FAST_AUDIT
        )
        assert path == tmp_path / "libixapta_vae3d_v3.so"
        ext = v3.load_v3_c_abi_library(library_path=path)
        assert ext.lib.ixapta_v3_abi_version() == 3 and ext._torch is None
        assert all(vars(ext.lib)[name].restype is ctypes.c_int for name in SYMBOLS)
        assert [len(vars(ext.lib)[name].argtypes) for name in SYMBOLS] == [0, 12, 10, 7, 7, 7, 7, 7, 13]
        # An invalid mode returns IXAPTA_V3_INVALID_MODE on the host before any CUDA launch.
        assert ext.lib.ixapta_v3_pack_launch(1, -1, 96, *([None] * 7), v3.IxiV3Strip(), None) == 5


class FakeCAbiLib(NS):
    def __init__(self):
        super().__init__(**{name: Mock(return_value=0) for name in SYMBOLS})
        self.ixapta_v3_abi_version.return_value = 3


class FakeTorch:
    bfloat16, float32, float64 = "bf16", "float32", "float64"
    nn = NS(functional=object())
    cuda = NS(is_available=lambda: True, current_stream=lambda: NS(cuda_stream=2**40 + 5))


class Tensor:
    device = "cuda"

    def __init__(self, *shape, dtype=FakeTorch.bfloat16):
        self.shape, self.dtype = shape, dtype

    def numel(self):
        return prod(self.shape)

    @property
    def is_cuda(self):
        return self.device == "cuda"

    def is_contiguous(self):
        return True

    def data_ptr(self):
        return id(self)


def check(fn, *expected):
    args = fn.call_args.args
    assert len(args) == len(fn.argtypes)
    assert isinstance(args[-1], ctypes.c_void_p) and args[-1].value == 2**40 + 5
    for got, want in zip(args[:-1], expected, strict=True):
        if isinstance(want, Tensor):
            assert isinstance(got, ctypes.c_void_p) and got.value == want.data_ptr()
        elif isinstance(got, v3.IxiV3Strip):
            assert (got.T, got.H_in, got.W_in, got.H_out, got.W_out, got.y0, got.x0) == want
        elif isinstance(got, v3.IxiV3Target):
            assert (got.T, got.H, got.W, got.t0, got.y0, got.x0) == want
        else:
            assert got == want


def test_all_launchers():
    lib = FakeCAbiLib()
    ext = v3.V3CAbiExt(lib, torch_mod=FakeTorch)
    x, res, f = Tensor(2, 5, 4, 96), Tensor(2, 5, 4, 96), Tensor(2, 3, 3, 384)
    skip, ring, out = Tensor(2, 3, 4, 96), Tensor(2, 3, 4, 96), Tensor(4, 3, 4, 96)
    bias, gamma = Tensor(96, dtype="float32"), Tensor(96, dtype="float32")
    crop, folded = (2, 5, 4, 3, 4, 1, 0), (2, 3, 3, 3, 4, 1, 0)
    ext.ixapta_pack(1, x, bias, res, skip, gamma, ring, out, 1)
    check(lib.ixapta_v3_pack_launch, 1, 1, 96, x, bias, res, skip, gamma, ring, out, crop)
    ext.ixapta_pack(8, x, bias, res, skip, None, None, skip, 1)
    check(lib.ixapta_v3_pack_launch, 1, 8, 96, x, bias, res, skip, None, None, skip, crop)
    ext.ixapta_unshuffle2x2_pack(f, bias, skip, gamma, ring, out, 1)
    check(lib.ixapta_v3_unshuffle2x2_pack_launch, 1, 96, f, bias, skip, gamma, ring, out, folded)
    ext.ixapta_unshuffle2x2_bias_only(f, bias, skip, 1)
    check(lib.ixapta_v3_unshuffle2x2_bias_launch, 1, 96, f, bias, skip, folded)
    time, b = Tensor(2, 3, 4, 192), Tensor(192, dtype="float32")
    ext.fused_time_unshuffle_bias(time, b, out)
    check(lib.ixapta_v3_time_unshuffle_bias_launch, 1, 96, time, b, out, (2, 3, 4, 3, 4, 0, 0))
    ext.causal_pack_crop(x, ring, out, 1)
    check(lib.ixapta_v3_causal_pack_crop_launch, 1, 96, x, ring, out, crop)
    src, rgb = Tensor(2, 7, 8, 3, dtype="float32"), Tensor(3, dtype="float32")
    dst = Tensor(3, 4, 6, 7, dtype="float32")
    ext.clamp_bias_crop_scatter(src, rgb, dst, dst_y0=2, dst_x0=3)
    scatter = lib.ixapta_v3_clamp_bias_crop_scatter_launch
    check(scatter, 2, src, rgb, dst, (2, 7, 8, 4, 4, 0, 0), (4, 6, 7, 0, 2, 3))
    batch = Tensor(1, *dst.shape, dtype="float32")
    ext.clamp_bias_crop_scatter(src, rgb, batch, 2, 1, 3, 5, 1, 2, 1)
    check(scatter, 2, src, rgb, batch, (2, 7, 8, 3, 5, 2, 1), (4, 6, 7, 1, 2, 1))
    stats, full = Tensor(7, dtype="float64"), (2, 5, 4, 5, 4, 0, 0)
    ext.groupnorm_pass1_stats(x, stats)
    check(lib.ixapta_v3_groupnorm_pass1_stats_launch, 1, 96, 3, x, stats, full)
    ext.groupnorm_pass2_apply_pack(x, stats, gamma, bias, 1e-5, True, None, res)
    check(lib.ixapta_v3_groupnorm_pass2_apply_pack_launch, 1, 96, 3, x, stats, gamma, bias, 1e-5, 1, None, res, full)
    lib.ixapta_v3_causal_pack_crop_launch.return_value = 7
    with pytest.raises(RuntimeError, match="IxiV3Status 7"):
        ext.causal_pack_crop(x, ring, out, 1)
    for bad in (Tensor(6, dtype="float64"), Tensor(7, dtype="float32")):
        with pytest.raises(RuntimeError):
            ext.groupnorm_pass1_stats(x, bad)
    with pytest.raises(RuntimeError):
        ext.clamp_bias_crop_scatter(src, rgb, Tensor(2, *dst.shape, dtype="float32"))
    res.device = "cpu"
    with pytest.raises(RuntimeError):
        ext.groupnorm_pass1_stats(res, stats)
    x.is_contiguous = lambda: False
    with pytest.raises(RuntimeError):
        ext.groupnorm_pass1_stats(x, stats)
    lib.ixapta_v3_groupnorm_pass1_stats_launch.assert_called_once()


def test_discovery(tmp_path, monkeypatch):
    monkeypatch.setattr(v3, "__file__", str(tmp_path / "bridge.py"))
    bundled = tmp_path / "_native" / v3.V3_C_ABI_LIBRARY
    cmake = tmp_path / "native/v3" / v3.V3_C_ABI_LIBRARY
    monkeypatch.setenv("IXAPTA_VAE3D_V3_LIBRARY", str(bundled))
    monkeypatch.setattr(dd, "find_spec", lambda name: None)
    assert dd._load_v3_ext() is None
    cmake.parent.mkdir(parents=True)
    cmake.write_bytes(b"broken")
    assert v3.load_v3_c_abi_library() is None
    lib = FakeCAbiLib()
    load = Mock(return_value=lib)
    monkeypatch.setattr(ctypes, "CDLL", load)
    assert dd._load_v3_ext(torch_mod=FakeTorch).torch is FakeTorch
    load.assert_called_once_with(str(cmake))
    assert v3.load_v3_c_abi_library(tmp_path / "missing") is None
    bundled.parent.mkdir()
    bundled.touch()
    assert v3.load_v3_c_abi_library().lib is lib
    load.assert_called_with(str(bundled))
    monkeypatch.setenv("IXAPTA_VAE3D_V3_LIBRARY", str(cmake))
    assert v3.load_v3_c_abi_library().lib is lib
    load.assert_called_with(str(cmake))
    monkeypatch.setattr(dd, "find_spec", bool)
    monkeypatch.setattr(dd, "import_module", pytest.fail)
    assert dd._load_v3_ext(library_path=bundled).lib is lib
    load.assert_called_with(str(bundled))
    lib.ixapta_v3_abi_version.return_value = 2
    assert v3.load_v3_c_abi_library() is None
    lib.ixapta_v3_abi_version.return_value = 3
    del lib.ixapta_v3_pack_launch
    assert v3.load_v3_c_abi_library() is None


class VAE:
    pass


class Weight(np.ndarray):
    _version = 0

    def data_ptr(self):
        return self.ctypes.data

    def is_inference(self):
        return False


@pytest.mark.parametrize("factory", [VAE, NS])
def test_decoder_reuse(factory, monkeypatch, tmp_path):
    hashed, prepared, digest = [], [], dd._digest
    lib = FakeCAbiLib()
    path = tmp_path / v3.V3_C_ABI_LIBRARY
    path.touch()
    monkeypatch.setenv("IXAPTA_VAE3D_V3_LIBRARY", str(path))
    monkeypatch.setattr(ctypes, "CDLL", lambda path: lib)
    monkeypatch.setattr(dd, "find_spec", lambda name: name == "torch")
    monkeypatch.setattr(dd, "import_module", {"torch": FakeTorch}.__getitem__)

    def count_hash(vae):
        hashed.append(id(vae))
        return digest(vae)

    class Runtime:
        def __init__(self, vae, dtype, device, ext):
            assert ext.lib is lib
            prepared.append(id(vae))

        def decode(self, z, config):
            return NS(to=lambda dtype: np.zeros((1, 3, 1, 1, 1)))

    monkeypatch.setattr(dd, "_digest", count_hash)
    monkeypatch.setattr(dd, "_can_use_wan_v3_fast_path", lambda vae: True)
    monkeypatch.setattr(dd, "_WanV3FastRuntime", Runtime)
    vae = factory()
    weight = np.ones((3, 3, 3, 3, 3)).view(Weight)
    conv = NS(weight=weight)
    vae.decoder = NS(conv_in=conv, conv_out=conv, norm_out=NS(gamma=np.ones(3).view(Weight)))
    samples = {"samples": NS(shape=(1, 3, 1, 1, 1), dtype="float32", detach=object())}
    decode = nodes.IxiVAEDecodeWavefront().decode
    nodes.clear_decoder_cache()
    for preset in ("BALANCED", dd.WavefrontPreset.BALANCED):
        images, = decode(samples, NS(first_stage_model=vae), preset=preset)
        assert images.shape == (1, 1, 1, 3)
    assert hashed == prepared == [id(vae)]
    clone = copy(vae)
    decode(samples, clone)
    decode(samples, vae, preset="SPEED")
    assert hashed == prepared == [id(vae), id(clone), id(vae)]
    assert nodes.get_cached_decoder(vae, "BALANCED").vae is vae
    more = [copy(vae) for _ in range(2)]
    for other in more:
        decode(samples, other)
    cache = nodes._DECODER_CACHE
    assert len(cache) == nodes._MAX_DECODER_CACHE == 4
    assert (id(clone), "BALANCED") not in cache and (id(vae), "BALANCED") in cache
    weight[0] += 1
    weight._version += 1
    with pytest.raises(dd.VAEPatchError, match="weights changed"):
        decode(samples, vae)
    if factory is VAE:
        ref = weakref.ref(vae)
        del vae
        gc.collect()
        assert ref() is None and len(cache) == 2
    nodes.clear_decoder_cache()
    assert not cache
