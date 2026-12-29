"""NumPy reference, strip schedule and offline compile gate of the kernels in native/v3. Arrays are [T, H, W, C]."""

import ctypes
import hashlib
import os
import re
import subprocess
import tempfile
from collections import namedtuple
from collections.abc import Sequence
from enum import StrEnum
from math import prod
from pathlib import Path
from typing import NamedTuple

import numpy as np

from causal_vae3d.cuda_build_gate import evaluate_ptxas_log

V3_SUPPORTED_CHANNELS = (96, 128, 192, 256, 384, 512, 1024)
V3_ARCHES = ("sm_86", "sm_89", "sm_90", "sm_90a", "sm_120")
V3_C_ABI_VERSION = 3
V3_C_ABI_LIBRARY = "libixapta_vae3d_v3.so"
V3_C_ABI_BF16 = 1
V3_C_ABI_FP32 = 2
_NATIVE_SENTINEL = Path("v3/ixapta_vae3d_v3_ops.cu")
_TOOLCHAIN = Path("/usr/local/cuda/bin")


def _resolve_native_root(module_file: Path | str | None = None) -> Path:
    """The native sources: inside an installed package, else at the top of the checkout."""
    origin = Path(__file__ if module_file is None else module_file).resolve()
    packaged = origin.parent / "native"
    checkout = origin.parents[2] / "native" if len(origin.parents) > 2 else packaged
    found = (packaged / _NATIVE_SENTINEL).is_file() or packaged.is_dir() and not checkout.is_dir()
    return packaged if found else checkout


_NATIVE_ROOT = _resolve_native_root()
_SOURCE = _NATIVE_ROOT / _NATIVE_SENTINEL
_REPO = _NATIVE_ROOT.parent


class V3DType(StrEnum):
    BF16 = "BF16"
    FP32 = "FP32"


class V3NormFamily(StrEnum):
    RMS_NORM_POINTWISE = "RMS_NORM_POINTWISE"
    GROUP_NORM_TWO_PASS_CANONICAL = "GROUP_NORM_TWO_PASS_CANONICAL"


class V3CompileTier(StrEnum):
    TIER1_FAST_AUDIT = "TIER1_FAST_AUDIT"
    FULL_PRODUCTION_MATRIX = "FULL_PRODUCTION_MATRIX"


# Tier 1 leaves out 8 of the 9 BF16 pack modes for each of the 7 channel counts.
_KERNELS = {V3CompileTier.TIER1_FAST_AUDIT: 28, V3CompileTier.FULL_PRODUCTION_MATRIX: 84}


class V3BuildStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    TOOLCHAIN_ABSENT = "TOOLCHAIN_ABSENT"


class V3BackendMode(StrEnum):
    CUDA_V3_NATIVE = "CUDA_V3_NATIVE"
    NUMPY_REFERENCE = "NUMPY_REFERENCE"


ChannelLanePlan = namedtuple("ChannelLanePlan", "channels lanes vec_q k_iters")
# Rows [a, b) of a strip at 1/8, 1/4, 1/2 and full resolution, then crop offsets.
StripPlanV3 = namedtuple(
    "StripPlanV3",
    "a8 b8 a4 b4 a4_out b4_out a2 b2 a2_out b2_out a1 b1 up0_out_y0 up1_first_out_y0 up1_stream_out_y0 "
    "up1_tc_src_y0 up2_out_y0 final_crop_y0 final_out_h final_dst_y0",
)


class V3BuildReport(NamedTuple):
    """registers and ptx_sha256 are keyed by mangled kernel name."""

    status: V3BuildStatus
    problems: tuple[str, ...]
    registers: dict[str, int]
    ptx_sha256: dict[str, str]
    total_production_kernels: int = _KERNELS[V3CompileTier.FULL_PRODUCTION_MATRIX]

    @property
    def audited_kernels(self) -> int:
        return len(self.registers)


def channel_lane_plan(channels: int) -> ChannelLanePlan:
    """Split a pixel into lanes of k_iters = 3 or 4 vectors of 8 channels."""
    if channels not in V3_SUPPORTED_CHANNELS:
        raise ValueError(f"unsupported channel count {channels}")
    k_iters = 4 if channels % 3 else 3
    return ChannelLanePlan(channels, channels // 8 // k_iters, channels // 8, k_iters)


def fold_nearest2x_conv3x3_to_2x2_np(weight_co_ci_3x3: np.ndarray) -> np.ndarray:
    """Fold nearest 2x upsampling and a 3x3 convolution into one 2x2 convolution per output phase."""
    w = np.asarray(weight_co_ci_3x3, np.float64)
    if w.ndim != 4 or w.shape[2:] != (3, 3):
        raise ValueError(f"expected weights [Co, Ci, 3, 3], got {w.shape}")
    folded = np.zeros((4, *w.shape[:2], 2, 2))
    for py, px, dy, dx in np.ndindex(2, 2, 3, 3):
        folded[2 * py + px, :, :, (py + dy + 1) // 2 - py, (px + dx + 1) // 2 - px] += w[:, :, dy, dx]
    return folded.reshape(-1, *folded.shape[2:])


def unshuffle2x2_crop_bias_np(
    f_in: np.ndarray, cbias: np.ndarray, *, out_y0: int = 0, h_out: int | None = None
) -> np.ndarray:
    """Pick the phase of every upsampled pixel from [T, H + 1, W + 1, 4 * C]."""
    f = np.asarray(f_in, np.float64)
    t, h_f, w_f, c4 = f.shape
    rows = 2 * (h_f - 1)
    h_out = rows - out_y0 if h_out is None else h_out
    if c4 % 4 or not 0 <= out_y0 < out_y0 + h_out <= rows:
        raise ValueError(f"cannot take {h_out} rows from {out_y0} of input {f.shape}")
    oy, ox = np.ogrid[out_y0 : out_y0 + h_out, : 2 * (w_f - 1)]
    phases = f.reshape(t, h_f, w_f, 4, c4 // 4)
    return phases[:, (oy + 1) // 2, (ox + 1) // 2, 2 * (oy % 2) + ox % 2] + cbias


def compute_strip_plan_v3(h_lat: int, num_strips: int, *, spatial_scale: int = 8) -> tuple[StripPlanV3, ...]:
    """Every level keeps 7 halo rows, for the upsampling and six 3x3 convolutions. conv_out needs an eighth."""
    if not 1 <= num_strips <= h_lat or spatial_scale < 8 or spatial_scale % 8:
        raise ValueError(f"cannot cut {h_lat} latent rows into {num_strips} strips at scale {spatial_scale}")
    plans, up = [], spatial_scale // 8
    for s in range(num_strips):
        y0, y1 = s * h_lat // num_strips, (s + 1) * h_lat // num_strips
        a1, b1 = max(0, 8 * y0 - 8), min(8 * h_lat, 8 * y1 + 8)
        a2_out, b2_out = a1 // 2, (b1 + 1) // 2
        a2, b2 = max(0, a2_out - 7), min(4 * h_lat, b2_out + 7)
        a4_out, b4_out = a2 // 2, (b2 + 1) // 2
        a4, b4 = max(0, a4_out - 7), min(2 * h_lat, b4_out + 7)
        a8, b8 = a4 // 2, (b4 + 1) // 2
        rows = (a8, b8, a4, b4, a4_out, b4_out, a2, b2, a2_out, b2_out, a1, b1)
        crops = (a4 - 2 * a8, a2 - 2 * a4, a2 - 2 * a4_out, a4_out - a4, a1 - 2 * a2)
        plans.append(StripPlanV3(*rows, *crops, up * (8 * y0 - a1), spatial_scale * (y1 - y0), spatial_scale * y0))
    return tuple(plans)


def streaming_groupnorm_two_pass_np(
    strips: Sequence[np.ndarray], gamma: np.ndarray, beta: np.ndarray, *, num_groups: int = 32, eps: float = 1e-6
) -> tuple[np.ndarray, ...]:
    """GroupNorm of a volume cut into strips: sum over all, then normalize each."""
    channels = strips[0].shape[-1]
    if channels % num_groups:
        raise ValueError(f"{channels} channels do not split into {num_groups} groups")
    size = channels // num_groups
    pixels = [np.asarray(strip, np.float64).reshape(-1, num_groups, size) for strip in strips]
    count = sum(x[:, 0].size for x in pixels)
    mean = sum(x.sum((0, 2)) for x in pixels) / count
    var = sum((x * x).sum((0, 2)) for x in pixels) / count - mean**2
    mean, std = (np.repeat(v, size) for v in (mean, np.sqrt(np.maximum(var, 0) + eps)))
    return tuple((strip - mean) / std * gamma + beta for strip in strips)


def assemble_v3_nvcc_argv(
    output_path: Path, *, arch: str = "sm_89", opt_level: int = 3,
    compile_tier: V3CompileTier = V3CompileTier.TIER1_FAST_AUDIT, toolchain: Path = _TOOLCHAIN,
    extra_flags: Sequence[str] = (), native_root: Path | None = None,
) -> tuple[str, ...]:  # fmt: skip
    """Only defines and include paths may be added, so no flag can relax the arithmetic."""
    if arch not in V3_ARCHES:
        raise ValueError(f"unsupported arch {arch!r}")
    if type(opt_level) is not int or opt_level not in range(4):
        raise ValueError(f"opt_level {opt_level!r} is not an integer from 0 to 3")
    if rejected := [flag for flag in extra_flags if not re.match("-[DI].", flag)]:
        raise ValueError(f"flags not allowed: {rejected}")
    tier = int(V3CompileTier(compile_tier) is V3CompileTier.TIER1_FAST_AUDIT)
    source = _SOURCE if native_root is None else Path(native_root).resolve() / _NATIVE_SENTINEL
    return (
        str(Path(toolchain) / "nvcc"), "--cubin", "--keep", f"--keep-dir={Path(output_path).parent}",
        f"--gpu-architecture={arch}", "--std=c++20", f"--optimize={opt_level}",
        "--ptxas-options=--verbose,--warn-on-spills,--warning-as-error", f"--ptxas-options=--opt-level={opt_level}",
        f"-DIXAPTA_VAE3D_V3_COMPILE_TIER={tier}", *extra_flags, "-o", str(output_path), str(source),
    )  # fmt: skip


def audit_v3_ptxas_log(
    log_text: str, *, arch: str = "sm_89", max_registers: int = 128, max_spill: int = 0
) -> V3BuildReport:
    """Judge every kernel in a ptxas log. No kernels or missing figures fail."""
    problems = evaluate_ptxas_log(log_text, arch, max_registers, max_spill).problems
    found = re.findall(r"entry function '([^']+)' for '(\w+)'.*?Used (\d+) registers", log_text, re.DOTALL)
    registers = {name: int(used) for name, target, used in found if target == arch}
    return V3BuildReport(V3BuildStatus.FAILED if problems else V3BuildStatus.PASSED, problems, registers, {})


def run_v3_cuda_build_gate(
    output_dir: Path, *, arch: str = "sm_89", opt_level: int = 3,
    compile_tier: V3CompileTier = V3CompileTier.TIER1_FAST_AUDIT, toolchain: Path = _TOOLCHAIN,
    native_root: Path | None = None,
) -> V3BuildReport:  # fmt: skip
    """Compile and judge every kernel of the tier. Only the full tier covers total_production_kernels."""
    out = Path(output_dir).resolve()
    repo_guard = _REPO if native_root is None else Path(native_root).resolve().parent
    if Path(tempfile.gettempdir()).resolve() not in out.parents or out.is_relative_to(repo_guard):
        raise ValueError(f"{out} must be inside the temporary directory and outside the repository")
    cubin, ptx = out / "v3.cubin", out / f"{_SOURCE.stem}.ptx"
    argv = assemble_v3_nvcc_argv(
        cubin, arch=arch, opt_level=opt_level, compile_tier=compile_tier, toolchain=toolchain, native_root=native_root
    )
    if not Path(argv[0]).is_file():
        return V3BuildReport(V3BuildStatus.TOOLCHAIN_ABSENT, (f"{argv[0]} not found",), {}, {})
    out.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")}
    run = subprocess.run(argv, capture_output=True, text=True, env=env)
    report = audit_v3_ptxas_log(run.stdout + run.stderr, arch=arch)
    lines = (line.split("//")[0].strip() for line in (ptx.read_text() if ptx.is_file() else "").splitlines())
    _, *parts = re.split(r"\.entry (\w+)", "\n".join(filter(None, lines)))
    digests = {name: hashlib.sha256(body.encode()).hexdigest() for name, body in zip(parts[::2], parts[1::2])}
    complete = len(digests) == _KERNELS[compile_tier] and digests.keys() == report.registers.keys()
    if run.returncode or not complete:
        found = f"nvcc exited {run.returncode} with {len(digests)} PTX kernels: {run.stderr[-2000:]}"
        report = report._replace(status=V3BuildStatus.FAILED, problems=(*report.problems, found))
    return report._replace(ptx_sha256=digests)


def assemble_v3_c_abi_nvcc_argv(
    output_path, *, arches=("sm_86", "sm_89", "sm_90"), opt_level=3,
    compile_tier=V3CompileTier.FULL_PRODUCTION_MATRIX, toolchain=_TOOLCHAIN, native_root=None,
) -> tuple[str, ...]:
    """Compile the exported launchers without the optional torch bindings."""
    arches = tuple(arches)
    if not arches or any(arch not in V3_ARCHES for arch in arches):
        raise ValueError(f"unsupported architectures {arches!r}")
    if type(opt_level) is not int or opt_level not in range(4):
        raise ValueError(f"opt_level {opt_level!r} is not an integer from 0 to 3")
    tier = int(V3CompileTier(compile_tier) is V3CompileTier.TIER1_FAST_AUDIT)
    source = _SOURCE if native_root is None else Path(native_root).resolve() / _NATIVE_SENTINEL
    return (
        str(Path(toolchain) / "nvcc"), "--shared", "-Xcompiler", "-fPIC", "--std=c++20",
        f"--optimize={opt_level}", f"--ptxas-options=--opt-level={opt_level}",
        *(f"--generate-code=arch=compute_{arch[3:]},code={arch}" for arch in arches),
        f"-DIXAPTA_VAE3D_V3_COMPILE_TIER={tier}", "-o", str(output_path), str(source),
    )


def build_v3_c_abi_library(
    output_dir, *, arches=("sm_86",), opt_level=3, compile_tier=V3CompileTier.FULL_PRODUCTION_MATRIX,
    toolchain=_TOOLCHAIN, native_root=None,
) -> Path:
    output = Path(output_dir) / V3_C_ABI_LIBRARY
    argv = assemble_v3_c_abi_nvcc_argv(
        output, arches=arches, opt_level=opt_level, compile_tier=compile_tier,
        toolchain=toolchain, native_root=native_root,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k not in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")}
    try:
        run = subprocess.run(argv, capture_output=True, text=True, env=env)
    except OSError as exc:
        raise RuntimeError(f"cannot run nvcc: {exc}") from exc
    if run.returncode or not output.is_file():
        raise RuntimeError(f"nvcc exited {run.returncode} building {output}: {run.stderr[-2000:]}")
    return output


class IxiV3Strip(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in ("T", "H_in", "W_in", "H_out", "W_out", "y0", "x0")]


class IxiV3Target(ctypes.Structure):
    _fields_ = [(name, ctypes.c_int) for name in ("T", "H", "W", "t0", "y0", "x0")]


def _v3_ptr(t, n, dtype):
    if t is None or not t.is_cuda or not t.is_contiguous() or t.dtype != dtype or t.numel() != n:
        raise RuntimeError(f"need {n} contiguous CUDA {dtype} elements")
    return ctypes.c_void_p(t.data_ptr())


def _v3_input(torch, x):
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise RuntimeError(f"unsupported dtype {x.dtype}")
    dtype = V3_C_ABI_FP32 if x.dtype == torch.float32 else V3_C_ABI_BF16
    return dtype, _v3_ptr(x, prod(x.shape), x.dtype)


class _V3Op:
    """Channel-last input and cropped output geometry shared by the launchers."""

    def __init__(self, torch, x, out, folds=1, y0=0):
        if len(x.shape) != 4 or len(out.shape) != 4 or x.shape[3] != folds * out.shape[3]:
            raise RuntimeError(f"bad shapes {x.shape}, {out.shape}")
        self.torch, self.type = torch, x.dtype
        self.dtype, self.src = _v3_input(torch, x)
        self.T, self.C = x.shape[0], out.shape[3]
        self.strip = IxiV3Strip(*x.shape[:3], *out.shape[1:3], y0, 0)

    def frames(self, t, count):
        return _v3_ptr(t, count * self.strip.H_out * self.strip.W_out * self.C, self.type)

    def floats(self, t, folds=1):
        return _v3_ptr(t, folds * self.C, self.torch.float32)

    def packed(self, ring, out):
        history = None if ring is None else self.frames(ring, 2)
        return history, self.frames(out, self.T if ring is None else self.T + 2), self.strip

    def stats(self, stats):
        groups = stats.numel() // 2
        return groups, self.src, _v3_ptr(stats, 2 * groups + 1, self.torch.float64)


class V3CAbiExt:
    """The torch extension's in-place operations on the current CUDA stream."""

    def __init__(self, cdll, torch_mod=None):
        self.lib, self._torch = cdll, torch_mod
        i, p, s = ctypes.c_int, ctypes.c_void_p, IxiV3Strip

        def bind(fn, *args):
            fn = getattr(fn, "__func__", fn)  # Python bound methods store attributes on their function.
            fn.restype, fn.argtypes = i, list(args)

        bind(cdll.ixapta_v3_abi_version)
        bind(cdll.ixapta_v3_pack_launch, i, i, i, p, p, p, p, p, p, p, s, p)
        bind(cdll.ixapta_v3_unshuffle2x2_pack_launch, i, i, p, p, p, p, p, p, s, p)
        bind(cdll.ixapta_v3_unshuffle2x2_bias_launch, i, i, p, p, p, s, p)
        bind(cdll.ixapta_v3_time_unshuffle_bias_launch, i, i, p, p, p, s, p)
        bind(cdll.ixapta_v3_causal_pack_crop_launch, i, i, p, p, p, s, p)
        bind(cdll.ixapta_v3_clamp_bias_crop_scatter_launch, i, p, p, p, s, IxiV3Target, p)
        bind(cdll.ixapta_v3_groupnorm_pass1_stats_launch, i, i, i, p, p, s, p)
        bind(cdll.ixapta_v3_groupnorm_pass2_apply_pack_launch, i, i, i, p, p, p, p, ctypes.c_float, i, p, p, s, p)

    @property
    def torch(self):
        if self._torch is None:
            import torch

            self._torch = torch
        return self._torch

    def _launch(self, fn, *args):
        stream = ctypes.c_void_p(self.torch.cuda.current_stream().cuda_stream)
        status = fn(*args, stream)
        if status != 0:
            raise RuntimeError(f"IxiV3Status {status}")

    def ixapta_pack(self, mode, y, bias, res, x_out, gamma, ring, out, y0):
        op = _V3Op(self.torch, y, out, y0=y0)
        self._launch(
            self.lib.ixapta_v3_pack_launch, op.dtype, mode, op.C, op.src,
            None if bias is None else op.floats(bias),
            None if res is None else _v3_ptr(res, y.numel(), y.dtype),
            None if x_out is None else op.frames(x_out, op.T),
            None if gamma is None else op.floats(gamma), *op.packed(ring, out),
        )

    def ixapta_unshuffle2x2_pack(self, f, bias, x_out, gamma, ring, out, y0):
        op = _V3Op(self.torch, f, out, 4, y0)
        self._launch(
            self.lib.ixapta_v3_unshuffle2x2_pack_launch, op.dtype, op.C, op.src, op.floats(bias),
            op.frames(x_out, op.T), op.floats(gamma), op.frames(ring, 2), op.frames(out, op.T + 2), op.strip,
        )

    def ixapta_unshuffle2x2_bias_only(self, f, bias, out, y0):
        op = _V3Op(self.torch, f, out, 4, y0)
        self._launch(
            self.lib.ixapta_v3_unshuffle2x2_bias_launch, op.dtype, op.C, op.src, op.floats(bias),
            op.frames(out, op.T), op.strip,
        )

    def fused_time_unshuffle_bias(self, x, bias, out):
        op = _V3Op(self.torch, x, out, 2)
        self._launch(
            self.lib.ixapta_v3_time_unshuffle_bias_launch, op.dtype, op.C, op.src, op.floats(bias, 2),
            op.frames(out, 2 * op.T), op.strip,
        )

    def causal_pack_crop(self, x, ring, out, y0):
        op = _V3Op(self.torch, x, out, y0=y0)
        self._launch(
            self.lib.ixapta_v3_causal_pack_crop_launch, op.dtype, op.C, op.src,
            op.frames(ring, 2), op.frames(out, op.T + 2), op.strip,
        )

    def clamp_bias_crop_scatter(
        self, src, bias, out, y0=0, x0=0, out_h=-1, out_w=-1, dst_t0=0, dst_y0=0, dst_x0=0,
    ):
        if len(src.shape) != 4 or src.shape[3] != 3 or tuple(out.shape[:-3]) not in ((3,), (1, 3)):
            raise RuntimeError(f"bad shapes {src.shape}, {out.shape}")
        dT, dH, dW = out.shape[-3:]
        sH = out_h if out_h > 0 else dH - dst_y0
        sW = out_w if out_w > 0 else dW - dst_x0
        strip = IxiV3Strip(*src.shape[:3], sH, sW, y0, x0)
        target = IxiV3Target(dT, dH, dW, dst_t0, dst_y0, dst_x0)
        self._launch(
            self.lib.ixapta_v3_clamp_bias_crop_scatter_launch, *_v3_input(self.torch, src),
            _v3_ptr(bias, 3, self.torch.float32), _v3_ptr(out, prod(out.shape), src.dtype), strip, target,
        )

    def groupnorm_pass1_stats(self, x, stats):
        op = _V3Op(self.torch, x, x)
        self._launch(self.lib.ixapta_v3_groupnorm_pass1_stats_launch, op.dtype, op.C, *op.stats(stats), op.strip)

    def groupnorm_pass2_apply_pack(self, x, stats, gamma, beta, eps, silu, ring, out):
        op = _V3Op(self.torch, x, out)
        self._launch(
            self.lib.ixapta_v3_groupnorm_pass2_apply_pack_launch, op.dtype, op.C, *op.stats(stats),
            op.floats(gamma), op.floats(beta), eps, int(silu), *op.packed(ring, out),
        )


def load_v3_c_abi_library(library_path=None, *, torch_mod=None) -> V3CAbiExt | None:
    """Prefer the bundled nvcc build, then the CMake install, unless a path was specified."""
    bundled = Path(__file__).resolve().parent / "_native" / V3_C_ABI_LIBRARY
    raw = os.environ.get("IXAPTA_VAE3D_V3_LIBRARY", str(bundled))
    path = Path(library_path or raw or bundled).resolve()
    if not path.is_file() and library_path is None and raw == str(bundled):
        path = Path(__file__).resolve().parent / "native" / "v3" / V3_C_ABI_LIBRARY
    if not path.is_file():
        return None
    try:
        cdll = ctypes.CDLL(str(path))
        if cdll.ixapta_v3_abi_version() == V3_C_ABI_VERSION:
            return V3CAbiExt(cdll, torch_mod=torch_mod)
    except (OSError, AttributeError):
        return None
    return None
