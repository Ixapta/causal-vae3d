"""Check the sources in native/v3 against the constraints of PyTorch and CUDA 12.4 builds, and compile the kernels."""

import os
import re
import shutil
import subprocess
from pathlib import Path

from causal_vae3d import v3_wavefront_bridge

KERNELS, TORCH_EXT, CMAKE = (
    f"native/v3/{name}" for name in ("ixapta_vae3d_v3_kernels.cuh", "ixapta_vae3d_v3_torch_ext.inl", "CMakeLists.txt")
)
# torch.utils.cpp_extension passes these to every nvcc call.
PYTORCH_DEFINES = (
    "-D__CUDA_NO_BFLOAT16_CONVERSIONS__",
    "-D__CUDA_NO_BFLOAT162_CONVERSIONS__",
    "-D__CUDA_NO_HALF_OPERATORS__",
    "-D__CUDA_NO_HALF_CONVERSIONS__",
)
EXPORTS = (
    "ixapta_pack", "ixapta_unshuffle2x2_pack", "ixapta_unshuffle2x2_bias_only", "fused_time_unshuffle_bias", "causal_pack_crop",
    "clamp_bias_crop_scatter", "groupnorm_pass1_stats", "groupnorm_pass2_apply_pack",
)  # fmt: skip
SCATTER_DEFAULTS = {"y0": 0, "x0": 0, "out_h": -1, "out_w": -1, "dst_t0": 0, "dst_y0": 0, "dst_x0": 0}
SCATTER_ARGS = "".join(f', py::arg("{name}")' for name in ("src", "bias", "out")) + "".join(
    f', py::arg("{name}") = {value}' for name, value in SCATTER_DEFAULTS.items()
)
CAST = r"__nv_bfloat16\s*[({]|\(\s*__nv_bfloat16\s*\)|static_cast<\s*__nv_bfloat16\s*>"

# (file, text that must occur once comments are gone and whitespace is collapsed, problem if it does not)
REQUIRED = (
    (KERNELS, "float rn_bf16(float v) { return __bfloat162float(__float2bfloat16_rn(v)); }",
     "rn_bf16 does not round with the explicit intrinsics"),
    (KERNELS, "template <> struct Elem<__nv_bfloat16> { static constexpr int N = 1; "
     "IXAPTA_DEV static void load(__nv_bfloat16 e, float* f) { *f = __bfloat162float(e); } "
     "IXAPTA_DEV static __nv_bfloat16 store(const float* f) { return __float2bfloat16_rn(*f); } };",
     "Elem<__nv_bfloat16> is not specialized with the explicit intrinsics"),
    (TORCH_EXT, "Ten out, " + ", ".join(f"int {name}" for name in SCATTER_DEFAULTS) + ") {",
     "clamp_bias_crop_scatter does not take the crop and the destination offsets"),
    (TORCH_EXT, SCATTER_ARGS + ");", "clamp_bias_crop_scatter lacks the py::arg defaults"),
    (TORCH_EXT, "out.dim() == 5 && out.size(0) == 1", "clamp_bias_crop_scatter does not check the batch size"),
    (TORCH_EXT, "out.dim() == 5 ? out.squeeze(0) : out;", "clamp_bias_crop_scatter does not take 5D and 4D output"),
    (TORCH_EXT, "sH, sW, y0, x0};", "clamp_bias_crop_scatter does not fill the whole Strip"),
    (TORCH_EXT, "IxiV3Target target{dT, dH, dW, dst_t0, dst_y0, dst_x0};",
     "clamp_bias_crop_scatter does not pass the offsets in IxiV3Target"),
    (CMAKE, 'if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES OR CMAKE_CUDA_ARCHITECTURES STREQUAL "") '
     "set(CMAKE_CUDA_ARCHITECTURES 86 89 90) set(_ixapta_default_arches TRUE) endif() project(",
     "the default architectures before project() are not 86 89 90"),
    (CMAKE, 'if(_ixapta_default_arches AND CMAKE_CUDA_COMPILER_VERSION VERSION_GREATER_EQUAL "12.8") '
     "list(APPEND CMAKE_CUDA_ARCHITECTURES 120) endif()",
     "sm_120 is not limited to the defaults from CUDA 12.8 on"),
)  # fmt: skip

WRAPPER = """#include "ixapta_vae3d_v3_kernels.cuh"

namespace ixapta_vae3d_v3 {
using Bf16 = __nv_bfloat16;

__global__ void probe_elem_kernel(const Bf16* a, const uint4* b, Bf16* x, uint4* y, float* z) {
	float one, eight[8];
	Elem<Bf16>::load(*a, &one);
	Elem<uint4>::load(*b, eight);
	*z = rn_bf16(one + eight[0]);
	*x = Elem<Bf16>::store(&one);
	*y = Elem<uint4>::store(eight);
}

template __global__ void clamp_bias_crop_scatter_kernel<Bf16>(In<Bf16>, In<float>, Out<Bf16>, Strip, IxiV3Target);
template __global__ void ixapta_groupnorm_pass1_stats_kernel<Bf16>(In<Bf16>, double*, Strip, int, int);
template __global__ void ixapta_pack_bf16_kernel<96, 4, kPackSteps[1]>(PackArgs<uint4>, Strip);
}
"""
WRAPPER_KERNELS = 4


def probe_cuda_v3_sources(repo_root: Path) -> dict[str, object]:
    """Report every constraint that the three sources break."""
    names = (KERNELS, TORCH_EXT, CMAKE)
    texts = {}
    for name, comment in zip(names, ("//", "//", "#")):
        raw = (Path(repo_root) / name).read_text("utf-8")
        texts[name] = " ".join(re.sub(rf"{comment}.*", "", raw).split())
    problems = [f"{name}: {problem}" for name, needed, problem in REQUIRED if needed not in texts[name]]
    if casts := re.findall(CAST, texts[KERNELS]):
        problems.append(f"{KERNELS}: {len(casts)} implicit __nv_bfloat16 conversions remain")
    exports = tuple(re.findall(r'm\.def\( ?"(\w+)"', texts[TORCH_EXT]))
    if exports != EXPORTS:
        problems.append(f"{TORCH_EXT}: exports are {exports}")
    if texts[CMAKE].count("120") != 1:
        problems.append(f"{CMAKE}: sm_120 must be named once, behind the version check")
    return {"ok": not problems, "problems": tuple(problems), "checked_files": names}


def audit_v3_bf16_compile(
    repo_root: Path, work_dir: Path, *, arch: str = "sm_89", opt_level: int = 3, toolchain: Path | None = None
) -> dict[str, object]:
    """Compile the BF16 kernels to PTX with the defines of PyTorch. toolchain is the directory of nvcc."""
    folder = v3_wavefront_bridge._TOOLCHAIN if toolchain is None else Path(toolchain)
    found = shutil.which("nvcc", path=str(folder))
    if found is None and toolchain is None:
        found = shutil.which("nvcc")
    if found is None:
        return {"status": "TOOLCHAIN_ABSENT", "returncode": None, "problems": ("nvcc not found",)}
    work = Path(work_dir).resolve()
    work.mkdir(parents=True, exist_ok=True)
    source, ptx = work / "probe_v3.cu", work / "probe_v3.ptx"
    source.write_text(WRAPPER, "utf-8")
    ptx.unlink(missing_ok=True)
    argv = (
        found, "--ptx", "--std=c++20", f"--gpu-architecture={arch}", f"--optimize={opt_level}", *PYTORCH_DEFINES,
        "-I", str(Path(repo_root).resolve() / "native/v3"), "-o", str(ptx), str(source),
    )  # fmt: skip
    # nvcc looks up the host compiler in PATH and puts intermediate files in TMPDIR.
    env = {k: v for k, v in os.environ.items() if k not in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")}
    env |= {"TMPDIR": str(work), "PATH": os.pathsep.join((*os.get_exec_path(), *os.defpath.split(os.pathsep)))}
    run = subprocess.run(argv, capture_output=True, text=True, env=env, cwd=work)
    log = run.stdout + run.stderr
    problems = [line.strip() for line in log.splitlines() if re.search(r"\b(error|warning)\b", line, re.IGNORECASE)]
    if run.returncode:
        problems.append(f"nvcc exited {run.returncode}")
    kernels = ptx.read_text("utf-8").count(".entry ") if ptx.is_file() else 0
    if kernels != WRAPPER_KERNELS:
        problems.append(f"found {kernels} of {WRAPPER_KERNELS} kernels in the PTX")
    return {
        "status": "FAILED" if problems else "PASSED",
        "returncode": run.returncode,
        "problems": tuple(problems),
        "stderr_tail": run.stderr[-2000:],
    }
