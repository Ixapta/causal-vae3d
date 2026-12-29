"""IXAPTA_VAE3D_BUILD_MODE selects a BuildMode. Importing this file needs no setuptools."""

import os
import re
import shutil
import subprocess
import sysconfig
from enum import StrEnum
from importlib.util import find_spec
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PACKAGE = "causal_vae3d"
SAFE_ARCHES = (86, 89, 90)
ARCHES = (86, 89, 90, 120)
SM_120_CUDA = (12, 8)  # the first CUDA toolkit whose nvcc knows sm_120
ARCH_VARIABLES = ("IXAPTA_VAE3D_CUDA_ARCHES", "TORCH_CUDA_ARCH_LIST")  # the first one set wins
BUNDLE = {
    "native": ("*.sh", "exports.map", "v3/*", "cuda/*", "include/*", "src/*", "tests/*"),
    "comfyui_nodes": ("*.py",),
}


class BuildMode(StrEnum):
    PYTHON_ONLY = "PYTHON_ONLY"
    CUDA_V3_CMAKE = "CUDA_V3_CMAKE"
    CUDA_V3_TORCH_EXT = "CUDA_V3_TORCH_EXT"
    CUDA_V3_C_ABI = "CUDA_V3_C_ABI"


def parse_cuda_arch_list(raw: str) -> tuple[int, ...]:
    """Read a list such as "8.6;8.9+PTX", "89,90" or "sm_90 sm_120"."""
    arches = []
    for entry in re.split(r"\s*[,;]\s*|\s+", raw.strip()):
        match = re.fullmatch(r"(?:sm_|compute_)?(?:([0-9]{1,2})\.([0-9])|([0-9]{2,3}))(?:\+PTX)?", entry)
        if match is None:
            raise ValueError(f"invalid CUDA architecture {entry!r} in {raw!r}")
        arches.append(int("".join(filter(None, match.groups()))))
    return tuple(dict.fromkeys(arches))


def find_nvcc() -> str | None:
    home = os.environ.get("CUDA_HOME", "/usr/local/cuda")
    return shutil.which("nvcc", path=str(Path(home, "bin"))) or shutil.which("nvcc")


def detect_nvcc_version(nvcc_path: str | None = None, *, runner=subprocess.run) -> tuple[int, int] | None:
    """The CUDA release of nvcc, or None if there is no nvcc or it does not say."""
    exe = nvcc_path or shutil.which("nvcc")
    if not exe or (Path(exe).is_file() and Path(exe).stat().st_size == 0):
        return None
    try:
        done = runner([exe, "--version"], capture_output=True, text=True, check=False)
    except OSError:
        return None
    match = re.search(r"release\s+(\d+)\.(\d+)", f"{done.stdout}\n{done.stderr}")
    return (int(match[1]), int(match[2])) if match else None


def resolve_cuda_arches(*, env=None, nvcc_version=None, nvcc_path=None) -> tuple[int, ...]:
    """The architectures to compile for: those the environment lists, else ARCHES as far as nvcc supports them."""
    env = os.environ if env is None else env
    for name in ARCH_VARIABLES:
        if env.get(name):
            return parse_cuda_arch_list(env[name])
    version = nvcc_version if nvcc_version is not None else detect_nvcc_version(nvcc_path)
    return SAFE_ARCHES if version is not None and version < SM_120_CUDA else ARCHES


def collect_bundle_assets(repo_root: Path = ROOT) -> tuple[tuple[Path, Path], ...]:
    """Sorted pairs of a source file and its place inside the installed package."""
    root = Path(repo_root)
    found = {path for top, globs in BUNDLE.items() for pattern in globs for path in (root / top).glob(pattern)}
    return tuple((path, path.relative_to(root)) for path in sorted(found) if path.is_file())


def copy_bundle_assets(repo_root: Path, build_lib: Path) -> list[str]:
    """Copy the assets into the package under build_lib and return the sorted copies."""
    copied = []
    for source, relative in collect_bundle_assets(repo_root):
        target = Path(build_lib) / PACKAGE / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
        copied.append(str(target))
    return sorted(copied)


def make_build_py_with_assets(base_cmd: type, *, repo_root: Path = ROOT) -> type:
    """A build_py command that also copies the native sources and the ComfyUI nodes into the package."""

    class BuildPyWithAssets(base_cmd):
        _copied_assets = ()

        def run(self):
            super().run()
            if getattr(self, "build_lib", None):
                self._copied_assets = copy_bundle_assets(repo_root, Path(self.build_lib))

        def get_outputs(self, include_bytecode: int = 1):
            return list(dict.fromkeys([*super().get_outputs(include_bytecode), *self._copied_assets]))

    return BuildPyWithAssets


def c_abi_nvcc_argv(output_path, arches, opt_level=3, *, nvcc_path, repo_root=ROOT) -> tuple[str, ...]:
    """Build the C ABI directly with nvcc, using the source's full production tier."""
    arches = tuple(arches)
    if not arches or any(type(arch) is not int or arch not in ARCHES for arch in arches):
        raise ValueError(f"unsupported CUDA architectures {arches!r}")
    if type(opt_level) is not int or opt_level not in range(4):
        raise ValueError(f"opt_level {opt_level!r} is not an integer from 0 to 3")
    return (
        str(nvcc_path), "--shared", "-Xcompiler", "-fPIC", "--std=c++20",
        f"--optimize={opt_level}", f"--ptxas-options=--opt-level={opt_level}",
        *(f"--generate-code=arch=compute_{arch},code=sm_{arch}" for arch in arches),
        "-o", str(output_path), str(Path(repo_root) / "native/v3/ixapta_vae3d_v3_ops.cu"),
    )


def make_build_py_with_c_abi(base_cmd, *, arches, opt_level=3, nvcc_path, repo_root=ROOT):
    class BuildPyWithCAbi(make_build_py_with_assets(base_cmd, repo_root=repo_root)):
        def run(self):
            super().run()
            output = Path(self.build_lib) / PACKAGE / "_native" / "libixapta_vae3d_v3.so"
            argv = c_abi_nvcc_argv(output, arches, opt_level, nvcc_path=nvcc_path, repo_root=repo_root)
            output.parent.mkdir(parents=True, exist_ok=True)
            env = {k: v for k, v in os.environ.items() if k not in ("NVCC_PREPEND_FLAGS", "NVCC_APPEND_FLAGS")}
            subprocess.run(argv, check=True, env=env)
            self._copied_assets.append(str(output))

    return BuildPyWithCAbi


def make_cmake_build(base_cmd: type) -> type:
    """A build_ext command that builds native/v3 with CMake."""

    class CMakeBuild(base_cmd):
        def build_extension(self, ext):
            out = Path(self.build_lib, PACKAGE, "native/v3").resolve()
            flags = [*ext.extra_compile_args, f"-DCMAKE_LIBRARY_OUTPUT_DIRECTORY={out}"]
            self.spawn(["cmake", "-S", "native/v3", "-B", self.build_temp, *flags])
            self.spawn(["cmake", "--build", self.build_temp])

    return CMakeBuild


def build_setup_kwargs(build_mode, *, opt_level=3, env=None, nvcc_version=None, base_build_py=None):
    mode, native, comfy = BuildMode(build_mode), f"{PACKAGE}.native", f"{PACKAGE}.comfyui_nodes"
    kwargs = {
        "packages": [PACKAGE, native, comfy],
        "package_dir": {PACKAGE: f"src/{PACKAGE}", native: "native", comfy: "comfyui_nodes"},
        "package_data": {native: ["*", "v3/*", "cuda/*", "include/*", "src/*", "tests/*"], comfy: ["*.py"]},
        "license_files": ["LICENSE"],
        "cmdclass": {},
    }
    # Looking for a submodule raises if setuptools itself is missing.
    if base_build_py is None and find_spec("setuptools") and find_spec("setuptools.command.build_py"):
        from setuptools.command.build_py import build_py as base_build_py
    if mode is BuildMode.CUDA_V3_C_ABI:
        nvcc = find_nvcc()
        if not nvcc:
            raise RuntimeError(f"{mode} needs nvcc")
        arches = resolve_cuda_arches(env=env, nvcc_version=nvcc_version, nvcc_path=nvcc)
        if base_build_py is not None:
            kwargs["cmdclass"]["build_py"] = make_build_py_with_c_abi(
                base_build_py, arches=arches, opt_level=opt_level, nvcc_path=nvcc
            )
        kwargs["options"] = {"bdist_wheel": {"plat_name": sysconfig.get_platform()}}
        return kwargs
    if base_build_py is not None:
        kwargs["cmdclass"]["build_py"] = make_build_py_with_assets(base_build_py)
    if mode is BuildMode.PYTHON_ONLY:
        return kwargs
    torch = mode is BuildMode.CUDA_V3_TORCH_EXT
    if not (shutil.which("nvcc") and (find_spec("torch") if torch else shutil.which("cmake"))):
        raise RuntimeError(f"{mode} needs nvcc and {'torch' if torch else 'cmake'}")
    arches = resolve_cuda_arches(env=env, nvcc_version=nvcc_version)
    if torch:
        from torch.utils.cpp_extension import BuildExtension, CUDAExtension

        common = ["-std=c++20", f"-O{opt_level}", "-DIXAPTA_VAE3D_V3_TORCH_EXT"]
        targets = [f"--generate-code=arch=compute_{arch},code=sm_{arch}" for arch in arches]
        flags = {"cxx": common, "nvcc": [*common, f"--ptxas-options=--opt-level={opt_level}", *targets]}
        extension = CUDAExtension("ixapta_vae3d_v3", ["native/v3/ixapta_vae3d_v3_ops.cu"], extra_compile_args=flags)
    else:
        from setuptools import Extension
        from setuptools.command.build_ext import build_ext

        BuildExtension, targets = make_cmake_build(build_ext), ";".join(map(str, arches))
        flags = ["-DCMAKE_BUILD_TYPE=Release", f"-DIXAPTA_VAE3D_OPT_LEVEL={opt_level}"]
        flags.append(f"-DCMAKE_CUDA_ARCHITECTURES={targets}")
        extension = Extension("ixapta_vae3d_v3", [], extra_compile_args=flags)
    kwargs["cmdclass"]["build_ext"] = BuildExtension
    return kwargs | {"ext_modules": [extension]}


if __name__ == "__main__":
    from setuptools import setup

    setup(**build_setup_kwargs(os.environ.get("IXAPTA_VAE3D_BUILD_MODE", BuildMode.PYTHON_ONLY)))
