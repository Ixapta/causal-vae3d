import ast
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace as NS

import pytest

import setup

ROOT = Path(__file__).resolve().parents[1]
COMFY, NATIVE = f"{setup.PACKAGE}.comfyui_nodes", f"{setup.PACKAGE}.native"
SAFE, FULL = (86, 89, 90), (86, 89, 90, 120)
STUBS = {
    "setuptools/__init__.py": "def Extension(*a, **k): return a, k\nsetup = lambda **k: print(k)",
    "setuptools/command/build_ext.py": "build_ext = object",
    "setuptools/command/build_py.py": "build_py = object",
    "torch/utils/cpp_extension.py": "from setuptools import Extension as CUDAExtension\nBuildExtension = object",
}


class FakeBuildPy:
    """The parts of setuptools' build_py that BuildPyWithAssets extends."""

    def __init__(self, build_lib=None):
        self.build_lib, self.ran = build_lib and str(build_lib), False

    def run(self):
        self.ran = True

    def get_outputs(self, include_bytecode=1):
        # setuptools already lists the package data, so one asset is in both lists.
        lib = Path(self.build_lib or "lib", setup.PACKAGE)
        return [str(lib / name) for name in ("__init__.py", "native/exports.map")]


@pytest.mark.parametrize("raw, arches", [
    ("8.6;8.9+PTX", (86, 89)),
    ("8.6, 8.9 9.0;12.0", FULL),
    ("sm_90 compute_120", (90, 120)),
    (" 90\t89;9.0 ", (90, 89)),
])  # fmt: skip
def test_parse_arch_list(raw, arches):
    assert setup.parse_cuda_arch_list(raw) == arches


@pytest.mark.parametrize("raw", ["", " ", "8.6;;8.9", "8.9;", "Ada", "sm_", "8.", "8.66", "+PTX", "-89", "89+ptx90"])
def test_parse_arch_list_rejects(raw):
    with pytest.raises(ValueError, match="invalid CUDA architecture"):
        setup.parse_cuda_arch_list(raw)


def test_resolve_arches():
    versions = {(11, 8): SAFE, (12, 4): SAFE, (12, 6): SAFE, (12, 7): SAFE, (12, 8): FULL, (13, 0): FULL}
    for version, arches in versions.items():
        assert setup.resolve_cuda_arches(env={}, nvcc_version=version) == arches
    torch_list, own_list = {"TORCH_CUDA_ARCH_LIST": "8.6;8.9+PTX"}, {"IXAPTA_VAE3D_CUDA_ARCHES": "89,90"}
    for version in ((12, 4), (12, 8)):
        assert setup.resolve_cuda_arches(env=torch_list, nvcc_version=version) == (86, 89)
        assert setup.resolve_cuda_arches(env=own_list | torch_list, nvcc_version=version) == (89, 90)
    # An empty variable counts as unset.
    assert setup.resolve_cuda_arches(env=dict.fromkeys(own_list | torch_list, ""), nvcc_version=(12, 4)) == SAFE
    for name in setup.ARCH_VARIABLES:
        with pytest.raises(ValueError, match="fermi"):
            setup.resolve_cuda_arches(env={name: "8.9;fermi"}, nvcc_version=(12, 8))


def test_detect_nvcc_version(tmp_path, monkeypatch):
    nvcc, calls = tmp_path / "nvcc", []

    def reply(stdout="", stderr=""):
        def runner(argv, **options):
            calls.append(argv)
            return NS(stdout=stdout, stderr=stderr)

        return runner

    banner = "Cuda compilation tools, release 12.6, V12.6.85"
    nvcc.touch()
    assert setup.detect_nvcc_version(str(nvcc), runner=reply(banner)) is None and not calls
    assert setup.resolve_cuda_arches(env={}, nvcc_path=str(nvcc)) == FULL
    nvcc.write_text("not executable")
    assert setup.detect_nvcc_version(str(nvcc)) is None  # a real OSError
    assert setup.detect_nvcc_version(str(nvcc), runner=reply(banner)) == (12, 6)
    assert setup.detect_nvcc_version(str(nvcc), runner=reply(stderr="release 13.0")) == (13, 0)
    assert setup.detect_nvcc_version(str(nvcc), runner=reply("no version")) is None
    assert calls == [[str(nvcc), "--version"]] * 3
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    assert setup.detect_nvcc_version(runner=reply(banner)) is None and len(calls) == 3


@pytest.mark.parametrize("release, arches", [("12.4", SAFE), ("12.8", FULL)])
def test_cuda_modes_follow_nvcc(tmp_path, release, arches):
    """Run setup.py with stub build tools and an nvcc that reports a version."""
    for name, text in STUBS.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    for tool in ("nvcc", "cmake"):
        (tmp_path / tool).write_text(f"#!{sys.executable}\nprint('Cuda compilation tools, release {release}, V1')\n")
        (tmp_path / tool).chmod(0o755)
    targets = {
        "CUDA_V3_CMAKE": f"'-DCMAKE_CUDA_ARCHITECTURES={';'.join(map(str, arches))}'",
        "CUDA_V3_TORCH_EXT": ", ".join(f"'--generate-code=arch=compute_{a},code=sm_{a}'" for a in arches) + "]",
    }
    for mode, flags in targets.items():
        env = {"PYTHONPATH": str(tmp_path), "PATH": str(tmp_path), "IXAPTA_VAE3D_BUILD_MODE": mode}
        argv = [sys.executable, "-B", "setup.py"]
        done = subprocess.run(argv, cwd=ROOT, env=env, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert flags in done.stdout and "'build_py': " in done.stdout and "'build_ext': " in done.stdout


def test_setup_kwargs_nest_comfyui_nodes():
    kwargs = setup.build_setup_kwargs("PYTHON_ONLY", base_build_py=FakeBuildPy)
    assert kwargs["packages"] == [setup.PACKAGE, NATIVE, COMFY] and "comfyui_nodes" not in kwargs["packages"]
    assert kwargs["package_dir"][COMFY] == "comfyui_nodes" and kwargs["package_data"][COMFY] == ["*.py"]
    assert "tests/*" in kwargs["package_data"][NATIVE] and kwargs["license_files"] == ["LICENSE"]
    assert issubclass(kwargs["cmdclass"]["build_py"], FakeBuildPy) and "ext_modules" not in kwargs


def test_build_py_bundles_assets(tmp_path):
    build_lib, package = tmp_path / "build_lib", tmp_path / "build_lib" / setup.PACKAGE
    command = setup.make_build_py_with_assets(FakeBuildPy)(build_lib)
    assert len(command.get_outputs()) == 2  # nothing is copied yet
    command.run()
    outputs, assets = command.get_outputs(), setup.collect_bundle_assets()
    names = [relative.as_posix() for _, relative in assets]
    required = {"native/v3/ixapta_vae3d_v3_ops.cu", "native/tests/test_vae3d_abi.cpp", "native/exports.map"}
    required |= {"native/build_kernels.sh", "comfyui_nodes/__init__.py", "comfyui_nodes/causal_vae3d_nodes.py"}
    assert command.ran and required <= {*names}
    for source, relative in assets:
        assert (package / relative).read_bytes() == source.read_bytes()
    assert [path.name for path in build_lib.iterdir()] == [setup.PACKAGE]
    assert len(outputs) == len({*outputs}) and {str(package / name) for name in names} < {*outputs}

    text = json.dumps({"arches": {"12.4": SAFE, "12.8": FULL}, "assets": names}, sort_keys=True)
    (tmp_path / "witness.json").write_text(text)


def test_bundle_skips_caches_and_unset_build_lib(tmp_path):
    for name in ("native/v3/a.cu", "native/v3/__pycache__/a.pyc", "native/tests/t.cpp", "comfyui_nodes/n.pyc"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).touch()
    found = [relative.as_posix() for _, relative in setup.collect_bundle_assets(tmp_path)]
    assert found == ["native/tests/t.cpp", "native/v3/a.cu"]
    command = setup.make_build_py_with_assets(FakeBuildPy, repo_root=tmp_path)()
    command.run()
    assert command.ran and len(command.get_outputs()) == 2


def test_no_top_level_setuptools_import():
    *body, guard = ast.parse((ROOT / "setup.py").read_text("utf-8")).body
    assert isinstance(guard, ast.If) and ast.unparse(guard.test) == "__name__ == '__main__'"
    # Everything that runs on import: all statements but function bodies and the __main__ guard.
    modules = set()
    while body:
        node = body.pop()
        if isinstance(node, ast.Import):
            modules |= {alias.name.split(".")[0] for alias in node.names}
        elif isinstance(node, ast.ImportFrom):
            modules.add(node.module.split(".")[0])
        elif not isinstance(node, ast.FunctionDef):
            body += ast.iter_child_nodes(node)
    assert "shutil" in modules and modules <= sys.stdlib_module_names


def test_manifest_in():
    lines = (ROOT / "MANIFEST.in").read_text("utf-8").splitlines()
    trees = ("native *", "comfyui_nodes *.py", "benchmarks *.py", "tests *.py")
    assert {"include LICENSE", "include README.md", *(f"recursive-include {tree}" for tree in trees)} <= {*lines}
