"""Offline launch checks across the host ABI, wheel, causal oracle and ComfyUI."""

import csv
import json
import os
import random
import runpy
import shutil
import subprocess
import sys
from base64 import urlsafe_b64encode
from dataclasses import replace
from email import message_from_bytes
from hashlib import sha256
from itertools import accumulate, pairwise
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pytest

from causal_vae3d import causal_decode_oracle as oracle
from causal_vae3d import diffusers_dropin as dd
from causal_vae3d.decoder_profiles import PROFILES, TemporalPadding, conv, wan_upsample
from causal_vae3d.seam_parity_oracle import rings_equal
from causal_vae3d.v3_wavefront_bridge import compute_strip_plan_v3
from causal_vae3d.wavefront_abi_bridge import halo_rows

_ROOT = Path(__file__).resolve().parents[1]
_PACKAGE = "causal_vae3d"


def _run(tmp_path, *argv, timeout=15):
    env = dict(
        PATH=os.environ["PATH"], HOME=str(tmp_path), TMPDIR=str(tmp_path),
        XDG_CACHE_HOME=str(tmp_path / "cache"), CUDA_VISIBLE_DEVICES="",
        ASAN_OPTIONS="detect_leaks=0:halt_on_error=1", UBSAN_OPTIONS="print_stacktrace=1:halt_on_error=1",
        IXAPTA_VAE3D_BUILD_MODE="PYTHON_ONLY", PIP_NO_INDEX="1", PIP_CONFIG_FILE=os.devnull,
        PYTHONDONTWRITEBYTECODE="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1",
    )
    return subprocess.run(list(argv), cwd=tmp_path, env=env, capture_output=True, text=True,
                          check=True, timeout=timeout)


def _sanitize(tmp_path):
    compiler = shutil.which("g++")
    assert compiler
    exe = tmp_path / "vae3d_abi_san"
    native = _ROOT / "native"
    build = _run(
        tmp_path, compiler, "-std=c++20", "-O2", "-ffp-contract=off", "-pthread",
        "-fsanitize=address,undefined", "-fno-omit-frame-pointer", "-fno-sanitize-recover=all",
        "-fno-pie", "-no-pie", native / "src/vae3d_c_abi.cpp", native / "src/vae3d_host_ref.cpp",
        native / "tests/test_vae3d_abi.cpp", "-o", exe, timeout=30,
    )
    assert build.stdout == build.stderr == ""
    binary = exe.read_bytes()
    assert b"__asan_init" in binary and b"__ubsan_handle_" in binary
    result = _run(tmp_path, exe, timeout=5)
    assert result.stdout == result.stderr == ""
    return result.returncode


_BUILD = r"""
import runpy, shutil, sys, tomllib
from pathlib import Path
from pip._vendor.distlib.wheel import Wheel

root, purelib = Path(sys.argv[1]), Path.cwd() / "stage"
project = tomllib.loads((root / "pyproject.toml").read_text("utf-8"))["project"]
name = project["name"].replace("-", "_")
setup = runpy.run_path(str(root / "setup.py"))
kwargs = setup["build_setup_kwargs"]("PYTHON_ONLY")
assert sorted(kwargs["packages"]) == [name, name + ".comfyui_nodes", name + ".native"]
assert kwargs["package_dir"] == {
    name: "src/" + name, name + ".native": "native", name + ".comfyui_nodes": "comfyui_nodes",
}
for package in kwargs["packages"]:
    target = purelib.joinpath(*package.split("."))
    target.mkdir(parents=True, exist_ok=True)
    for src in (root / kwargs["package_dir"][package]).glob("*.py"):
        shutil.copyfile(src, target / src.name)
setup["copy_bundle_assets"](root, purelib)

stem = f"{name}-{project['version']}"
info = purelib / (stem + ".dist-info")
info.mkdir()
shutil.copyfile(root / "LICENSE", info / "LICENSE")
headers = [
    "Metadata-Version: 2.1", f"Name: {project['name']}", f"Version: {project['version']}",
    f"Requires-Python: {project['requires-python']}", f"License: {project['license']}",
    *(f"Requires-Dist: {dep}" for dep in project["dependencies"]),
]
(info / "METADATA").write_text("\n".join(headers) + "\n\n", encoding="utf-8")
Wheel(stem).build({"purelib": str(purelib)}, tags={"pyver": ["py3"], "abi": ["none"], "arch": ["any"]})
"""


def _verify_wheel(wheel):
    info = f"{_PACKAGE}-0.1.0.dist-info/"
    assets = runpy.run_path(str(_ROOT / "setup.py"))["collect_bundle_assets"](_ROOT)
    assert len({dst for _, dst in assets}) == len(assets)
    expected = {f"{_PACKAGE}/{p.name}": p for p in (_ROOT / "src" / _PACKAGE).glob("*.py")}
    expected.update({f"{_PACKAGE}/{dst}": src for src, dst in assets})
    expected[info + "LICENSE"] = _ROOT / "LICENSE"
    required = {"comfyui_nodes/__init__.py", "comfyui_nodes/causal_vae3d_nodes.py",
                "native/v3/ixapta_vae3d_v3_ops.cu", "native/v3/ixapta_vae3d_v3_abi.h",
                "native/include/ixapta_vae3d.h"}
    assert required <= {dst.as_posix() for _, dst in assets}
    with ZipFile(wheel) as archive:
        names = archive.namelist()
        record = info + "RECORD"
        rows = list(csv.reader(archive.read(record).decode().splitlines()))
        assert len(rows) == len(names) == len(set(names))
        files = expected.keys() | {record, info + "WHEEL", info + "METADATA"}
        assert {row[0] for row in rows} == set(names) == files
        for path, digest, size in rows:
            assert not set(Path(path).suffixes) & {".so", ".dll", ".dylib", ".pyd", ".pyc", ".pyo"}
            data = archive.read(path)
            if path == record:
                assert digest == size == ""
            else:
                assert size == str(len(data))
                assert digest == "sha256=" + urlsafe_b64encode(sha256(data).digest()).decode().rstrip("=")
            if path in expected:
                assert data == expected[path].read_bytes(), path
        pkg_info = message_from_bytes(archive.read(info + "METADATA"))
        assert pkg_info["Name"] == _PACKAGE.replace("_", "-") and pkg_info["Version"] == "0.1.0"
        assert pkg_info["License"] == "MIT" and pkg_info["Requires-Python"] == ">=3.12"
        assert pkg_info.get_all("Requires-Dist") == ["numpy>=2.0"]
        tags = message_from_bytes(archive.read(info + "WHEEL"))
        assert tags["Root-Is-Purelib"] == "true" and tags["Tag"] == "py3-none-any"
    return dict(filename=wheel.name, sha256=sha256(wheel.read_bytes()).hexdigest(), verified_assets=len(assets))


def _install(tmp_path):
    builder, runtime = tmp_path / "builder", tmp_path / "runtime"
    venv = [sys.executable, "-I", "-B", "-m", "venv"]
    _run(tmp_path, *venv, builder)
    _run(tmp_path, *venv, "--without-pip", runtime)
    build = [builder / "bin/python", "-I", "-B"]
    child = [runtime / "bin/python", "-I", "-B", "-c"]
    _run(tmp_path, *build, "-c", _BUILD, _ROOT)
    wheel, = tmp_path.rglob("*.whl")
    assert wheel.name == "causal_vae3d-0.1.0-py3-none-any.whl"
    verified = _verify_wheel(wheel)

    query = "import sysconfig; print(sysconfig.get_path('purelib'))"
    purelib = Path(_run(tmp_path, *child, query).stdout.strip()).resolve()
    assert purelib.is_relative_to(runtime)
    deps = Path(np.__file__).resolve().parents[1]
    for folder in ("numpy", "numpy.libs", f"numpy-{np.__version__}.dist-info"):
        assert (deps / folder).is_dir()
        for source in (deps / folder).rglob("*"):
            if source.is_file() and "__pycache__" not in source.parts:
                target = purelib / source.relative_to(deps)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source, target)
    with pytest.raises(subprocess.CalledProcessError) as missing:
        _run(tmp_path, *child, f"import {_PACKAGE}")
    assert missing.value.returncode == 1
    assert missing.value.stderr.splitlines()[-1] == f"ModuleNotFoundError: No module named '{_PACKAGE}'"
    _run(tmp_path, *build, "-m", "pip", "--isolated", "--disable-pip-version-check", "install",
         "--no-index", "--no-deps", "--no-build-isolation", "--no-cache-dir", "--no-compile",
         "--target", purelib, wheel)
    with ZipFile(wheel) as archive:
        for name in archive.namelist():
            if name.startswith(_PACKAGE + "/"):
                assert (purelib / name).read_bytes() == archive.read(name), name
    return verified, child, purelib


# Shared by two fresh interpreters. Keep project imports out of the worker prelude.
_MODEL = """
import json, sys
from pathlib import Path
from types import SimpleNamespace as NS
import numpy as np

def _vae(seed):
    rng = np.random.default_rng(seed)

    def conv(c, out, *kernel):
        weight = rng.normal(size=(out, c, *kernel)) / (c * np.prod(kernel)) ** 0.5
        return NS(weight=weight, bias=rng.normal(size=out) / 9)

    def norm():
        return NS(gamma=rng.normal(size=(8, 1, 1, 1)))

    blocks = []
    for stage in range(3):
        up = NS(resample=[conv(8, 8, 3, 3)], time_conv=conv(8, 16, 3, 1, 1) if stage else None)
        res = NS(norm1=norm(), conv1=conv(8, 8, 3, 3, 3), norm2=norm(), conv2=conv(8, 8, 3, 3, 3))
        blocks.append(NS(resnets=[res], upsamplers=[up]))
    decoder = NS(up_blocks=blocks, conv_in=conv(4, 8, 3, 3, 3), norm_out=norm(), conv_out=conv(8, 3, 3, 3, 3))
    return NS(decoder=decoder, decode=lambda z: z)

decode_name = "IxiVAEDecodeWavefront"
config_name = "IxiVAEDecodeWavefrontConfig"
"""

_INSTALLED = _MODEL + """
import causal_vae3d as pkg
from causal_vae3d import comfyui_nodes as ui, diffusers_dropin as dd, v3_wavefront_bridge as v3
from causal_vae3d.comfyui_nodes import causal_vae3d_nodes as nodes

purelib = Path(sys.argv[1])
modules = [pkg, ui, nodes, dd, v3, pkg.wavefront_abi_bridge, *(getattr(pkg, name) for name in pkg.__all__)]
origins = {m.__name__: str(Path(m.__file__).resolve(strict=True)) for m in modules}
assert all(Path(path).is_relative_to(purelib / pkg.__name__) for path in origins.values())
assert Path(np.__file__).resolve().is_relative_to(purelib)
assert pkg.__version__ == "0.1.0"
classes, displays = ui.NODE_CLASS_MAPPINGS, ui.NODE_DISPLAY_NAME_MAPPINGS
assert classes == nodes.NODE_CLASS_MAPPINGS == {
    decode_name: nodes.IxiVAEDecodeWavefront, config_name: nodes.IxiVAEDecodeWavefrontConfig,
}
assert displays == nodes.NODE_DISPLAY_NAME_MAPPINGS == {
    decode_name: "Wavefront VAE Decode", config_name: "Wavefront Decode Config",
}
assert v3.channel_lane_plan(192) == (192, 8, 24, 3)
strips = v3.compute_strip_plan_v3(7, 3)
assert [(s.final_dst_y0, s.final_out_h) for s in strips] == [(0, 16), (16, 16), (32, 24)]
assert v3.load_v3_c_abi_library() is None
vae = _vae(7)
z = np.random.default_rng(3).standard_normal((1, 4, 2, 3, 2), dtype=np.float64)
video = dd.IxiCausalVAE3DDecoder(vae, backend="NUMPY_REFERENCE").decode(z)
config, = classes[config_name]().build_config("BALANCED", 2, 1, "FROM_PRESET", "FROM_PRESET", "AUTO_DETECT")
images, = classes[decode_name]().decode({"samples": z}, NS(first_stage_model=vae), wavefront_config=config)
assert video.shape == (1, 3, 5, 24, 16) and np.isfinite(video).all()
assert images.shape == (5, 24, 16, 3) and np.isfinite(images).all()
assert 0 <= images.min() < images.max() <= 1
expected = (video.transpose(0, 2, 3, 4, 1).reshape(5, 24, 16, 3) + 1) / 2
np.testing.assert_allclose(images, expected, rtol=0, atol=1e-12)
print(json.dumps(dict(origins=origins, version=pkg.__version__, displays=displays,
                      classes={k: v.__name__ for k, v in classes.items()},
                      video=video.shape, images=images.shape, max_error=float(abs(images - expected).max()))))
"""

_WORKERS = _MODEL + """
import threading
from concurrent.futures import ThreadPoolExecutor

barrier = threading.Barrier(4, timeout=5)
vaes = [_vae(7), _vae(8)]
keys = [(v, preset) for v in range(2) for preset in ("SPEED", "BALANCED")]

def _plans(pkg, decoder, h):
    plan = decoder.plan((1, 4, 2, h, 2))
    strips = pkg.v3_wavefront_bridge.compute_strip_plan_v3(h, plan.num_strips, spatial_scale=plan.spatial_scale)
    halo = pkg.wavefront_abi_bridge.halo_rows(pkg.decoder_profiles.PROFILES["wan2.1"].reduced)
    return plan, strips, halo

def _worker():
    barrier.wait()
    import causal_vae3d as pkg
    from causal_vae3d import comfyui_nodes as ui
    from causal_vae3d.comfyui_nodes import causal_vae3d_nodes as nodes

    before = pkg.wavefront_abi_bridge.halo_rows.cache_info().hits
    results = []
    for i in range(32):
        v, preset = keys[i % 4]
        decode, config = ui.NODE_CLASS_MAPPINGS[decode_name](), ui.NODE_CLASS_MAPPINGS[config_name]()
        assert preset in decode.INPUT_TYPES()["optional"]["preset"][0]
        assert preset in config.INPUT_TYPES()["required"]["preset"][0]
        (selected, changes), = config.build_config(preset, 0, 0, "FROM_PRESET", "FROM_PRESET", "AUTO_DETECT")
        assert selected == preset and changes == {"norm_strategy": "AUTO_DETECT"}
        barrier.wait()
        decoder = nodes.get_cached_decoder(vaes[v], selected)
        assert decoder.vae is vaes[v] and decoder.preset == preset
        results.append((decoder, _plans(pkg, decoder, 57 + i // 4)))
    return before, results

with ThreadPoolExecutor(max_workers=4) as pool:
    futures = [pool.submit(_worker) for _ in range(4)]
    failures = [e for f in futures if (e := f.exception(timeout=10)) is not None]
    if failures:
        raise ExceptionGroup("concurrent decoder checks", failures)
    runs = [future.result(timeout=1) for future in futures]

import causal_vae3d as pkg
from causal_vae3d.comfyui_nodes import causal_vae3d_nodes as nodes

hits = pkg.wavefront_abi_bridge.halo_rows.cache_info().hits - max(start for start, _ in runs)
counts = [len(results) for _, results in runs]
assert hits > 0 and counts == [32] * 4
retained = [d for d, _ in runs[0][1][:4]]
distinct = len({id(d) for d in retained})
assert distinct == 4
pkg.wavefront_abi_bridge.halo_rows.cache_clear()
serial = [pkg.diffusers_dropin.IxiCausalVAE3DDecoder(vaes[v], preset=p) for v, p in keys]
for i in range(32):
    expected = _plans(pkg, serial[i % 4], 57 + i // 4)
    for _, results in runs:
        decoder, plans = results[i]
        assert decoder is retained[i % 4] and plans == expected
nodes.clear_decoder_cache()
fresh = [nodes.get_cached_decoder(vaes[v], p) for v, p in keys]
assert all(d.vae is vaes[v] and d.preset == p for d, (v, p) in zip(fresh, keys, strict=True))
renewed = len({id(d) for d in fresh} - {id(d) for d in retained})
assert renewed == 4
print(json.dumps(dict(iterations=counts, distinct=distinct, renewed=renewed, halo_hits=hits,
                      identities_per_key=[len({id(d) for _, run in runs for d, _ in run[k::4]}) for k in range(4)])))
"""


def _check_geometry():
    plans = 0
    for h in range(1, 8):
        for n in range(1, h + 1):
            for scale in (8, 16):
                strips = compute_strip_plan_v3(h, n, spatial_scale=scale)
                edges = [s * h // n * scale for s in range(n + 1)]
                assert [(s.final_dst_y0, s.final_out_h) for s in strips] == [
                    (a, b - a) for a, b in pairwise(edges)
                ]
                plans += 1

    # Strip counts around the 480 and 720 output-row boundaries at scale 8.
    counts = {
        "SPEED": (1, 1, 1, 1, 1, 6),
        "BALANCED": (2, 2, 3, 3, 3, 6),
        "ULTRA_LOW_VRAM_8GB": (3, 3, 6, 6, 6, 9),
    }
    gpu, host = dd.TensorResidency
    for preset, sizes in counts.items():
        for h, strips in zip((1, 2, 59, 60, 61, 89, 90, 91), (sizes[0], sizes[0], *sizes), strict=True):
            schedule = dd.resolve_preset_schedule(preset, h_lat=h, w_lat=7, t_lat=9, spatial_scale=8)
            sub_t = 2 if preset == "ULTRA_LOW_VRAM_8GB" and h > 60 else 4
            assert schedule == dd.WavefrontDecodeConfig(
                dd.WavefrontPreset(preset), min(h, strips), sub_t, gpu if preset == "SPEED" else host,
                host if strips == 9 else gpu, dd.NormStrategy.AUTO_DETECT, 8, 4,
            )
    return plans


def _rejections(program):
    count = 0

    def reject(fn, *args, error=ValueError, match=None, **kwargs):
        nonlocal count
        with pytest.raises(error, match=match):
            fn(*args, **kwargs)
        count += 1

    z = oracle.build_latent(program, (2, 3, 2), seed=17)
    weights = oracle.build_weights(program, seed=19)
    for bad in (z[..., 0], z[:3], z[:0], z[:, :, :0], z[..., :0]):
        reject(oracle.decode_untiled, program, bad, weights, match="latent must")
        reject(oracle.decode_chunked, program, bad, weights, [2], match="latent must")
    # The streaming API validates empty time before checking the partition.
    reject(oracle.decode_chunked, program, z[:, :0], weights, [], match="latent must")
    for chunks in ([0, 2], [3, -1], [], [1], [1, 2]):
        reject(oracle.decode_chunked, program, z, weights, chunks, match="partition")
    symmetric = replace(program, temporal_padding=TemporalPadding.SYMMETRIC_REPLICATE)
    reject(oracle.decode_chunked, symmetric, z, weights, [1, 1], match="non-causal")
    for strips in (-1, 0, 4):
        reject(compute_strip_plan_v3, 3, strips)
    for scale in (-8, 0, 4, 7, 9, 12):
        reject(compute_strip_plan_v3, 3, 2, spatial_scale=scale)
    dimensions = dict(h_lat=3, w_lat=2, t_lat=2)
    for name in dimensions:
        for invalid in (-1, 0):
            reject(dd.resolve_preset_schedule, "BALANCED", **(dimensions | {name: invalid}))
    config = dd.resolve_preset_schedule("BALANCED", **dimensions)
    reject(dd.validate_decode_config, replace(config, sub_t=0), match="sub_t")
    reject(dd.validate_decode_config, replace(config, sub_t=True), error=TypeError, match="sub_t")
    return count


def _boundaries():
    seed = 80803
    rng = random.Random(seed)
    program = replace(PROFILES["wan2.1"].reduced, ops=(conv(4, 4), *wan_upsample(4, 3, 2)))
    assert halo_rows(program) == (1, 0, 0, 1)
    cases = [
        (1, 1, 1, [1]), (9, 7, 7, [9]), (8, 1, 7, [1] * 8),
        (7, 7, 1, [3, 3, 1]), (9, 5, 3, [1, 2, 4, 2]),
    ]
    sides = (1, 2, 3, 4, 5, 7)
    for _ in range(32):
        t = rng.choice((1, 2, 3, 4, 5, 7, 8, 9))
        cuts = [0, *(i for i in range(1, t) if rng.randrange(2)), t]
        cases.append((t, rng.choice(sides), rng.choice(sides), [b - a for a, b in pairwise(cuts)]))

    inputs = []
    parity = {"FP32": 0, "BF16": 0}
    for t, h, w, chunks in cases:
        assert min(chunks) > 0 and sum(chunks) == t
        latent_seed, weight_seed = rng.randrange(2**32), rng.randrange(2**32)
        inputs.append(dict(shape=[t, h, w], chunks=chunks, latent_seed=latent_seed, weight_seed=weight_seed))
        z = oracle.build_latent(program, (t, h, w), seed=latent_seed)
        weights = oracle.build_weights(program, seed=weight_seed)
        for dtype in (oracle.DecodeDType.FP32, oracle.DecodeDType.BF16):
            whole = oracle.decode_untiled(program, z, weights, dtype)
            chunked = oracle.decode_chunked(program, z, weights, chunks, dtype)
            result, history = chunked.result, chunked.ring_history
            assert whole.dtype is result.dtype is dtype
            assert whole.values.shape == result.values.shape == (3, 2 * t - 1, 2 * h, 2 * w)
            assert whole.values.dtype == result.values.dtype == np.float32
            assert np.isfinite(whole.values).all() and np.isfinite(result.values).all()
            assert whole.values.tobytes() == result.values.tobytes(), inputs[-1]
            assert len(history) == len(chunks)
            assert rings_equal(whole.rings, result.rings) and rings_equal(history[-1], result.rings)
            for seen, (stem, time_ring) in zip(accumulate(chunks), history, strict=True):
                assert (stem.op_index, time_ring.op_index) == (0, 1)
                assert stem.length == min(2, seen) and stem.phase is oracle.RingPhase.STREAMING
                if seen == 1:
                    assert time_ring.length == 0 and time_ring.phase is oracle.RingPhase.FIRST_FRAME_BYPASS
                else:
                    assert time_ring.length == min(2, seen - 1) and time_ring.phase is oracle.RingPhase.STREAMING
            parity[dtype.value] += 1
    assert min(parity.values()) == len(inputs) >= 32
    return dict(seed=seed, valid=len(inputs), rejected=_rejections(program), inputs=inputs,
                exact_parity=parity, strip_plans=_check_geometry())


def test_packaging_release(tmp_path):
    status = _sanitize(tmp_path)
    wheel, child, purelib = _install(tmp_path)
    installed = _run(tmp_path, *child, _INSTALLED, purelib)
    boundaries = _boundaries()
    workers = _run(tmp_path, *child, _WORKERS)
    witness = dict(sanitizer_returncode=status, wheel=wheel, installed=json.loads(installed.stdout),
                   boundaries=boundaries, workers=json.loads(workers.stdout))
    (tmp_path / "packaging_release_witness.json").write_text(json.dumps(witness, sort_keys=True), encoding="utf-8")
    assert json.loads((tmp_path / "packaging_release_witness.json").read_text(encoding="utf-8")) == witness
