"""Tier-1 checks of the wavefront engine. CUDA code is only read as text here, never compiled or executed."""

import shutil
import subprocess
from dataclasses import replace
from itertools import accumulate
from pathlib import Path

import numpy as np
import pytest

from causal_vae3d.causal_decode_oracle import DecodeDType, build_latent, build_weights, decode_untiled
from causal_vae3d.cuda_build_gate import (
    ARCHES, GateStatus, build_matrix, evaluate_ptxas_log, run_build_gate,
)
from causal_vae3d.decoder_profiles import GROUP_NORMS, PROFILES, FirstFrameRule, OpKind, TemporalPadding
from causal_vae3d.seam_parity_oracle import Axis, ParityStatus, Seam, evaluate_parity, rings_equal
from causal_vae3d.sota_bench_contract import DecodeExtent, Evidence, _latent_extent, modeled_peak_bytes
from causal_vae3d.wavefront_abi_bridge import (
    Backend, MemoryItem, NativeStatus, TileGeometry, chunk_partition, decode_wavefront, plan_memory_ledger,
)

NATIVE = Path(__file__).parents[1] / "native"
EACH_PROFILE = pytest.mark.parametrize("profile", PROFILES.values(), ids=PROFILES)
BARRIERS = [  # programs of one group norm or attention op
    replace(program, ops=(op,), latent_channels=op.c_in)
    for program in (profile.reduced for profile in PROFILES.values())
    for op in {op.kind: op for op in program.ops}.values()
    if op.kind is OpKind.ATTENTION or (op.kind is OpKind.NORM and program.norm_kind in GROUP_NORMS)
]


def _compile(output, *arguments, opt_level=2):
    compiler = shutil.which("g++") or shutil.which("clang++")
    assert compiler, "no C++20 compiler: install g++ or clang++ to build the host reference"
    command = [compiler, "-std=c++20", f"-O{opt_level}", "-ffp-contract=off", "-pthread", "-o", output, *arguments]
    build = subprocess.run(command, capture_output=True, text=True)
    assert build.returncode == 0, f"native build failed:\n{build.stderr}"
    return output


@pytest.fixture(scope="module")
def library(tmp_path_factory):
    flags = ("-shared", "-fPIC", f"-Wl,--version-script={NATIVE / 'exports.map'}")
    return _compile(tmp_path_factory.mktemp("native") / "libvae3d.so", *flags, *NATIVE.glob("src/*.cpp"))


def test_abi_rejections(library, tmp_path):
    test = _compile(tmp_path / "abi", NATIVE / "tests/test_vae3d_abi.cpp", library, f"-Wl,-rpath,{library.parent}")
    run = subprocess.run([test], capture_output=True, text=True)
    assert run.returncode == 0, run.stdout


@pytest.mark.parametrize("dtype", DecodeDType)
@EACH_PROFILE
def test_parity_rings_and_tracked_memory(library, profile, dtype):
    program, extent = profile.reduced, (min(5, _latent_extent(profile)[0]), 3, 3)
    latent, weights, scale = build_latent(program, extent), build_weights(program), profile.spatial_scale
    ends = accumulate(chunk_partition(program, extent[0]))
    oracle = [decode_untiled(program, latent[:, :end], weights, dtype) for end in ends]
    cuts = [Seam(Axis.T, prefix.values.shape[1]) for prefix in oracle[:-1]]
    for geometry in (TileGeometry(), TileGeometry(2, 5, 2, 3, 0), TileGeometry(3, 23, 1, 2, 1 << 12)):
        outcome = decode_wavefront(program, latent, weights, library, geometry, dtype)
        assert (outcome.status, outcome.backend) == (NativeStatus.OK, Backend.HOST_REFERENCE)
        steps = ((Axis.Y, geometry.band_rows * scale), (Axis.X, geometry.tile_width))
        seams = [Seam(axis, at) for axis, step in steps for at in range(step, 3 * scale, step)]
        report = evaluate_parity(oracle[-1], outcome.result, cuts + seams)
        assert report.status is ParityStatus.PASSED and report.metrics.seams_clean, report
        assert outcome.result.values.tobytes() == oracle[-1].values.tobytes()  # so every geometry agrees
        assert all(rings_equal(want.rings, got) for want, got in zip(oracle, outcome.ring_history, strict=True))
        assert bool(outcome.result.rings) == program.is_causal
        assert plan_memory_ledger(program, extent, library, dtype, geometry).items == outcome.items


@pytest.mark.parametrize("program", BARRIERS)
def test_barriers_are_global(library, program):
    latent, weights = build_latent(program, (1, 6, 6)), build_weights(program)
    whole = decode_untiled(program, latent, weights).values
    crop = decode_untiled(program, latent[:, :, :3], weights).values
    assert (whole[:, :, :3] != crop).any()
    for geometry in (TileGeometry(1, 1), TileGeometry(4, 5), TileGeometry(6, 6)):
        outcome = decode_wavefront(program, latent, weights, library, geometry)
        assert outcome.result.values.tobytes() == whole.tobytes()


def test_time_expand_history_and_halo(library):
    wan, padding = PROFILES["wan2.1"].reduced, TemporalPadding.CAUSAL_REPLICATE_FIRST
    time = next(op for op in wan.ops if op.kind is OpKind.TIME_EXPAND)
    lone = replace(wan, ops=(time,), latent_channels=time.c_in, temporal_padding=padding)
    latent, weights = build_latent(lone, (3, 4, 16)), build_weights(lone)
    outcome, want = decode_wavefront(lone, latent, weights, library), decode_untiled(lone, latent, weights)
    assert outcome.result.values.tobytes() == want.values.tobytes()
    assert rings_equal(want.rings, outcome.result.rings)
    first = outcome.ring_history[0][0]
    assert first.length == 0 and not first.frames.any()
    long = replace(lone, ops=(replace(time, factor=(4, 1)),))  # could bypass more frames than exist
    assert decode_wavefront(long, latent, weights, library).status is NativeStatus.PROGRAM

    wide = replace(lone, ops=(replace(time, kernel=(3, 3)),), first_frame_rule=FirstFrameRule.SINGLE_FRAME)
    conv = replace(wide, ops=(replace(wide.ops[0], kind=OpKind.CONV, c_out=2 * time.c_out),))
    weights = build_weights(conv)
    values = decode_wavefront(wide, latent, weights, library, TileGeometry(1, 3)).result.values
    assert (np.concatenate([values[:, ::2], values[:, 1::2]]) == decode_untiled(conv, latent, weights).values).all()


@EACH_PROFILE
def test_720p_ledger(library, profile):
    ledger = plan_memory_ledger(profile.program, _latent_extent(profile), library)
    assert (ledger.evidence, set(ledger.items)) == (Evidence.MODELED, set(MemoryItem))
    assert ledger.untiled_bytes == modeled_peak_bytes(profile, DecodeExtent.FULL_VOLUME)
    assert ledger.reduction >= (8.0 if profile.contract_frames > 1 else 1.0), ledger  # Flux2 is one frame


def test_unavailable_backends_are_typed(library, tmp_path):
    program = PROFILES["flux2"].reduced
    latent, weights = build_latent(program, (1, 2, 2)), build_weights(program)
    for path, backend in ((library, Backend.CUDA), (tmp_path / "absent.so", Backend.HOST_REFERENCE)):
        outcome = decode_wavefront(program, latent, weights, path, backend=backend)
        assert outcome == (NativeStatus.BACKEND_UNAVAILABLE, None, None, (), None)


KERNEL = """ptxas info    : Compiling entry function 'k' for 'sm_86'
ptxas         .     0 bytes stack size, {1} bytes spill stores, 0 bytes spill loads
ptxas info    : Used {0} registers, 360 bytes cmem[0]
"""
CLEAN = KERNEL.format(128, 0)
BAD_LOGS = [
    KERNEL.format(129, 0),
    KERNEL.format(8, 4),
    KERNEL.format("?", 0),
    CLEAN + "Compiling entry function",
    CLEAN.replace("sm_86", "sm_89"),
    "",
]


@pytest.mark.parametrize("log", BAD_LOGS)
def test_ptxas_log(log):
    assert evaluate_ptxas_log(CLEAN, "sm_86").status is GateStatus.PASSED
    assert evaluate_ptxas_log(log, "sm_86").status is GateStatus.FAILED


def test_build_gate_and_cuda_sources_as_text(tmp_path):
    cuda = (NATIVE / "cuda/vae3d_cuda_backend.cu").read_text()
    matrix, text = build_matrix(2), (NATIVE / "build_kernels.sh").read_text()
    assert tuple(matrix) == ARCHES == ("sm_86", "sm_89", "sm_120", "sm_90a", "sm_100a")
    assert all(flags[0][-1] == "2" and flags[-1].endswith(f"code={arch}") for arch, flags in matrix.items())
    assert f"arches=({' '.join(matrix).replace('sm_', '')})" in text
    assert all(word in text for word in ("--fmad=false", "-O${opt_level}", "memcheck racecheck", "cuda_backend.cu"))
    assert all(word in cuda for word in ("__global__", "allocate(", "release(", "copy(", "run(", "<CudaExec>"))
    assert run_build_gate(NATIVE.parent, tmp_path, env={"PATH": str(tmp_path)}).status is GateStatus.TOOLCHAIN_ABSENT
