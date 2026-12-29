import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import causal_vae3d as package

v3 = package.v3_wavefront_bridge
REPO = Path(__file__).resolve().parents[1]
LOG = """Compiling entry function 'k' for 'sm_89'
Used {} registers, 0 bytes cmem[0]
k stack, {} bytes spill stores, {} bytes spill loads
"""


def conv(x, w):
    x, k = np.pad(x, ((0, 0), (1, 1), (1, 1), (0, 0))), w.shape[-1]
    h, width = x.shape[1] - k + 1, x.shape[2] - k + 1
    return sum(x[:, i : i + h, j : j + width] @ w[:, :, i, j].T for i, j in np.ndindex(k, k))


def upsample(x, w, bias=0, **crop):
    return v3.unshuffle2x2_crop_bias_np(conv(x, v3.fold_nearest2x_conv3x3_to_2x2_np(w)), bias, **crop)


def error(a, b):
    return abs(a - b).max()


@pytest.mark.parametrize("h,w", [(7, 9), (16, 24), (15, 21)])
def test_fold_matches_upsampled_convolution(h, w):
    rng = np.random.default_rng(h)
    x, weight, bias = rng.normal(size=(2, h, w, 5)), rng.normal(size=(3, 5, 3, 3)), rng.normal(size=3)
    expected = conv(x.repeat(2, 1).repeat(2, 2), weight) + bias
    for y0, rows in ((0, 2 * h), (1, 2 * h - 2), (3, 5), (5, 4)):
        assert error(upsample(x, weight, bias, out_y0=y0, h_out=rows), expected[:, y0 : y0 + rows]) <= 1e-12
    with pytest.raises(ValueError):
        upsample(x, weight, bias, out_y0=1, h_out=2 * h)
    weight[tuple(rng.integers(weight.shape))] += 1e-3
    assert error(upsample(x, weight, bias), expected) > 1e-6


def decode(z, p, weights, stream):
    """Three upsamplings, each followed by six convolutions, and conv_out."""

    def level(x, w, y0, h):
        x = upsample(x, w[0], out_y0=y0, h_out=h)
        for weight in w[1:]:
            x = np.tanh(conv(x, weight))
        return x

    x, y0 = level(z[:, p.a8 : p.b8], weights[0], p.up0_out_y0, p.b4 - p.a4), p.up1_first_out_y0
    if stream:
        x, y0 = x[:, p.up1_tc_src_y0 :][:, : p.b4_out - p.a4_out], p.up1_stream_out_y0
    x = level(level(x, weights[1], y0, p.b2 - p.a2), weights[2], p.up2_out_y0, p.b1 - p.a1)
    return conv(x, weights[0, 0])[:, p.final_crop_y0 :][:, : p.final_out_h]


@pytest.mark.parametrize("h_lat", [60, 90, 135])
def test_strips_cover_the_frame_without_seams(h_lat):
    rng = np.random.default_rng(h_lat)
    z, weights = rng.normal(size=(1, h_lat, 1, 2)), rng.normal(size=(3, 7, 2, 2, 3, 3)) / 3
    expected = decode(z, *v3.compute_strip_plan_v3(h_lat, 1), weights, False)
    for n in (1, 2, 3, 4, 6, 9):
        plans = v3.compute_strip_plan_v3(h_lat, n)
        assert [y for p in plans for y in range(p.final_dst_y0, p.final_dst_y0 + p.final_out_h)] == [*range(8 * h_lat)]
        for stream in (False, True):
            assert error(np.concatenate([decode(z, p, weights, stream) for p in plans], 1), expected) <= 1e-12


@pytest.mark.parametrize("channels", [128, 256, 384, 512])
def test_groupnorm_matches_the_full_volume(channels):
    rng = np.random.default_rng(channels)
    x = rng.normal(size=(2, 12, 5, channels)) + np.linspace(0, 3, 12)[:, None, None]
    gamma, beta = rng.normal(size=(2, channels))
    groups = x.reshape(-1, 32, channels // 32)
    mean, var = groups.mean((0, 2), keepdims=True), groups.var((0, 2), keepdims=True)
    expected = ((groups - mean) / np.sqrt(var + 1e-6)).reshape(x.shape) * gamma + beta
    strips = np.split(x, [3, 4, 9], 1)
    assert error(np.concatenate(v3.streaming_groupnorm_two_pass_np(strips, gamma, beta), 1), expected) <= 1e-12
    naive = [v3.streaming_groupnorm_two_pass_np([strip], gamma, beta)[0] for strip in strips]
    assert error(np.concatenate(naive, 1), expected) > 1e-2


def test_lanes():
    lanes = {96: (4, 3), 128: (4, 4), 192: (8, 3), 256: (8, 4), 384: (16, 3), 512: (16, 4), 1024: (32, 4)}
    assert {c: v3.channel_lane_plan(c)[1::2] for c in v3.V3_SUPPORTED_CHANNELS} == lanes
    with pytest.raises(ValueError):
        v3.channel_lane_plan(160)


def test_build_gate(tmp_path):
    report = v3.run_v3_cuda_build_gate(tmp_path / "build")
    assert report.status == v3.V3BuildStatus.PASSED, report.problems
    assert (report.audited_kernels, report.total_production_kernels) == (28, 84)
    assert any("ixapta_unshuffle2x2_pack_bf16_kernelILi192ELi8E" in name for name in report.registers)
    assert max(report.registers.values()) <= 128 and report.ptx_sha256.keys() == report.registers.keys()
    (tmp_path / "witness.json").write_text(json.dumps(report._asdict(), sort_keys=True))


def test_gate_fails_closed(tmp_path, monkeypatch):
    assert v3.audit_v3_ptxas_log(LOG.format(128, 0, 0)).status == v3.V3BuildStatus.PASSED
    for log in ("", LOG.format(129, 0, 0), LOG.format(9, 4, 0), LOG.format(9, 0, 4)):
        assert v3.audit_v3_ptxas_log(log).status == v3.V3BuildStatus.FAILED
    assert v3.run_v3_cuda_build_gate(tmp_path / "k", toolchain=tmp_path).status == v3.V3BuildStatus.TOOLCHAIN_ABSENT
    assert "--optimize=2" in v3.assemble_v3_nvcc_argv(tmp_path / "k", opt_level=2)
    for bad in ({"arch": "sm_70"}, {"opt_level": 4}, {"opt_level": "fast"}, {"extra_flags": ["--use_fast_math"]}):
        with pytest.raises(ValueError):
            v3.assemble_v3_nvcc_argv(tmp_path / "k", **bad)
    monkeypatch.setattr(tempfile, "tempdir", str(REPO.parent))
    for outside in (REPO / "build", REPO.parent):
        with pytest.raises(ValueError):
            v3.run_v3_cuda_build_gate(outside)


def test_package_imports_without_torch():
    assert {"v3_wavefront_bridge", "wavefront_abi_bridge", "cuda_build_gate"} <= set(package.__all__)
    code = "import sys; sys.modules['torch'] = None; import causal_vae3d.v3_wavefront_bridge"
    subprocess.run([sys.executable, "-B", "-c", code], cwd=REPO / "src", check=True)
