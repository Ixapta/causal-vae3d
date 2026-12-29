import json
from dataclasses import replace
from hashlib import sha256
from itertools import pairwise, product

import numpy as np
import pytest

import causal_vae3d.causal_decode_oracle as oracle
import causal_vae3d.decoder_profiles as dp
import causal_vae3d.halo_geometry as geometry
from causal_vae3d.causal_decode_oracle import DecodeDType, DecodeResult, decode_untiled
from causal_vae3d.halo_geometry import Interval, compute_halo_plan
from causal_vae3d.seam_parity_oracle import Axis, Exactness, ParityStatus, Seam, evaluate_parity
from causal_vae3d.sota_bench_contract import BASELINES, GPUS, build_benchmark_contract

FP32, BF16 = DecodeDType
WAN, WAN22, LTX, HUNYUAN, COG, FLUX = (profile.reduced for profile in dp.PROFILES.values())


def region(*axes):
    return geometry.Region(*(Interval(*axis) for axis in axes))


def inputs(program, extent):
    return oracle.build_latent(program, extent), oracle.build_weights(program)


# id, spatial scale, norm kind, norm scope, temporal padding, barrier op kinds, frames for T = 1, 2, 3
TABLE = (
    ("wan2.1", 8, "channel_rms", "pointwise", "causal_zero", {"attention"}, (1, 5, 9)),
    ("wan2.2", 16, "channel_rms", "pointwise", "causal_zero", {"attention"}, (1, 5, 9)),
    ("ltx2", 32, "pixel_rms", "pointwise", "symmetric_replicate", set(), (1, 9, 17)),
    ("hunyuanvideo", 8, "group", "full_volume", "causal_replicate_first", {"norm", "attention"}, (1, 5, 9)),
    ("cogvideox", 8, "group_latent_conditioned", "decode_chunk", "causal_replicate_first", {"norm"}, (1, 8, 9)),
    ("flux2", 8, "group", "frame", "single_frame", {"norm", "attention"}, (1,)),
)


@pytest.mark.parametrize(("name", "scale", "kind", "scope", "padding", "barriers", "frames"), TABLE)
def test_profiles_decode_reproducibly(name, scale, kind, scope, padding, barriers, frames):
    profile = dp.PROFILES[name]
    full, small = profile.program, profile.reduced
    assert list(dp.PROFILES) == [row[0] for row in TABLE] and "diffusers main@0fe91f0" in profile.provenance
    assert (full.norm_kind, full.norm_scope, full.temporal_padding) == (kind, scope, padding)
    assert [replace(op, c_in=0, c_out=0) for op in full.ops] == [replace(op, c_in=0, c_out=0) for op in small.ops]
    for (count, expected), dtype in product(enumerate(frames, start=1), DecodeDType):
        first, again = (decode_untiled(small, *inputs(small, (count, 2, 3)), dtype) for _ in range(2))
        assert first.values.shape == (3, expected, 2 * profile.spatial_scale, 3 * scale)
        assert first.values.tobytes() == again.values.tobytes()
    plan = compute_halo_plan(full, (1, 4, 4), region((0, 1), (scale, 2 * scale), (scale, 2 * scale)))
    assert {node.op_kind for node in plan.barriers} == barriers
    assert (plan.latent_halo is None) == bool(barriers)


def test_convolution_matches_hand_arithmetic():
    program = replace(WAN, ops=(dp.conv(4, 3),))
    latent, weights = inputs(program, (3, 4, 4))
    padded = np.pad(latent, ((0, 0), (2, 0), (1, 1), (1, 1)))
    expected = np.sum(weights[0]["kernel"][1] * padded[:, 1:4, 2:5, 0:3]) + weights[0]["bias"][1]
    assert decode_untiled(program, latent, weights).values[1, 1, 2, 0] == pytest.approx(expected, abs=1e-5)


LAYOUTS = (  # layout, (c_in, c_out), factor, input channel behind each output sample in (c, t, y, x) order
    ("replicate", (2, 2), (1, 2), [0, 0, 0, 0, 1, 1, 1, 1]),
    ("shuffle_thw", (4, 1), (1, 2), [0, 1, 2, 3]),
    ("shuffle_twh", (4, 1), (1, 2), [0, 2, 1, 3]),
    ("factor_major", (4, 2), (2, 1), [0, 2, 1, 3]),
    ("repeat_interleave", (2, 1), (1, 2), [0, 0, 1, 1]),
    ("shuffle_repeat", (4, 2), (1, 2), [0, 1, 2, 3, 0, 1, 2, 3]),
)


@pytest.mark.parametrize(("layout", "widths", "factor", "channels"), LAYOUTS)
def test_channel_layouts(layout, widths, factor, channels):
    program = replace(FLUX, latent_channels=widths[0], ops=(dp.expand(*widths, *factor, dp.ChannelLayout(layout)),))
    latent = np.arange(widths[0], dtype=np.float32).reshape(-1, 1, 1, 1)
    assert decode_untiled(program, latent, oracle.build_weights(program)).values.ravel().tolist() == channels


@pytest.mark.parametrize(("program", "dtype"), product((WAN, WAN22), DecodeDType))
def test_chunked_decode_and_causality(program, dtype):
    assert [p.reduced for p in dp.PROFILES.values() if p.reduced.streams_exactly] == [WAN, WAN22]
    latent, weights = inputs(program, (4, 2, 2))
    whole = decode_untiled(program, latent, weights, dtype)
    starts = (0, 1, 5, 9)
    for partition in ((1, 1, 1, 1), (2, 2), (1, 3), (3, 1), (1, 2, 1)):
        chunked = oracle.decode_chunked(program, latent, weights, partition, dtype)
        report = evaluate_parity(whole, chunked.result, [Seam(Axis.T, starts[t]) for t in np.cumsum(partition)[:-1]])
        assert report.status is ParityStatus.PASSED and report.metrics.rings_equal and report.metrics.seams_clean
        bypassed = [sum(r.phase is oracle.RingPhase.FIRST_FRAME_BYPASS for r in h) for h in chunked.ring_history]
        assert bypassed == [2 * int(partition[0] == 1)] + [0] * (len(partition) - 1)
    for t in range(1, 4):
        poked = latent.copy()
        poked[:, t] += 1.0
        changed = decode_untiled(program, poked, weights, dtype).values
        assert changed[:, : starts[t]].tobytes() == whole.values[:, : starts[t]].tobytes()
        assert not np.array_equal(changed[:, starts[t]], whole.values[:, starts[t]])


UP2 = (dp.conv(4, 4), *dp.nearest_upsample(4, 3, 1))
HAND_CASES = (  # ops, tile, latent halo (t, y, x)
    ((dp.conv(4, 3),), ((3, 5), (4, 7), (4, 7)), ((2, 0), (1, 1), (1, 1))),
    (UP2, ((5, 6), (8, 12), (8, 12)), ((4, 0), (2, 2), (2, 2))),
    (UP2, ((0, 6), (9, 12), (20, 24)), ((0, 0), (1, 2), (2, 0))),
    (dp.wan_upsample(4, 3, 2), ((7, 8), (8, 12), (8, 12)), ((2, 0), (1, 1), (1, 1))),
    (dp.wan_upsample(4, 3, 2), ((1, 2), (8, 12), (8, 12)), ((0, 0), (1, 1), (1, 1))),  # frame 0 bypasses
)


@pytest.mark.parametrize(("ops", "tile", "halo"), HAND_CASES)
def test_halo_hand_cases(ops, tile, halo):
    plan = compute_halo_plan(replace(WAN, ops=ops), (6, 12, 12), region(*tile))
    assert (plan.latent_halo.t, plan.latent_halo.y, plan.latent_halo.x) == halo


INTERLEAVE = dp.ChannelLayout.REPEAT_INTERLEAVE
STACKS = (  # barrier-free
    replace(WAN, ops=UP2),
    replace(WAN22, ops=dp.expanding_residual(dp.resnet(4, 8) + dp.wan_upsample(8, 4, 2), 4, 2, INTERLEAVE)),
    replace(LTX, ops=(dp.conv(4, 8), *dp.ltx2_upsample(8), *dp.resnet(4, 3))),
    replace(HUNYUAN, ops=(dp.conv(4, 4), *dp.nearest_upsample(4, 3, 2))),
)


@pytest.mark.parametrize("program", STACKS)
def test_halo_is_sufficient_and_tight(program):
    latent, weights = inputs(program, (3, 16, 16))
    whole = decode_untiled(program, latent, weights).values
    tile = region((0, whole.shape[1]), (14, 18), (16, 18))
    needed = compute_halo_plan(program, (3, 16, 16), tile).latent_region

    def judge(crop):
        naive = oracle.decode_naive_tile(program, latent, weights, crop, tile)
        return evaluate_parity(DecodeResult(whole[tile.slices], FP32, ()), DecodeResult(naive, FP32, ()))

    assert judge(needed).metrics.exactness is Exactness.BIT_EXACT
    for axis, (low, high) in product("yx", ((1, 0), (0, 1))):
        span = getattr(needed, axis)
        assert judge(replace(needed, **{axis: Interval(span.lo + low, span.hi - high)})).status is ParityStatus.FAILED


@pytest.mark.parametrize("scope", (dp.NormScope.FRAME, dp.NormScope.FULL_VOLUME))
@pytest.mark.parametrize("cuts", (((0, 4, 9), (0, 8, 11)), ((0, 9), (0, 4, 8, 11)), ((0, 8, 9), (0, 11))))
def test_canonical_statistics_ignore_tile_partition(cuts, scope):
    values = oracle.build_latent(WAN, (3, 9, 11))
    expected = geometry.canonical_group_statistics(values, 2, scope)
    assert expected.mean[1].mean() == pytest.approx(values[2:].astype(np.float64).mean(), abs=1e-12)
    statistics = geometry.CanonicalStatistics(values.shape, 2, scope)
    for y, x in reversed(list(product(*map(pairwise, cuts)))):
        tile = region((0, 3), y, x)
        statistics.add_tile(tile, values[tile.slices])
    merged = statistics.finalize()
    assert (merged.mean.tobytes(), merged.var.tobytes()) == (expected.mean.tobytes(), expected.var.tobytes())


HARD_CUT, BLEND = np.repeat([1.0, 0.0], 16), np.linspace(1.0, 0.0, 32)


@pytest.mark.parametrize(("program", "ramp"), ((HUNYUAN, HARD_CUT), (WAN, BLEND)))
def test_per_tile_statistics_and_blended_overlap_are_not_exact(program, ramp):
    latent, weights = inputs(program, (1, 12, 2))
    whole = decode_untiled(program, latent, weights)
    top, bottom = (
        oracle.decode_naive_tile(program, latent, weights, region((0, 1), y, (0, 2)), region((0, 1), out, (0, 16)))
        for y, out in (((0, 8), (0, 64)), ((4, 12), (32, 96)))
    )
    ramp = ramp.astype(np.float32)[:, None]
    mixed = top[:, :, 32:] * ramp + bottom[:, :, :32] * (1 - ramp)
    stitched = np.concatenate([top[:, :, :32], mixed, bottom[:, :, 32:]], axis=2)
    report = evaluate_parity(whole, replace(whole, values=stitched))
    assert report.status is ParityStatus.FAILED and report.metrics.exactness is Exactness.NON_EXACT


def flat(value, dtype=FP32, shape=(3, 2, 4, 4)):
    return DecodeResult(np.full(shape, value, dtype=np.float32), dtype, ())


VERDICTS = (
    (flat(1), flat(1, BF16), "REJECTED_DTYPE_MISMATCH"),
    (flat(1, shape=(3, 0, 4, 4)), flat(1, shape=(3, 0, 4, 4)), "REJECTED_EMPTY"),
    (flat(1), flat(1, shape=(3, 2, 4, 5)), "REJECTED_SHAPE_MISMATCH"),
    (flat(np.inf), flat(np.inf), "REJECTED_NON_FINITE"),
    (flat(0.1, BF16), flat(0.1, BF16), "REJECTED_NOT_BF16"),
    (flat(1), flat(1 + 8e-6), "PASSED"),
    (flat(1), flat(1 + 1.3e-5), "FAILED"),
    (flat(2**-4, BF16), flat(2**-4 + 2**-11, BF16), "PASSED"),
    (flat(2**-4, BF16), flat(2**-4 + 3 * 2**-11, BF16), "FAILED"),
    (flat(1e-6), flat(-1e-6), "FAILED"),  # within L_inf, opposite direction
)


@pytest.mark.parametrize(("reference", "candidate", "status"), VERDICTS)
def test_parity_verdicts(reference, candidate, status):
    report = evaluate_parity(reference, candidate)
    assert report.status == status and (report.metrics is None) == status.startswith("REJECTED")


@pytest.mark.parametrize(("axis", "coordinate"), ((Axis.T, 5), (Axis.Y, 8), (Axis.X, 16)))
def test_ring_and_seam_defects_are_detected(axis, coordinate):
    whole = decode_untiled(WAN, *inputs(WAN, (3, 3, 3)))
    head, *tail = whole.rings
    report = evaluate_parity(whole, replace(whole, rings=(replace(head, frames=head.frames + 1), *tail)))
    assert report.status is ParityStatus.FAILED and report.metrics.l_inf == 0.0
    broken = whole.values.copy()
    for width in (1, 2):
        np.moveaxis(broken, axis, 0)[coordinate : coordinate + width] += 0.01
    report = evaluate_parity(whole, replace(whole, values=broken), [Seam(axis, coordinate)])
    assert report.status is ParityStatus.FAILED and not report.metrics.seams_clean
    assert report.metrics.sharpest_seam == Seam(axis, coordinate)


def test_benchmark_contract():
    contract = build_benchmark_contract()
    document = json.loads(contract.canonical_json)
    assert contract == build_benchmark_contract()
    assert contract.canonical_json == json.dumps(document, sort_keys=True, separators=(",", ":"))
    keys = [(entry["baseline"], entry["gpu"], entry["profile"]) for entry in document["entries"]]
    assert sorted(keys) == sorted(product(BASELINES, GPUS, dp.PROFILES)) and len(keys) == 96
    for entry in document["entries"]:
        assert entry["measured_latency_ms"] is entry["measured_peak_bytes"] is None
        ratios = [entry[f"ratio_{base}_over_peak"] for base in ("untiled_full_volume", "upstream_default")]
        assert {number["evidence"] for number in (entry["peak_bytes"], *ratios)} == {"MODELED"}
        assert ratios[0]["value"] >= ratios[1]["value"] > 0


def test_stored_ground_truth_is_exact(tmp_path):
    whole, contract = decode_untiled(WAN, *inputs(WAN, (2, 2, 2))), build_benchmark_contract()
    array, manifest = tmp_path / "decode.npy", tmp_path / "contract.json"
    np.save(array, whole.values)
    manifest.write_text(contract.canonical_json)
    stored = replace(whole, values=np.load(array))
    assert evaluate_parity(stored, whole).metrics.exactness is Exactness.BIT_EXACT
    assert sha256(manifest.read_bytes()).hexdigest() == contract.sha256
