import json
from pathlib import Path

import pytest

import causal_vae3d as package
from benchmarks import repro_vs_diffusers_tiled as repro
from benchmarks import verify_package_regression as regression

gate = package.release_gate
Fault, Perf = gate.GateFault, gate.PerfRegressionStatus
ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text("utf-8")
LEDGER = gate.l4_benchmark_ledger()
BLOCKED = "".join(map(chr, (111, 51)))


def receipt(scale=1.0, **changes):
    timings = {f"{w.id}/{run.name}": run.ms * scale for w in LEDGER.workloads for run in w.v3_runs}
    return gate.seal_receipt({"status": "MEASURED", "gpu": "NVIDIA L4", "timings_ms": timings} | changes, ROOT)


def gate_result(**options):
    report = gate.run_package_regression_gate(ROOT, **options)
    return report.verdict, report.perf_status, {finding.fault for finding in report.findings}


def test_plan_is_deterministic_and_unmeasured(tmp_path, capsys):
    assert package.__version__ == "0.1.0" and "release_gate" in package.__all__
    outputs = []
    for _ in range(2):
        assert repro.run_repro_cli(["--mode", "dry-run-plan"]) == 0
        outputs.append(capsys.readouterr().out)
    plan = json.loads(outputs[0])
    assert outputs[0] == outputs[1] == json.dumps(plan, sort_keys=True, indent=1) + "\n"
    assert plan["status"] == "PLAN_ONLY_NOT_EXECUTED" and '"PASS' not in outputs[0]
    titles = {"A": "480p 81f", "B": "720p 81f", "C1": "720p 121f", "C2": "1080p 81f"}
    assert {w["id"]: w["title"] for w in plan["workloads"]} == titles
    assert all(w.keys() == {"id", "title", "latent", "video", "runs"} for w in plan["workloads"])
    (tmp_path / "witness.json").write_text(outputs[0])


def test_live_modes_need_their_tools(monkeypatch, capsys):
    monkeypatch.setattr(repro, "find_spec", lambda name: None)
    for mode, needed in (("local-gpu", "torch, diffusers, ixapta_vae3d_v3"), ("modal-l4", "modal")):
        assert repro.run_repro_cli(["--mode", mode]) == 2
        out, err = capsys.readouterr()
        assert out == "" and f"{mode} needs {needed}." in err


def test_ratios_come_from_the_raw_numbers(tmp_path):
    ratios = gate.compute_verified_ratios(LEDGER)
    expected = {
        "headline/speedup_min": 59432.0 / 22777.86, "headline/speedup_max": 59432.0 / 15582.67,
        "headline/vram_1080p": 8098.8 / 2511.9, "headline/bf16_psnr_gain_db": 77.31 - 34.08,
        "A/v3 SPEED, 1 strip/speedup/diffusers enable_tiling()": 3.64,
        "C1/v3 BALANCED, 4 strips/speedup/diffusers default streaming": 2.04,
    }  # fmt: skip
    assert {key: ratios[key] for key in expected} == pytest.approx(expected, abs=0.005)
    with pytest.raises(ValueError, match="ledger"):
        gate.compute_verified_ratios(LEDGER._replace(gpu="another"))
    (tmp_path / "witness.json").write_text(json.dumps(ratios, sort_keys=True))


@pytest.mark.parametrize("old, new, faults", [
    ("## License", "## License", set()),
    ("2.61x to", "2.91x to", {Fault.RATIO_MISMATCH}),
    ("| 3.64x |", "| 3.74x |", {Fault.RATIO_MISMATCH}),
    ("| 2,512 |", "| 1,512 |", {Fault.RATIO_MISMATCH}),
    ("+43.2 dB", "+53.2 dB", {Fault.RATIO_MISMATCH}),
    ("2.51 GB", "1.51 GB", {Fault.RATIO_MISMATCH}),
    ("| out of memory |", "| 90,000 |", {Fault.RATIO_MISMATCH}),
    ("(LICENSE)", "(LICENCE)", {Fault.BROKEN_LINK}),
    ("import torch\n", "import torch as\n", {Fault.INVALID_CODE_BLOCK}),
    ("## License", f"## {BLOCKED} License", {Fault.FORBIDDEN_TOKEN}),
    ("## License", f"Use -{chr(79)}3. License", {Fault.FORBIDDEN_TOKEN}),
    ("## License", f"In {chr(47)}opt{chr(47)}demo. License", {Fault.FORBIDDEN_TOKEN}),
])  # fmt: skip
def test_readme_edits_are_caught(old, new, faults):
    assert old in README
    findings = gate.verify_readme_consistency(README.replace(old, new), ROOT, LEDGER)
    assert {finding.fault for finding in findings} == faults


def test_regression_cli_passes_without_claiming_gpu_speed(tmp_path, capsys):
    assert regression.run_regression_cli([]) == 0
    text = capsys.readouterr().out
    report = json.loads(text)
    assert (report["verdict"], report["perf_status"], report["findings"]) == ("PASS", "NOT_RUN_NO_GPU", [])
    assert report["fold2x2_max_abs_err"] <= 1e-12
    assert len(report["seam_psnr_db"]) == 4 and min(report["seam_psnr_db"].values()) >= 75
    (tmp_path / "witness.json").write_text(text)
    for argv in (["--tier2-receipt", str(tmp_path / "none")], ["--max-regression-pct", "nan"]):
        with pytest.raises(SystemExit, match="2"):
            regression.run_regression_cli(argv)


def test_missing_artifacts_fail(tmp_path):
    report = gate.run_package_regression_gate(tmp_path)
    assert report.verdict == "FAIL" and {finding.fault for finding in report.findings} == {Fault.MISSING_ARTIFACT}
    details = {finding.detail for finding in report.findings}
    assert {"LICENSE", "setup.py", "NODE_CLASS_MAPPINGS lacks IxiVAEDecodeWavefront"} < details


def test_planted_decode_errors_fail(monkeypatch):
    names = "fold_nearest2x_conv3x3_to_2x2_np", "compute_strip_plan_v3", "streaming_groupnorm_two_pass_np"
    fold, plan, norm = (getattr(gate, name) for name in names)
    faults = Fault.FOLD2X2_EXACTNESS_VIOLATION, Fault.SEAM_PSNR_VIOLATION, Fault.SEAM_PSNR_VIOLATION

    def short_halo(h, n):  # leaves 1 of the 8 halo rows below every inner strip
        return [p._replace(b1=p.b1 - 7) if p.b1 < 8 * h else p for p in plan(h, n)]

    def norm_per_strip(strips, *args, **options):
        return [norm([strip], *args, **options)[0] for strip in strips]

    for name, planted, fault in zip(names, (lambda w: fold(w) + 1e-10, short_halo, norm_per_strip), faults):
        with monkeypatch.context() as patch:
            patch.setattr(gate, name, planted)
            assert gate_result() == ("FAIL", Perf.NOT_RUN_NO_GPU, {fault})


def test_receipts(tmp_path):
    path, good, slow = tmp_path / "receipt.json", receipt(1.04), receipt(1.06)
    assert gate_result(tier2_gpu_receipt=good) == ("PASS", Perf.PASSED_TIER2_GPU, set())
    cases = [(slow, Fault.PERF_REGRESSION)] + [(bad, Fault.TAMPERED_RECEIPT) for bad in (
        slow | {"timings_ms": good["timings_ms"]}, good | {"source_sha256": ""}, good | {"receipt_sha256": ""}, {}, [],
        receipt(gpu="NVIDIA H100"), receipt(status="PLAN_ONLY_NOT_EXECUTED"), receipt(timings_ms={}),
        receipt(timings_ms=good["timings_ms"] | {"A/v3 SPEED, 1 strip": "fast"}), receipt(0.0), receipt(float("nan")),
    )]  # fmt: skip
    for bad, fault in cases:
        assert gate_result(tier2_gpu_receipt=bad) == ("FAIL", Perf.FAILED_REGRESSION, {fault})
    for document, code in ((good, 0), (slow, 1)):
        path.write_text(json.dumps(document))
        assert regression.run_regression_cli(["--tier2-receipt", str(path)]) == code
    with pytest.raises(ValueError, match="max_regression_pct"):
        gate_result(max_regression_pct=50)
