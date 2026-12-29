"""Check the package, the README, offline exactness and, given a receipt, GPU speed. Exits 0 on PASS, 1 on FAIL."""

import argparse
import json
import sys
from pathlib import Path

from causal_vae3d import release_gate as gate


def run_regression_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--tier2-receipt", type=Path, help="output of repro_vs_diffusers_tiled.py from an NVIDIA L4")
    parser.add_argument("--max-regression-pct", type=float, default=gate.MAX_REGRESSION_PCT)
    args = parser.parse_args(argv)
    if not 0 <= args.max_regression_pct <= gate.MAX_REGRESSION_PCT:
        parser.error(f"--max-regression-pct must be from 0 to {gate.MAX_REGRESSION_PCT}")
    receipt = None
    if args.tier2_receipt is not None:
        if not args.tier2_receipt.is_file():
            parser.error(f"no receipt at {args.tier2_receipt}")
        receipt = json.loads(args.tier2_receipt.read_text("utf-8"))
        if receipt is None:
            parser.error("the receipt is empty")
    report = gate.run_package_regression_gate(
        args.repo_root, tier2_gpu_receipt=receipt, max_regression_pct=args.max_regression_pct
    )
    findings = [finding._asdict() for finding in report.findings]
    print(json.dumps(report._asdict() | {"findings": findings}, sort_keys=True, indent=1))
    return int(report.verdict is not gate.ReleaseVerdict.PASS)


if __name__ == "__main__":
    sys.exit(run_regression_cli())
