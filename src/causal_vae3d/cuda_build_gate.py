"""CUDA build gate: build matrix, ptxas limits and sanitizer run."""

import re
import subprocess
from collections.abc import Mapping
from enum import StrEnum
from pathlib import Path
from typing import Literal, NamedTuple

ARCHES = ("sm_86", "sm_89", "sm_120", "sm_90a", "sm_100a")
_ABSENT_EXIT = 3
_ENTRY = re.compile(r"Compiling entry function '([^']+)' for '(\w+)'")
_REGISTERS = re.compile(r"Used (\d+) registers")
_SPILLS = re.compile(r"(\d+) bytes spill stores, (\d+) bytes spill loads")


class GateStatus(StrEnum):
    PASSED = "PASSED"
    FAILED = "FAILED"
    TOOLCHAIN_ABSENT = "TOOLCHAIN_ABSENT"


class GateReport(NamedTuple):
    status: GateStatus
    problems: tuple[str, ...] = ()


def _judge(problems: list[str]) -> GateReport:
    return GateReport(GateStatus.FAILED if problems else GateStatus.PASSED, tuple(problems))


def build_matrix(opt_level: int = 3) -> dict[str, tuple[str, ...]]:
    """nvcc flags per architecture, as in build_kernels.sh."""
    if opt_level not in range(4):
        raise ValueError(f"opt_level must be 0 to 3, got {opt_level}")
    flags = (f"-O{opt_level}", "--fmad=false", "-gencode")
    return {arch: (*flags, f"arch=compute_{arch[3:]},code={arch}") for arch in ARCHES}


def evaluate_ptxas_log(log: str, arch: str, max_registers: int = 128, max_spill: int = 0) -> GateReport:
    """Judge every kernel compiled for arch. Missing kernels or figures are failures."""
    _, *fields = _ENTRY.split(log)
    kernels = [(name, body) for name, target, body in zip(*[iter(fields)] * 3, strict=True) if target == arch]
    problems = [] if kernels else [f"no kernel compiled for {arch}"]
    if log.count("Compiling entry") != len(fields) // 3:
        problems.append("bad entry line")
    for name, body in kernels:
        registers, spills = _REGISTERS.findall(body), _SPILLS.findall(body)
        if len(registers) != 1 or len(spills) != 1:
            problems.append(f"{name}: missing or repeated figures")
        elif int(registers[0]) > max_registers or sum(map(int, spills[0])) > max_spill:
            problems.append(f"{name}: {registers} registers, {spills} spill bytes")
    return _judge(problems)


def run_build_gate(
    repo: Path, out_dir: Path, opt_level: int = 3, mode: Literal["build", "sanitize"] = "build",
    env: Mapping[str, str] | None = None,
) -> GateReport:  # fmt: skip
    """Run build_kernels.sh and judge its log; sanitize also runs the ABI test on a GPU."""
    command = ["native/build_kernels.sh", str(out_dir.resolve()), str(opt_level), mode]
    code = subprocess.run(command, cwd=repo, env=env).returncode
    if code:
        status = GateStatus.TOOLCHAIN_ABSENT if code == _ABSENT_EXIT else GateStatus.FAILED
        return GateReport(status, (f"build_kernels.sh exited {code}",))
    log = (out_dir / "ptxas.log").read_text(encoding="utf-8")
    return _judge([problem for arch in ARCHES for problem in evaluate_ptxas_log(log, arch).problems])
