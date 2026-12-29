"""Release gate: the recorded NVIDIA L4 measurements, the README claims made from them, and live offline checks."""

import ast
import hashlib
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from enum import StrEnum
from itertools import pairwise
from pathlib import Path
from typing import NamedTuple

import numpy as np

from causal_vae3d.causal_decode_oracle import to_bf16
from causal_vae3d.v3_wavefront_bridge import (
    V3NormFamily,
    compute_strip_plan_v3,
    fold_nearest2x_conv3x3_to_2x2_np,
    streaming_groupnorm_two_pass_np,
    unshuffle2x2_crop_bias_np,
)

FOLD2X2_LIMIT = 1e-12
SEAM_PSNR_FLOOR_DB = {"FP64": 120.0, "BF16": 75.0}
MAX_REGRESSION_PCT = 5.0
TILING, COMFYUI, STREAMING = "diffusers enable_tiling()", "ComfyUI feathered tiled", "diffusers default streaming"
_NODES, _PACKAGE = "comfyui_nodes/causal_vae3d_nodes.py", "src/causal_vae3d"
_TIMED = (
    *(f"native/v3/ixapta_vae3d_v3_{end}" for end in ("abi.h", "kernels.cuh", "ops.cu", "torch_ext.inl")),
    "native/v3/CMakeLists.txt", f"{_PACKAGE}/diffusers_dropin.py", f"{_PACKAGE}/v3_wavefront_bridge.py",
)  # fmt: skip
_ARTIFACTS = ("LICENSE", "README.md", "setup.py", "pyproject.toml", _NODES, *_TIMED)
_LEDGER_SHA256 = "5351ba3a7751a8c59a16098b794d9c3c58c098db81f39930dcb8af89cf063757"
# The first 16 hex digits of the SHA-256 of each word the README may not contain.
_BLOCKED_WORDS = frozenset(
    "c857d09db23e6822 c70eca6b0f88f44d 7d3194f79e645c42 60965168ce762e94 053ea4804ef1bb33 57de4cf40144bdf7 "
    "5d72436256ada538 e12ce8285efc67c6 c9ad8f2cc1294afa 5a5110ebe1544b31 09cf980b5ff304ac add92b9cde2bdbf3 "
    "6f7ac1823da81d2e 920510199770f4d6 2352da7280f1decc de2d91dc0a258041 1b2501a20fe1bcd8".split()
)


class ReproMode(StrEnum):
    DRY_RUN_PLAN = "dry-run-plan"
    LOCAL_GPU = "local-gpu"
    MODAL_L4 = "modal-l4"


class ReleaseVerdict(StrEnum):
    PASS = "PASS"
    FAIL = "FAIL"


class PerfRegressionStatus(StrEnum):
    PASSED_TIER2_GPU = "PASSED_TIER2_GPU"
    FAILED_REGRESSION = "FAILED_REGRESSION"
    NOT_RUN_NO_GPU = "NOT_RUN_NO_GPU"


class GateFault(StrEnum):
    RATIO_MISMATCH = "RATIO_MISMATCH"
    BROKEN_LINK = "BROKEN_LINK"
    INVALID_CODE_BLOCK = "INVALID_CODE_BLOCK"
    FORBIDDEN_TOKEN = "FORBIDDEN_TOKEN"
    FOLD2X2_EXACTNESS_VIOLATION = "FOLD2X2_EXACTNESS_VIOLATION"
    SEAM_PSNR_VIOLATION = "SEAM_PSNR_VIOLATION"
    PERF_REGRESSION = "PERF_REGRESSION"
    MISSING_ARTIFACT = "MISSING_ARTIFACT"
    TAMPERED_RECEIPT = "TAMPERED_RECEIPT"


class Finding(NamedTuple):
    fault: GateFault
    detail: str


class GateReport(NamedTuple):
    verdict: ReleaseVerdict
    perf_status: PerfRegressionStatus
    findings: tuple[Finding, ...]
    fold2x2_max_abs_err: float
    seam_psnr_db: dict[str, float]


class Competitor(NamedTuple):
    """ms and peak_mb (allocated) are None when it ran out of memory. psnr_db is against an untiled decode."""

    name: str
    ms: float | None
    peak_mb: float | None
    psnr_db: float | None = None
    seam_ratio: float | None = None
    reserved_mb: float | None = None


class V3Run(NamedTuple):
    """sub_t is None where the record names none: the preset's own value applies."""

    preset: str
    strips: int
    ms: float
    peak_mb: float
    sub_t: int | None = None

    @property
    def name(self) -> str:
        return f"v3 {self.preset}, {self.strips} strip{'s' if self.strips > 1 else ''}"


class Workload(NamedTuple):
    id: str
    title: str
    latent: tuple[int, ...]
    video: tuple[int, ...]
    competitors: tuple[Competitor, ...]
    v3_runs: tuple[V3Run, ...]


class Ledger(NamedTuple):
    baseline_commit: str
    gpu: str
    environment: str
    workloads: tuple[Workload, ...]
    exactness: tuple[tuple[str, float], ...]


def _sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def l4_benchmark_ledger() -> Ledger:
    """L4 benchmark measurements of the real Wan 2.1 decoder (73,295,603 parameters, 146.59 MB in BF16)."""
    speed, balanced, low = "SPEED", "BALANCED", "ULTRA_LOW_VRAM_8GB"
    a = Workload(
        "A", "480p 81f", (1, 16, 21, 60, 104), (1, 3, 81, 480, 832),
        (Competitor(TILING, 25466.3, 1210.3, 34.08, 2.56), Competitor(COMFYUI, 23997.2, 1422.5, 34.54, 2.66),
         Competitor(STREAMING, 17074.8, 4735.1)),
        (V3Run(speed, 1, 6993.25, 4150.7), V3Run(balanced, 2, 8335.23, 2381.2), V3Run(low, 3, 8682.17, 1877.5)),
    )  # fmt: skip
    b = Workload(
        "B", "720p 81f", (1, 16, 21, 90, 160), (1, 3, 81, 720, 1280),
        (Competitor(TILING, 59432.0, 2286.9, 33.84, 2.56), Competitor(COMFYUI, 55933.5, 4339.7, 42.62, 2.05),
         Competitor(STREAMING, 39703.6, 10633.1)),
        (V3Run(speed, 1, 15582.67, 9370.6), V3Run(balanced, 3, 18504.76, 3908.4),
         V3Run(balanced, 4, 19845.87, 3234.8), V3Run(low, 6, 22777.86, 2077.7, 2)),
    )  # fmt: skip
    c1 = Workload(
        "C1", "720p 121f", (1, 16, 31, 90, 160), (1, 3, 121, 720, 1280),
        (Competitor(TILING, 89048.3, 3234.8), Competitor(STREAMING, 60384.8, 10850.9)),
        (V3Run(balanced, 4, 29665.94, 3493.0, 4),),
    )  # fmt: skip
    c2 = Workload(
        "C2", "1080p 81f", (1, 16, 21, 135, 240), (1, 3, 81, 1080, 1920),
        (Competitor(TILING, 139079.7, 8098.8, reserved_mb=11596.0), Competitor(STREAMING, None, None)),
        (V3Run(balanced, 6, 43728.80, 5091.6), V3Run(low, 9, 53015.12, 2511.9, 2)),
    )  # fmt: skip
    exactness = (
        ("fold2x2_fp64_max_abs_err", 4.97e-14), ("fp32_4_strips_vs_1_psnr_db", 127.65),
        ("fp32_4_strips_vs_1_max_abs_err", 7e-6), ("fp32_4_strips_vs_1_cosine", 1.0),
        ("fp32_vs_diffusers_untiled_psnr_db", 121.51), ("fp32_vs_diffusers_untiled_max_abs_err", 1.1e-5),
        ("bf16_3_strips_vs_1_psnr_db", 77.31), ("bf16_3_strips_vs_1_cosine", 0.99999961),
        ("register_spills", 0), ("memcheck_racecheck_initcheck_synccheck_errors", 0),
    )  # fmt: skip
    environment = "sm_89, CUDA 12.6.3 / 12.4, PyTorch 2.6.0+cu124, diffusers 0.43.0, AutoencoderKLWan BF16"
    return Ledger("198fbdb", "NVIDIA L4", environment, (a, b, c1, c2), exactness)


def compute_verified_ratios(ledger: Ledger) -> dict[str, float]:
    """Each competitor's time and memory over each run's, and the headline figures."""
    if _sha256(ledger) != _LEDGER_SHA256:
        raise ValueError("the ledger differs from the recorded measurements")
    ratios = {}
    for w in ledger.workloads:
        for run in (*w.competitors, *w.v3_runs):
            for rival in w.competitors:
                if run.ms and rival.ms:
                    ratios[f"{w.id}/{run.name}/speedup/{rival.name}"] = rival.ms / run.ms
                    ratios[f"{w.id}/{run.name}/vram/{rival.name}"] = rival.peak_mb / run.peak_mb
    a, *_, c2 = ledger.workloads
    speedups = [ratios[f"{w.id}/{run.name}/speedup/{TILING}"] for w in ledger.workloads for run in w.v3_runs]
    return ratios | {
        "headline/speedup_min": min(speedups),
        "headline/speedup_max": max(speedups),
        "headline/vram_1080p": ratios[f"C2/{c2.v3_runs[-1].name}/vram/{TILING}"],
        "headline/vram_1080p_gb": c2.v3_runs[-1].peak_mb / 1000,
        "headline/bf16_psnr_gain_db": dict(ledger.exactness)["bf16_3_strips_vs_1_psnr_db"] - a.competitors[0].psnr_db,
    }


def _syntax_error(source):
    with ThreadPoolExecutor(1) as pool:
        return pool.submit(ast.parse, source).exception()


def _near(text, value, tolerance):
    number = text.replace(",", "").removesuffix("x")
    return re.fullmatch(r"\d+(\.\d+)?", number) is not None and abs(float(number) - value) <= tolerance + 1e-9


def _verify_table(text, ledger, ratios):
    """Every measurement has exactly one table row."""
    rows = [[cell.strip(" `") for cell in line.strip("| ").split("|")] for line in re.findall(r"^\|.*\|$", text, re.M)]
    for w in ledger.workloads:
        for run in (*w.competitors, *w.v3_runs):
            found = [row[2:] for row in rows if row[:2] == [w.title, run.name]]
            good = [row == ["out of memory", "-", "-", "-"] for row in found]
            if run.ms:
                want = [(ratios[f"{w.id}/{run.name}/{kind}/{TILING}"], 0.02) for kind in ("speedup", "vram")]
                want = [(run.ms, 0.5), (run.peak_mb, 0.5), *want]
                good = [len(row) == 4 and all(_near(c, *pair) for c, pair in zip(row, want)) for row in found]
            if good != [1]:
                yield Finding(GateFault.RATIO_MISMATCH, f"table row {w.id}, {run.name}: {found}")


def _verify_prose(text, ledger, ratios):
    """Outside the table only headline ratios may appear, and all of them must."""
    low, high, vram, gigabytes, gain = (value for key, value in ratios.items() if key.startswith("headline/"))
    levels = [value for key, value in ledger.exactness if key.endswith("psnr_db")]
    levels += [c.psnr_db for w in ledger.workloads for c in w.competitors if c.psnr_db]
    claims = (
        (r"(?<![\w.])(\d+(?:\.\d+)?)x\b", 0.02, [low, high, vram], [low, high, vram]),
        (r"\+(\d+(?:\.\d+)?) dB", 0.2, [gain], [gain]),
        (r"(?<![\w.+])(\d+(?:\.\d+)?) dB", 0.2, levels, []),
        (r"(\d+\.\d+) GB", 0.01, [gigabytes], [gigabytes]),
    )
    for pattern, tolerance, allowed, needed in claims:
        published = re.findall(pattern, text)
        wrong = [number for number in published if not any(_near(number, value, tolerance) for value in allowed)]
        absent = [value for value in needed if not any(_near(number, value, tolerance) for number in published)]
        for figure in wrong + absent:
            yield Finding(GateFault.RATIO_MISMATCH, f"headline figure {figure} does not match")


def verify_readme_consistency(readme_text: str, repo_root: Path, ledger: Ledger) -> tuple[Finding, ...]:
    """Check figures, Python blocks, local links and wording. No findings means consistent."""
    root, ratios = Path(repo_root).resolve(), compute_verified_ratios(ledger)
    blocks = re.findall(r"^```(\w*)[^\n]*\n(.*?)^```$", readme_text, re.M | re.S)
    text = re.sub(r"^```.*?^```$", "", readme_text, flags=re.M | re.S)
    findings = [*_verify_table(text, ledger, ratios)]
    findings += _verify_prose(re.sub(r"^\|.*\|$", "", text, flags=re.M), ledger, ratios)

    python = [code for language, code in blocks if language in ("python", "py")]
    problems = [str(error) for code in python if (error := _syntax_error(code))]
    if not python:
        problems.append("no Python block")
    if "```" in text:
        problems.append("a code fence is not closed")
    findings += [Finding(GateFault.INVALID_CODE_BLOCK, problem) for problem in problems]

    for target in re.findall(r"\]\(\s*([^)\s]+)|^\[[^\]]+\]:\s*(\S+)", text, re.M):
        link = "".join(target).split("#")[0]
        path = (root / link).resolve()
        if not link.startswith(("https://", "http://")) and not (path.exists() and path.is_relative_to(root)):
            findings.append(Finding(GateFault.BROKEN_LINK, link))

    paths, flags = r"(?<![\w.:/<~])~?/[A-Za-z][\w.-]*", r"(?<![\w-])-[O](?:[0-3sgz]|fast)\b|opt(?:imize|-level)=\d"
    findings += [Finding(GateFault.FORBIDDEN_TOKEN, found) for found in re.findall(f"{paths}|{flags}", readme_text)]
    words = set(re.findall(r"[a-z0-9]+", readme_text.lower()))
    for word in sorted(words | {word.rstrip("0123456789") for word in words}):
        if hashlib.sha256(word.encode()).hexdigest()[:16] in _BLOCKED_WORDS:
            findings.append(Finding(GateFault.FORBIDDEN_TOKEN, "a blocked name"))
    return tuple(findings)


def _verify_packaging(root):
    absent = [name for name in _ARTIFACTS if not ((root / name).is_file() and (root / name).stat().st_size)]
    for name in absent:
        yield Finding(GateFault.MISSING_ARTIFACT, name)
    source = "" if _NODES in absent else (root / _NODES).read_text("utf-8")
    body = [] if _syntax_error(source) else ast.parse(source).body
    classes = {node.name for node in body if isinstance(node, ast.ClassDef)}
    maps = [n.value for n in body if isinstance(n, ast.Assign) and ast.unparse(n.targets[0]) == "NODE_CLASS_MAPPINGS"]
    mapped = {node.id for value in maps for node in ast.walk(value) if isinstance(node, ast.Name)}
    for name in ("IxiVAEDecodeWavefront", "IxiVAEDecodeWavefrontConfig"):
        if name not in classes & mapped:
            yield Finding(GateFault.MISSING_ARTIFACT, f"NODE_CLASS_MAPPINGS lacks {name}")


def _conv(x, w, rows=1):
    """[T, H, W, C] with [Co, Ci, k, k], after one zero column and `rows` zero rows on each side."""
    x, k = np.pad(x, ((0, 0), (rows, rows), (1, 1), (0, 0))), w.shape[-1]
    h, width = x.shape[1] - k + 1, x.shape[2] - k + 1
    return sum(x[:, i : i + h, j : j + width] @ w[:, :, i, j].T for i, j in np.ndindex(k, k))


def _upsample(x, w, y0, h_out, rows=1):
    folded = _conv(x, fold_nearest2x_conv3x3_to_2x2_np(w), rows)
    return unshuffle2x2_crop_bias_np(folded, np.full(len(w), 0.1), out_y0=y0, h_out=h_out)


def _silu(x):
    return x / (1 + np.exp(-x))


def _decode_rms(z, plans, weights, q):
    """Each strip on its own, with the halo rows of its plan: three upsamplings, each before six convolutions."""
    strips = []
    for p in plans:
        x = z[:, p.a8 : p.b8]
        crops = (p.up0_out_y0, p.b4 - p.a4), (p.up1_first_out_y0, p.b2 - p.a2), (p.up2_out_y0, p.b1 - p.a1)
        for crop, (first, *rest) in zip(crops, weights):
            x = q(_upsample(x, first, *crop))
            for w in rest:
                x = q(_conv(q(_silu(x / np.sqrt((x * x).mean(-1, keepdims=True) + 1e-12))), w))
        strips.append(x[:, p.final_crop_y0 :][:, : p.final_out_h])
    return np.concatenate(strips, 1)


def _decode_group(z, plans, weights, q):
    """All strips in step: two-pass GroupNorm over them, then convolutions that read a row of each neighbour."""
    cuts, x, affine = [0, *((p.final_dst_y0 + p.final_out_h) // 8 for p in plans)], z, np.linspace(0.5, 1.5, 4)
    for first, *rest in weights:
        x = np.pad(x, ((0, 0), (1, 1), (0, 0), (0, 0)))
        strips = [q(_upsample(x[:, a : b + 2], first, 0, 2 * (b - a), 0)) for a, b in pairwise(cuts)]
        cuts = [2 * cut for cut in cuts]
        for w in rest:
            strips = [q(_silu(s)) for s in streaming_groupnorm_two_pass_np(strips, affine, affine - 1, num_groups=2)]
            x = np.pad(np.concatenate(strips, 1), ((0, 0), (1, 1), (0, 0), (0, 0)))
            strips = [q(_conv(x[:, a : b + 2], w, 0)) for a, b in pairwise(cuts)]
        x = np.concatenate(strips, 1)
    return x


def measure_fold2x2_error() -> float:
    """Largest difference between the folded convolution and a plain upsample and convolution."""
    rng, errors = np.random.default_rng(0), []
    for h, w in ((7, 9), (16, 10)):
        x, weight = rng.normal(size=(2, h, w, 5)), rng.normal(size=(3, 5, 3, 3))
        plain = _conv(x.repeat(2, 1).repeat(2, 2), weight) + 0.1
        errors += [abs(_upsample(x, weight, y0, 2 * h - 2) - plain[:, y0:][:, : 2 * h - 2]).max() for y0 in (0, 1, 2)]
    return float(np.max(errors))


def measure_seam_psnr() -> dict[str, float]:
    """Worst PSNR of 2, 3 and 5 strips against 1, for small decoders built on the v3 reference functions."""
    rng = np.random.default_rng(1)
    z, weights = rng.normal(size=(2, 15, 3, 4)), rng.normal(size=(3, 7, 4, 4, 3, 3)) / 3
    rounders, result = {"FP64": np.asarray, "BF16": lambda x: to_bf16(x).astype(np.float64)}, {}
    for family, decode in zip(V3NormFamily, (_decode_rms, _decode_group), strict=True):
        for dtype, q in rounders.items():
            one, *many = (decode(q(z), compute_strip_plan_v3(15, n), q(weights), q) for n in (1, 2, 3, 5))
            mse = np.max([((video - one) ** 2).mean() for video in many])
            result[f"{family}/{dtype}"] = float(10 * np.log10(np.ptp(one) ** 2 / np.maximum(mse, 1e-40)))
    return result


def seal_receipt(body: dict, repo_root: Path) -> dict:
    """Add digests of the timed sources and of the receipt. They reveal edits but are no signature."""
    files = [Path(repo_root) / name for name in _TIMED]
    sources = [hashlib.sha256(path.read_bytes()).hexdigest() for path in files if path.is_file()]
    body = {key: value for key, value in body.items() if key != "receipt_sha256"} | {"source_sha256": _sha256(sources)}
    return body | {"receipt_sha256": _sha256(body)}


def _verify_receipt(receipt, root, ledger, max_regression_pct):
    baseline = {f"{w.id}/{run.name}": run.ms for w in ledger.workloads for run in w.v3_runs}
    receipt = receipt if isinstance(receipt, dict) else {}
    timings = receipt.get("timings_ms")
    timings = timings if isinstance(timings, dict) else {}
    if receipt != seal_receipt(receipt, root):
        yield Finding(GateFault.TAMPERED_RECEIPT, "the digests do not match")
    if (receipt.get("status"), receipt.get("gpu")) != ("MEASURED", ledger.gpu):
        yield Finding(GateFault.TAMPERED_RECEIPT, f"not a complete measurement on {ledger.gpu}")
    if timings.keys() != baseline.keys():
        yield Finding(GateFault.TAMPERED_RECEIPT, "timings_ms does not hold exactly the recorded runs")
    for name in sorted(timings.keys() & baseline.keys()):
        ms, limit = timings[name], baseline[name] * (1 + max_regression_pct / 100)
        if not (type(ms) in (int, float) and 0 < ms < math.inf):
            yield Finding(GateFault.TAMPERED_RECEIPT, f"{name}: impossible time {ms!r}")
        elif ms > limit:
            yield Finding(GateFault.PERF_REGRESSION, f"{name}: {ms} ms is over {limit:.2f} ms")


def run_package_regression_gate(
    repo_root: Path, *, tier2_gpu_receipt: dict | None = None, max_regression_pct: float = MAX_REGRESSION_PCT
) -> GateReport:
    """Run every offline check. GPU speed counts as checked only with a receipt from a live L4 run."""
    if not 0 <= max_regression_pct <= MAX_REGRESSION_PCT:
        raise ValueError(f"max_regression_pct must be from 0 to {MAX_REGRESSION_PCT}, got {max_regression_pct}")
    root, ledger = Path(repo_root), l4_benchmark_ledger()
    findings, readme = [*_verify_packaging(root)], root / "README.md"
    if readme.is_file():
        findings += verify_readme_consistency(readme.read_text("utf-8"), root, ledger)
    error, psnr = measure_fold2x2_error(), measure_seam_psnr()
    if not error <= FOLD2X2_LIMIT:
        findings.append(Finding(GateFault.FOLD2X2_EXACTNESS_VIOLATION, f"{error} is over {FOLD2X2_LIMIT}"))
    for name, value in psnr.items():
        if not value >= SEAM_PSNR_FLOOR_DB[name.split("/")[1]]:
            findings.append(Finding(GateFault.SEAM_PSNR_VIOLATION, f"{name}: {value:.2f} dB"))
    perf = PerfRegressionStatus.NOT_RUN_NO_GPU
    if tier2_gpu_receipt is not None:
        problems = [*_verify_receipt(tier2_gpu_receipt, root, ledger, max_regression_pct)]
        findings += problems
        perf = PerfRegressionStatus.FAILED_REGRESSION if problems else PerfRegressionStatus.PASSED_TIER2_GPU
    verdict = ReleaseVerdict.FAIL if findings else ReleaseVerdict.PASS
    return GateReport(verdict, perf, tuple(findings), error, psnr)
