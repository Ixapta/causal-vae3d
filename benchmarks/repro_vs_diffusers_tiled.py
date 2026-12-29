"""Benchmark the strip decoder against the diffusers decoders on the recorded workloads."""

import argparse
import json
import math
import statistics
import subprocess
import sys
from dataclasses import replace
from importlib import import_module
from importlib.util import find_spec
from pathlib import Path

from causal_vae3d import release_gate as gate
from causal_vae3d.diffusers_dropin import IxiCausalVAE3DDecoder

ROOT = Path(__file__).resolve().parents[1]
MODEL = "Wan-AI/Wan2.1-T2V-1.3B-Diffusers"
REPEATS = 3


def build_plan():
    """What a live run would do. Holds no measurement."""
    ledger = gate.l4_benchmark_ledger()
    return {
        "status": "PLAN_ONLY_NOT_EXECUTED",
        "model": MODEL,
        "baseline_commit": ledger.baseline_commit,
        "competitors": [gate.TILING, gate.COMFYUI, gate.STREAMING],
        "workloads": [
            {"id": w.id, "title": w.title, "latent": w.latent, "video": w.video, "runs": [r.name for r in w.v3_runs]}
            for w in ledger.workloads
        ],
        "gates": {
            "fold2x2_max_abs_err": gate.FOLD2X2_LIMIT,
            "seam_psnr_db_min": gate.SEAM_PSNR_FLOOR_DB,
            "max_regression_pct": gate.MAX_REGRESSION_PCT,
        },
    }


def _measure(torch, decode, z):
    """The video on the host, the median time in ms after one warm-up, and the peak allocation in MB."""
    times = []
    for _ in range(1 + REPEATS):
        video = None  # frees the last one
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        start, end = (torch.cuda.Event(enable_timing=True) for _ in "12")
        with torch.no_grad():
            start.record()
            video = decode(z)
            end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return video.cpu(), statistics.median(times[1:]), torch.cuda.max_memory_allocated() / 1e6


def _psnr(video, reference):
    channels = zip(video[0], reference[0], strict=True)
    mse = statistics.fmean(float((a.float() - b.float()).square().mean()) for a, b in channels)
    return 10 * math.log10(4 / max(mse, 1e-40))


def _run_local_gpu():
    """A BF16 report, which verify_package_regression.py accepts as its receipt."""
    torch, ledger = import_module("torch"), gate.l4_benchmark_ledger()
    source = import_module("diffusers").AutoencoderKLWan
    vae = source.from_pretrained(MODEL, subfolder="vae", torch_dtype=torch.bfloat16).to("cuda")
    timings, rivals, memory, parity = {}, {}, {}, {}

    def run(times, name, decode, z, reference):
        video, times[name], memory[name] = _measure(torch, decode, z)
        if reference is not None:
            parity[name] = _psnr(video, reference)
        return video

    for w in ledger.workloads:
        z = torch.randn(w.latent, generator=torch.Generator().manual_seed(0)).to("cuda", torch.bfloat16)
        fits, reference = {c.name for c in w.competitors if c.ms}, None
        if gate.STREAMING in fits:  # untiled, so the reference for tiling
            vae.disable_tiling()
            reference = run(rivals, f"{w.id}/{gate.STREAMING}", lambda z: vae.decode(z).sample, z, None)
        vae.enable_tiling()
        run(rivals, f"{w.id}/{gate.TILING}", lambda z: vae.decode(z).sample, z, reference)
        reference = None
        for v3 in w.v3_runs:
            decoder = IxiCausalVAE3DDecoder(vae, preset=v3.preset, backend="CUDA_V3")
            config = decoder.plan(z.shape)
            config = replace(config, num_strips=v3.strips, sub_t=v3.sub_t or config.sub_t)
            video = run(timings, f"{w.id}/{v3.name}", lambda z: decoder.decode(z, config=config), z, reference)
            reference = video if v3.strips == 1 else reference
    seams = min(value for name, value in parity.items() if name in timings)
    report = {
        "status": "MEASURED" if seams >= gate.SEAM_PSNR_FLOOR_DB["BF16"] else "SEAM_PSNR_VIOLATION",
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "timings_ms": timings,
        "competitors_ms": rivals,
        "not_run": [f"{gate.COMFYUI}: needs a ComfyUI install"],
        "peak_alloc_mb": memory,
        "psnr_db": parity,
    }
    return gate.seal_receipt(report, ROOT)


def _run_modal_l4():
    """Build this checkout on Modal and run the local-gpu mode there."""
    modal, app_dir = import_module("modal"), "/ixapta"
    packages = ("torch==2.6.0", "diffusers==0.43.0", "transformers", "accelerate", "numpy>=2", "setuptools>=77")
    image = (
        modal.Image.from_registry("nvidia/cuda:12.8.1-devel-ubuntu22.04", add_python="3.12")
        .pip_install(*packages)
        .add_local_dir(ROOT, app_dir, copy=True, ignore=[".git", ".venv"])
        .workdir(app_dir)
        .run_commands("IXAPTA_VAE3D_BUILD_MODE=CUDA_V3_TORCH_EXT python -m pip install --no-build-isolation .")
    )
    app = modal.App("ixapta-vae3d-repro")

    def remote():
        argv = [sys.executable, "benchmarks/repro_vs_diffusers_tiled.py", "--mode", "local-gpu"]
        return subprocess.run(argv, cwd=app_dir, stdout=subprocess.PIPE, text=True).stdout

    function = app.function(image=image, gpu="L4", timeout=3600, serialized=True)(remote)
    with app.run():
        return json.loads(function.remote())


def _missing(mode):
    needed = ("modal",) if mode is gate.ReproMode.MODAL_L4 else ("torch", "diffusers", "ixapta_vae3d_v3")
    absent = [name for name in needed if not find_spec(name)]
    if not absent and "torch" in needed and not import_module("torch").cuda.is_available():
        return ["a CUDA GPU"]
    return absent


def run_repro_cli(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", required=True, choices=[*map(str, gate.ReproMode)])
    mode = gate.ReproMode(parser.parse_args(argv).mode)
    if mode is gate.ReproMode.DRY_RUN_PLAN:
        report = build_plan()
    elif absent := _missing(mode):
        print(f"{mode} needs {', '.join(absent)}. See the build steps in README.md.", file=sys.stderr)
        return 2
    else:
        report = _run_local_gpu() if mode is gate.ReproMode.LOCAL_GPU else _run_modal_l4()
    print(json.dumps(report, sort_keys=True, indent=1))
    return int(report["status"] == "SEAM_PSNR_VIOLATION")


if __name__ == "__main__":
    sys.exit(run_repro_cli())
