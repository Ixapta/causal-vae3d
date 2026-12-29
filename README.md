<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/ixapta-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/ixapta-logo-light.svg">
    <img alt="Ixapta" src="assets/ixapta-logo-light.svg" width="96">
  </picture>
</p>

# causal-vae3d

A decoder for causal 3D video VAEs that works in horizontal strips and leaves no seams. Tiled decoding blends
overlapping tiles. Here each strip also computes the halo rows its convolutions need, so the strips join exactly.

On an NVIDIA L4, decoding with the Wan 2.1 VAE:

- **2.61x to 3.81x faster** than diffusers `enable_tiling()`, depending on resolution and preset.
- **1080p, 81 frames in 2.51 GB** of peak allocated VRAM, 3.22x less than `enable_tiling()`. That should fit 8 GB
  cards such as the RTX 4060.
- **No seams.** In BF16, 3 strips match 1 strip at 77.31 dB PSNR, +43.2 dB over `enable_tiling()` (34.08 dB against an
  untiled decode). In FP32, 4 strips match 1 strip at 127.65 dB, and the decoder matches untiled diffusers at 121.51 dB.

## Benchmarks

NVIDIA L4 (sm_89), PyTorch 2.6.0+cu124, diffusers 0.43.0, `AutoencoderKLWan` in BF16. Memory is the peak allocated by
PyTorch. The last two columns divide the `enable_tiling()` figure by the row's own, so higher is better.

| Workload | Decoder | Time (ms) | Peak VRAM (MB) | Speedup | VRAM ratio |
|---|---|---:|---:|---:|---:|
| 480p 81f | diffusers enable_tiling() | 25,466 | 1,210 | 1.00x | 1.00x |
| 480p 81f | ComfyUI feathered tiled | 23,997 | 1,423 | 1.06x | 0.85x |
| 480p 81f | diffusers default streaming | 17,075 | 4,735 | 1.49x | 0.26x |
| 480p 81f | v3 SPEED, 1 strip | 6,993 | 4,151 | 3.64x | 0.29x |
| 480p 81f | v3 BALANCED, 2 strips | 8,335 | 2,381 | 3.06x | 0.51x |
| 480p 81f | v3 ULTRA_LOW_VRAM_8GB, 3 strips | 8,682 | 1,878 | 2.93x | 0.64x |
| 720p 81f | diffusers enable_tiling() | 59,432 | 2,287 | 1.00x | 1.00x |
| 720p 81f | ComfyUI feathered tiled | 55,934 | 4,340 | 1.06x | 0.53x |
| 720p 81f | diffusers default streaming | 39,704 | 10,633 | 1.50x | 0.22x |
| 720p 81f | v3 SPEED, 1 strip | 15,583 | 9,371 | 3.81x | 0.24x |
| 720p 81f | v3 BALANCED, 3 strips | 18,505 | 3,908 | 3.21x | 0.59x |
| 720p 81f | v3 BALANCED, 4 strips | 19,846 | 3,235 | 2.99x | 0.71x |
| 720p 81f | v3 ULTRA_LOW_VRAM_8GB, 6 strips | 22,778 | 2,078 | 2.61x | 1.10x |
| 720p 121f | diffusers enable_tiling() | 89,048 | 3,235 | 1.00x | 1.00x |
| 720p 121f | diffusers default streaming | 60,385 | 10,851 | 1.47x | 0.30x |
| 720p 121f | v3 BALANCED, 4 strips | 29,666 | 3,493 | 3.00x | 0.93x |
| 1080p 81f | diffusers enable_tiling() | 139,080 | 8,099 | 1.00x | 1.00x |
| 1080p 81f | diffusers default streaming | out of memory | - | - | - |
| 1080p 81f | v3 BALANCED, 6 strips | 43,729 | 5,092 | 3.18x | 1.59x |
| 1080p 81f | v3 ULTRA_LOW_VRAM_8GB, 9 strips | 53,015 | 2,512 | 2.62x | 3.22x |

## Install

From a clone of this repo, with Python 3.12 or newer. GPU decoding needs the torch extension, which needs PyTorch and
CUDA toolkit 12.4 or newer with `nvcc`. `sm_120` is enabled automatically on CUDA 12.8+, and `TORCH_CUDA_ARCH_LIST` or
`IXAPTA_VAE3D_CUDA_ARCHES` overrides the target list:

```bash
pip install torch setuptools wheel
IXAPTA_VAE3D_BUILD_MODE=CUDA_V3_TORCH_EXT pip install --no-build-isolation .
```

A plain `pip install .` skips the extension. The decoder then warns and runs a slow NumPy reference.

[native/v3](native/v3/CMakeLists.txt) also builds as a plain C library, without PyTorch:

```bash
cmake -S native/v3 -B build/v3 -DCMAKE_BUILD_TYPE=Release
cmake --build build/v3
```

[setup.py](setup.py) does the same with `IXAPTA_VAE3D_BUILD_MODE=CUDA_V3_CMAKE`.

## Diffusers

```python
import torch
from diffusers import WanPipeline
from causal_vae3d.diffusers_dropin import patch_causal_vae3d_decoder

pipe = WanPipeline.from_pretrained("Wan-AI/Wan2.1-T2V-1.3B-Diffusers", torch_dtype=torch.bfloat16).to("cuda")
patch_causal_vae3d_decoder(pipe.vae, preset="ULTRA_LOW_VRAM_8GB")
frames = pipe("a red fox in the snow", height=480, width=832, num_frames=81).frames[0]
```

The patch replaces `decode` on that one VAE. `unpatch_causal_vae3d_decoder` restores it. To leave the VAE alone,
call `IxiCausalVAE3DDecoder(vae).decode(latents)` from the same module.

The decoder reads the VAE's structure: RMSNorm (Wan 2.1 and 2.2), or GroupNorm, which takes two passes so that every
strip uses the statistics of the whole video (HunyuanVideo, CogVideoX).

## ComfyUI

Install the package into ComfyUI's Python, then copy [comfyui_nodes](comfyui_nodes/causal_vae3d_nodes.py) into
`ComfyUI/custom_nodes`, or use the all-in-one ComfyUI package at
[Ixapta/ComfyUI-Ixapta](https://github.com/Ixapta/ComfyUI-Ixapta). There are two nodes:

- `IxiVAEDecodeWavefront` ("Wavefront VAE Decode") takes a latent and a VAE, and returns images.
- `IxiVAEDecodeWavefrontConfig` ("Wavefront Decode Config") optionally overrides the preset's strips, latent frames per
  step, and where the data is kept.

The presets are `SPEED` (fastest, most memory), `BALANCED` (the default) and `ULTRA_LOW_VRAM_8GB` (for 8 GB cards).

## Reproduce

```bash
python benchmarks/repro_vs_diffusers_tiled.py --mode dry-run-plan
python benchmarks/repro_vs_diffusers_tiled.py --mode local-gpu > receipt.json
python benchmarks/verify_package_regression.py --tier2-receipt receipt.json
```

- The first script prints the plan, or measures on your GPU or a Modal L4 (`modal-l4`). It does not run the ComfyUI
  baseline.
- The second checks the package files, this README's figures, and offline exactness. Without a receipt it reports GPU
  speed as `NOT_RUN_NO_GPU`. A receipt must come from an L4 and be within 5% of the times above.

## Caveats

- The GPU figures are from the Wan 2.1 VAE (96 to 384 channels) on a Modal L4. The kernels have since gained 96 to 1024
  channels, a low-register unshuffle for 192 channels, and two-pass GroupNorm, for Wan 2.2, HunyuanVideo and CogVideoX.
  Those models have no GPU timings yet, and the current code needs a new GPU run.
- The Python decoder and the ComfyUI nodes in this repo have only been tested offline, against the NumPy reference.
- The 1080p low-memory result was measured on an L4, not on an 8 GB card. It moves finished strips to pinned host RAM.
- At 480p, and in most 720p runs, `enable_tiling()` uses less memory.
- BF16 is not bit-exact across strip counts: cuDNN rounds 0.4% of pixels differently, by 1 ULP (cosine 0.99999961).

## License

[MIT](LICENSE)
