import json
import shutil
import subprocess
import sys
from dataclasses import replace
from importlib import util
from itertools import pairwise
from pathlib import Path
from pickle import dumps
from types import SimpleNamespace as NS

import numpy as np
import pytest

from causal_vae3d import diffusers_dropin as dd

ROOT = Path(__file__).parents[1]
GPU, HOST = dd.TensorResidency
STUBS = {
    "setuptools/__init__.py": "def Extension(*a, **k): return a, k\nsetup = lambda **k: print(k)",
    "setuptools/command/build_ext.py": "build_ext = object",
    "torch/utils/cpp_extension.py": "from setuptools import Extension as CUDAExtension\nBuildExtension = object",
}


def duck_vae(kind, *widths):
    """A VAE of plain arrays. kind is rms or a GroupNorm pad_mode."""
    rng, rms = np.random.default_rng(7), kind == "rms"

    def conv(c_in, c_out, *kernel):
        weight = rng.normal(size=(c_out, c_in, *kernel)) / (c_in * np.prod(kernel)) ** 0.5
        inner = NS(weight=weight, bias=rng.normal(size=c_out) / 9)
        return inner if rms else NS(conv=inner, pad_mode=kind)

    def norm(c):
        if rms:
            return NS(gamma=rng.normal(size=(c, 1, 1, 1)))
        layer = NS(num_groups=4, eps=1e-6, weight=rng.normal(size=c), bias=rng.normal(size=c))
        scale, shift = (conv(4, c, 1, 1, 1) for _ in "12")
        return layer if kind == "replicate" else NS(norm_layer=layer, conv_y=scale, conv_b=shift)

    def block(c, c_out, doubled):
        up = NS(conv=conv(c, c_out, 1, 3, 3), compress_time=doubled)
        if rms:
            up = NS(resample=[conv(c, c_out, 3, 3)], time_conv=conv(c, 2 * c, 3, 1, 1) if doubled else None)
        resnet = NS(norm1=norm(c), conv1=conv(c, 8, 3, 3, 3), norm2=norm(8), conv2=conv(8, c, 3, 3, 3))
        return NS(resnets=[resnet], upsamplers=[up])

    blocks, c = [block(*pair, i > 0) for i, pair in enumerate(pairwise(widths))], widths[-1]
    decoder = NS(up_blocks=blocks, conv_in=conv(4, widths[0], 3, 3, 3), norm_out=norm(c), conv_out=conv(c, 3, 3, 3, 3))
    return NS(decoder=decoder, decode=lambda z: z)


def run(tmp_path, mode, *args):
    env = {"PYTHONPATH": f"{tmp_path}:{ROOT / 'src'}", "PATH": str(tmp_path), "IXAPTA_VAE3D_BUILD_MODE": mode}
    done = subprocess.run([sys.executable, "-B", *args], cwd=ROOT, env=env, capture_output=True, text=True)
    return done.stdout + done.stderr


def test_schedules():
    strips = {"SPEED": (1, 1, 6), "BALANCED": (2, 3, 6), "ULTRA_LOW_VRAM_8GB": (3, 6, 9)}
    for preset, counts in strips.items():
        for h_lat, count in zip((60, 90, 135), counts):
            config = dd.resolve_preset_schedule(preset, h_lat=h_lat, w_lat=160, t_lat=21)
            sub_t, trunk = 2 if preset[0] == "U" and h_lat > 60 else 4, GPU if preset == "SPEED" else HOST
            assert [*vars(config).values()][1:5] == [count, sub_t, trunk, HOST if count == 9 else GPU]
    with pytest.raises(ValueError, match="num_strips"):
        dd.validate_decode_config(replace(config, num_strips=0))


# The means were recorded once the decoder matched causal_decode_oracle.
@pytest.mark.parametrize("kind, widths, mean", [
    ("rms", (384, 192, 96, 96), 0.537549311),
    ("rms", (1024, 512, 256, 256), 0.348074041),
    ("replicate", (64, 64, 32, 16), 0.205789212),
    ("first", (64, 64, 32, 16), 0.545472965),
])  # fmt: skip
def test_patched_decode(tmp_path, monkeypatch, kind, widths, mean):
    torch = NS(cuda=NS(is_available=lambda: True), nn=NS(functional=0), float32=32)
    monkeypatch.setattr(dd, "find_spec", bool)  # as on a CUDA host
    monkeypatch.setattr(dd, "import_module", lambda name: torch)
    vae, z = duck_vae(kind, *widths), np.random.default_rng(3).normal(size=(1, 4, 3, 3, 1))
    before, original, handle = dumps(vae.decoder), vae.decode, dd.patch_causal_vae3d_decoder(vae)
    with pytest.raises(dd.VAEPatchError, match="already"):
        dd.patch_causal_vae3d_decoder(vae)
    whole, decoder = vae.decode(z).sample, handle.decoder
    for strips, sub_t in ((1, 3), (3, 1)):
        (video,) = decoder.decode(z, config=replace(decoder.plan(z.shape), num_strips=strips, sub_t=sub_t))
        assert video.shape == (3, 9, 24, 8) and abs(video - whole).max() <= 1e-12
    decoder.backend = "CUDA_V3"
    assert decoder._arithmetic(z).dtype == 32
    assert [dd.unpatch_causal_vae3d_decoder(handle) for _ in "12"] == ["UNPATCHED"] * 2
    assert vae.decode is original and dumps(vae.decoder) == before
    found, got = dd.detect_vae_architecture(vae), abs(whole).mean()
    (tmp_path / "witness.json").write_text(json.dumps([found, got, decoder.weight_sha256]))
    assert found.startswith("WAN" if kind == "rms" else "GROUPNORM") and got == pytest.approx(mean, abs=1e-9)


def test_nodes(tmp_path):
    shutil.copytree(ROOT / "comfyui_nodes", tmp_path / "comfyui_nodes")
    code = "import sys; sys.modules.update(torch=None, diffusers=None, comfy=None); import comfyui_nodes as c; "
    names = run(tmp_path, "", "-c", code + "print(*c.NODE_CLASS_MAPPINGS, *c.NODE_DISPLAY_NAME_MAPPINGS)")
    assert names.split() == ["IxiVAEDecodeWavefront", "IxiVAEDecodeWavefrontConfig"] * 2
    for root in (tmp_path, ROOT):  # ROOT last: its nodes run below
        spec = util.spec_from_file_location("nodes", root / "comfyui_nodes/causal_vae3d_nodes.py")
        nodes = util.module_from_spec(spec)
        spec.loader.exec_module(nodes)
    vae, z = duck_vae("rms", 16, 16, 16, 8), np.random.default_rng(3).normal(size=(2, 4, 2, 3, 2))
    before, decoder = dumps(vae.decoder), dd.IxiCausalVAE3DDecoder(vae)
    video = decoder(z, return_mode="TENSOR")
    assert np.array_equal(decoder(z, return_dict=False)[0], video)
    node = nodes.IxiVAEDecodeWavefrontConfig()
    for preset in node.INPUT_TYPES()["required"]["preset"][0]:
        (config,) = node.build_config(preset, 2, 1, "FROM_PRESET", str(HOST), "AUTO_DETECT")
        assert config[0] is dd.WavefrontPreset(preset)
        for options in ({"preset": preset}, {"wavefront_config": config}):
            (images,) = nodes.IxiVAEDecodeWavefront().decode({"samples": z}, NS(first_stage_model=vae), **options)
            assert images.shape == (10, 24, 16, 3) and 0 <= images.min() < images.max() <= 1
            assert abs(images[7] - (video[1, :, 2].transpose(1, 2, 0) + 1) / 2).max() <= 1e-12
    assert dumps(vae.decoder) == before and vae.decode(z) is z


def test_setup_modes(tmp_path):
    for name, text in STUBS.items():
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(text)
    plain = run(tmp_path, "PYTHON_ONLY", "setup.py")
    assert "'v3/*'" in plain and "['LICENSE']" in plain and "ext_modules" not in plain
    modes = {"CUDA_V3_CMAKE": "=86;89;90;120", "CUDA_V3_TORCH_EXT": "-DIXAPTA_VAE3D_V3_TORCH_EXT"}
    for mode in modes:
        assert f"{mode} needs nvcc" in run(tmp_path, mode, "setup.py")
    for tool in ("nvcc", "cmake"):
        (tmp_path / tool).touch(0o755)
    for mode, flag in modes.items():
        built = run(tmp_path, mode, "setup.py")
        assert flag in built and "LEVEL=3" in built.upper()
