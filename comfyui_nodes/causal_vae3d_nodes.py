"""ComfyUI nodes that decode video latents in strips."""

import weakref
from collections import OrderedDict
from dataclasses import replace
from threading import RLock

from causal_vae3d import diffusers_dropin as dropin

FROM_PRESET = "FROM_PRESET"
PRESET = ([*map(str, dropin.WavefrontPreset)], {"default": "BALANCED"})
_MAX_DECODER_CACHE = 4
_DECODER_CACHE: OrderedDict[tuple[int, str], tuple[weakref.ref | None, dropin.IxiCausalVAE3DDecoder]] = OrderedDict()
_CACHE_LOCK = RLock()


def clear_decoder_cache():
    with _CACHE_LOCK:
        _DECODER_CACHE.clear()


def get_cached_decoder(vae, preset):
    key = id(vae), str(dropin.WavefrontPreset(preset))

    def _evict(dead):
        with _CACHE_LOCK:
            if key in _DECODER_CACHE and _DECODER_CACHE[key][0] is dead:
                del _DECODER_CACHE[key]

    with _CACHE_LOCK:
        if key in _DECODER_CACHE:
            ref, decoder = _DECODER_CACHE[key]
            if (ref is None or ref() is vae) and decoder.vae is vae:
                _DECODER_CACHE.move_to_end(key)
                return decoder
        decoder = dropin.IxiCausalVAE3DDecoder(vae, preset=preset)
        try:
            ref = weakref.ref(vae, _evict)
        except TypeError:  # SimpleNamespace and other objects without weakref support
            ref = None
        else:
            decoder._vae = ref  # The cache must not keep its own key alive.
        _DECODER_CACHE[key] = ref, decoder
        while len(_DECODER_CACHE) > _MAX_DECODER_CACHE:
            del _DECODER_CACHE[next(iter(_DECODER_CACHE))]
        return decoder


class IxiVAEDecodeWavefrontConfig:
    """A preset with changes. 0 and FROM_PRESET keep its values."""

    RETURN_TYPES = ("IXAPTA_VAE3D_CONFIG",)
    RETURN_NAMES = ("wavefront_config",)
    FUNCTION = "build_config"
    CATEGORY = "Ixapta/VAE3D"

    @classmethod
    def INPUT_TYPES(cls):
        inputs = {"preset": PRESET} | dict.fromkeys(("num_strips_override", "sub_t"), ("INT", {"default": 0, "min": 0}))
        place = ([FROM_PRESET, *map(str, dropin.TensorResidency)],)
        inputs |= {"trunk_residency": place, "output_residency": place}
        return {"required": inputs | {"norm_strategy": ([*map(str, dropin.NormStrategy)],)}}

    def build_config(self, preset, num_strips_override, sub_t, trunk_residency, output_residency, norm_strategy):
        places = {"trunk_residency": trunk_residency, "output_residency": output_residency}
        changes = {k: dropin.TensorResidency(v) for k, v in places.items() if v != FROM_PRESET}
        changes |= {k: n for k, n in (("num_strips", num_strips_override), ("sub_t", sub_t)) if n}
        changes["norm_strategy"] = dropin.NormStrategy(norm_strategy)
        return ((dropin.WavefrontPreset(preset), changes),)


class IxiVAEDecodeWavefront:
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "decode"
    CATEGORY = "Ixapta/VAE3D"

    @classmethod
    def INPUT_TYPES(cls):
        optional = {"wavefront_config": ("IXAPTA_VAE3D_CONFIG",), "preset": PRESET}
        return {"required": {"samples": ("LATENT",), "vae": ("VAE",)}, "optional": optional}

    def decode(self, samples, vae, wavefront_config=None, preset="BALANCED"):
        preset, changes = wavefront_config or (preset, {})
        for name in ("first_stage_model", "vae"):
            vae = getattr(vae, name, vae)
        decoder, latent = get_cached_decoder(vae, preset), samples["samples"]
        video = decoder.decode(latent, config=replace(decoder.plan(latent.shape), **changes))
        images = video.swapaxes(1, 2).swapaxes(2, 3).swapaxes(3, 4)  # [B, T, H, W, 3]
        images = (images.reshape(-1, *images.shape[2:]) + 1) / 2
        return (images.cpu().float() if hasattr(images, "cpu") else images,)


NODE_CLASS_MAPPINGS = {cls.__name__: cls for cls in (IxiVAEDecodeWavefront, IxiVAEDecodeWavefrontConfig)}
NODE_DISPLAY_NAME_MAPPINGS = dict(zip(NODE_CLASS_MAPPINGS, ("Wavefront VAE Decode", "Wavefront Decode Config")))
