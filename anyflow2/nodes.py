"""AnyFlow 2.0 nodes for ComfyUI: the released four-step H3 LoRA on ComfyUI's own MiniMax-H3.

AnyFlow 2.0 does not distil into a plain few-step LoRA. It replaces H3's two output heads with a bank of
``num_horizon_basis`` heads read through triangular bases in raw time, so one model evaluation returns the
velocity *averaged over the step's interval* rather than at its left end. That is what lets four steps stand in
for the teacher's full trajectory.

The bank never has to be built. Every basis head starts from the same weight - the reference builds it with
``base_proj.weight.repeat(num_horizon_basis, 1)`` - and the checkpoint only carries a LoRA on top, so with
coefficients ``c`` the head the step needs is

    W_eff = (sum_i c_i) * W_base + (sum_i c_i * B_i) @ A

Contracting ``c`` into ``B`` first costs one small matmul and keeps the head at its original size, so this runs
in the memory a stock H3 needs.

* AnyFlow2LoraLoader - a released AnyFlow 2.0 H3 LoRA as it is on the Hub, its block modules patched onto
  ComfyUI's fused weights and its two head modules held back for the basis head;
* AnyFlow2Sigmas - the four-step grid the LoRA was trained on, including the shortened final step;
* AnyFlow2Model - installs the basis head, which reads each step's interval from the sampler's schedule.
"""

import logging
import re

import torch

import comfy.lora
import comfy.model_management
import comfy.patcher_extension
import comfy.utils
import folder_paths

from .patch import wrapper as patch_wrapper
from .basis import (  # noqa: F401
    FINAL_STEP_SIZE_SCALE, NUM_HORIZON_BASIS, SHIFT_AUDIO, SHIFT_VIDEO,
    BasisHead, anyflow2_sigmas, coefficients, head_delta, raw_time,
)

CATEGORY = "AnyFlow2"

_BLOCK = re.compile(r"^(transformer_blocks|token_refiner\.refiner_blocks)\.(\d+)\.(.+)$")
_LORA_A = re.compile(r"\.lora_A\.(?:[A-Za-z0-9_]+\.)?weight$")


def _strip(key: str) -> str:
    """`base_model.model.x.lora_A.real.weight` -> `x`, whatever the PEFT adapter is called."""
    return _LORA_A.sub("", key).removeprefix("base_model.model.")


def _pair(lora: dict, base: str):
    """The (A, B) of one module, under whichever adapter name the checkpoint used."""
    a = next(v for k, v in lora.items() if _LORA_A.search(k) and _strip(k) == base)
    b = next(v for k, v in lora.items() if ".lora_B." in k and _strip(k.replace("lora_B", "lora_A")) == base)
    return a, b


def lora_patches(lora: dict, inner: int, ffn: int) -> tuple[dict, dict, dict]:
    """An AnyFlow 2.0 H3 LoRA as ComfyUI LoRA entries, the weights they patch, and the two head modules.

    The block modules map exactly as any H3 LoRA does: q, k and v land on their thirds of the fused
    ``attn.qkv_proj``, and the feed-forward input, ``[value; gate]`` in diffusers, on the halves of ``mlp.fc1``,
    which ComfyUI holds as ``[gate; value]``. The heads are returned separately - they do not patch a weight,
    they feed the basis head.
    """
    entries, key_map, heads = {}, {}, {}
    for key in lora:
        if not _LORA_A.search(key):
            continue
        base = _strip(key)
        a, b = _pair(lora, base)

        if base in ("proj_out.basis_proj", "audio_proj_out.basis_proj"):
            heads["video" if base.startswith("proj_out") else "audio"] = (a, b)
            continue

        match = _BLOCK.match(base)
        if match is None:
            raise ValueError(f"{key}: not a MiniMax-H3 transformer block, token refiner module or output head")
        prefix, index, module = match.groups()
        root = "diffusion_model." + ("blocks" if prefix == "transformer_blocks" else "token_refiner.blocks") + f".{index}"
        if module in ("attn.to_q", "attn.to_k", "attn.to_v"):
            third = "qkv".index(module[-1])
            entries[base + ".lora_A.weight"], entries[base + ".lora_B.weight"] = a, b
            key_map[base] = (f"{root}.attn.qkv_proj.weight", (0, third * inner, inner))
        elif module == "ff.net.0.proj":
            half = b.shape[0] // 2
            for part, rows, start in (("value", b[:half], ffn), ("gate", b[half:], 0)):
                entries[f"{base}.{part}.lora_A.weight"], entries[f"{base}.{part}.lora_B.weight"] = a, rows
                key_map[f"{base}.{part}"] = (f"{root}.mlp.fc1.weight", (0, start, ffn))
        elif module in ("attn.to_out.0", "ff.net.2"):
            entries[base + ".lora_A.weight"], entries[base + ".lora_B.weight"] = a, b
            key_map[base] = f"{root}." + ("attn.out_proj.weight" if module == "attn.to_out.0" else "mlp.fc2.weight")
        else:
            raise ValueError(f"{key}: no ComfyUI counterpart for {module}")
    if set(heads) != {"video", "audio"}:
        raise ValueError(f"an AnyFlow 2.0 H3 LoRA carries both output heads; found {sorted(heads)}")
    return entries, key_map, heads


# ------------------------------------------------------------------------------------------------- sigmas

class AnyFlow2Sigmas:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "steps": ("INT", {"default": 4, "min": 1, "max": 50,
                              "tooltip": "Model evaluations. The released LoRA was distilled for 4."}),
            "mode": (["t2va", "ref2va"], {"tooltip": "Which released LoRA: they differ in the final step's length."}),
        }}

    RETURN_TYPES = ("SIGMAS",)
    FUNCTION = "sigmas"
    CATEGORY = CATEGORY

    def sigmas(self, steps, mode):
        return (anyflow2_sigmas(steps, SHIFT_VIDEO, FINAL_STEP_SIZE_SCALE[mode]),)


# -------------------------------------------------------------------------------------------- the LoRA node

class AnyFlow2LoraLoader:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {
            "model": ("MODEL",),
            "lora_name": (folder_paths.get_filename_list("loras"),
                          {"tooltip": "A released AnyFlow 2.0 H3 LoRA "
                                      "(AnyFlow2-H3-T2VA-33B-4step / AnyFlow2-H3-Ref2VA-33B-4step)."}),
            "strength": ("FLOAT", {"default": 1.0, "min": -4.0, "max": 4.0, "step": 0.05}),
        }}

    RETURN_TYPES = ("MODEL",)
    FUNCTION = "load"
    CATEGORY = CATEGORY

    def load(self, model, lora_name, strength):
        path = folder_paths.get_full_path_or_raise("loras", lora_name)
        raw = comfy.utils.load_torch_file(path, safe_load=True)
        lora = raw.get("ema", raw) if isinstance(raw, dict) else raw

        dm = model.model.diffusion_model
        inner = dm.blocks[0].attn.out_proj.weight.shape[1]
        ffn = dm.blocks[0].mlp.fc2.weight.shape[1]
        entries, key_map, heads = lora_patches(lora, inner, ffn)
        patches = comfy.lora.load_lora(entries, key_map)

        model = model.clone()
        missed = set(patches) - set(model.add_patches(patches, strength))
        if missed:
            raise ValueError(f"{lora_name}: {len(missed)} modules found no weight in this model")
        model.model_options.setdefault("transformer_options", {})["anyflow2_head"] = BasisHead(heads, strength)
        model.add_wrapper(comfy.patcher_extension.WrappersMP.DIFFUSION_MODEL, patch_wrapper)
        logging.info(f"AnyFlow2: {lora_name} patched {len(patches)} weights and installed the basis head")
        return (model,)


NODE_CLASS_MAPPINGS = {
    "AnyFlow2LoraLoader": AnyFlow2LoraLoader,
    "AnyFlow2Sigmas": AnyFlow2Sigmas,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "AnyFlow2LoraLoader": "AnyFlow 2.0 LoRA",
    "AnyFlow2Sigmas": "AnyFlow 2.0 Sigmas (4 steps)",
}
