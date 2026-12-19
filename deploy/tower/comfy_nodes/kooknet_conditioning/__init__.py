"""Two tiny ComfyUI nodes that let the Kook Net workers batch FLUX renders.

FLUX.2 klein's text encoder (Qwen3 4B, ~7.5 GB) and diffusion model (~4 GB) don't fit in the
4060's 8 GB together, so rendering one photo at a time swaps both in and out for every image.
With these nodes the worker does it in two passes:
  1. encoder pass: encode every prompt in the batch, save each result (a few MB) to a temp file
  2. render pass:  load each saved result and render; the diffusion model stays on the GPU

Install: copy (or symlink) this folder into ComfyUI/custom_nodes/ and restart ComfyUI.
Files go in ComfyUI's temp folder (wiped when ComfyUI starts) and are deleted once loaded.
"""
import os
import re

import torch
import folder_paths

DIR = os.path.join(folder_paths.get_temp_directory(), "kooknet_cond")


def _path(name):
    name = re.sub(r"[^A-Za-z0-9_.-]", "_", name)[:120]
    return os.path.join(DIR, name + ".pt")


def _cpu(x):
    return x.detach().cpu() if torch.is_tensor(x) else x


class KooknetSaveConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"conditioning": ("CONDITIONING",), "name": ("STRING", {"default": "cond"})}}

    RETURN_TYPES = ()
    FUNCTION = "save"
    OUTPUT_NODE = True
    CATEGORY = "kooknet"

    def save(self, conditioning, name):
        os.makedirs(DIR, exist_ok=True)
        data = [[_cpu(c[0]), {k: _cpu(v) for k, v in c[1].items()}] for c in conditioning]
        torch.save(data, _path(name))
        return {"ui": {"kooknet_cond": [name]}}


class KooknetLoadConditioning:
    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"name": ("STRING", {"default": "cond"}),
                             "delete_after": ("BOOLEAN", {"default": True})}}

    RETURN_TYPES = ("CONDITIONING",)
    FUNCTION = "load"
    CATEGORY = "kooknet"

    @classmethod
    def IS_CHANGED(cls, name, delete_after=True):
        p = _path(name)
        return os.path.getmtime(p) if os.path.exists(p) else float("nan")

    def load(self, name, delete_after=True):
        p = _path(name)
        try:
            data = torch.load(p, weights_only=True)
        except Exception:
            # Our own file in ComfyUI's temp folder; some conditioning extras aren't plain tensors.
            data = torch.load(p, weights_only=False)
        if delete_after:
            try:
                os.remove(p)
            except OSError:
                pass
        return (data,)


NODE_CLASS_MAPPINGS = {
    "KooknetSaveConditioning": KooknetSaveConditioning,
    "KooknetLoadConditioning": KooknetLoadConditioning,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "KooknetSaveConditioning": "Save Conditioning (Kook Net)",
    "KooknetLoadConditioning": "Load Conditioning (Kook Net)",
}
