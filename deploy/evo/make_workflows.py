"""Make ComfyUI workflows for the image models on monolith, one per model file.

Starts from ComfyUI's own built-in templates (always in step with the installed ComfyUI), points
their loader nodes at the files actually in ~/ComfyUI/models, and saves them to
~/ComfyUI/user/default/workflows/, where they show up in the Workflows sidebar.

    ~/ComfyUI/.venv/bin/python make_workflows.py            # make them
    ~/ComfyUI/.venv/bin/python make_workflows.py --list     # just show what it found

Each model file's family (FLUX.2, FLUX.1, Chroma, SD3, SDXL, SD1.5, Stable Video) is read from its
own tensor names, so oddly named files are handled too.
"""
import argparse
import copy
import glob
import json
import os
import re
import struct
import sys

COMFY = os.path.expanduser(os.environ.get("COMFYUI_DIR", "~/ComfyUI"))
MODELS = os.path.join(COMFY, "models")
OUT = os.path.join(COMFY, "user", "default", "workflows")

# family -> (template filename keywords, in order of preference; what it needs besides the model)
FAMILIES = {
    "flux2":   (["flux2_klein", "flux_2_klein", "flux2", "flux_2"], {"clip": "qwen_3_4b", "vae": "flux2-vae"}),
    "flux1":   (["flux_dev", "flux1_dev", "flux_schnell", "flux"], {"clip": "t5xxl", "vae": "ae"}),
    "chroma":  (["chroma"], {"clip": "t5xxl", "vae": "ae"}),
    "sd3":     (["sd3_medium", "sd3.5", "sd3"], {}),
    "sdxl":    (["sdxl_simple", "sdxl"], {}),
    "sd15":    (["default", "sd1.5", "sd15"], {}),
    "svd":     (["svd", "stable_video", "image_to_video"], {}),
}
LABEL = {"flux2": "FLUX.2", "flux1": "FLUX.1", "chroma": "Chroma", "sd3": "SD3", "sdxl": "SDXL",
         "sd15": "SD1.5", "svd": "Stable Video"}
SKIP_WORDS = ("nsfw",)


def keys(path, limit=4000):
    """Tensor names from a .safetensors header (cheap: reads only the header)."""
    try:
        with open(path, "rb") as f:
            n = struct.unpack("<Q", f.read(8))[0]
            if n > 100_000_000:
                return set()
            hdr = json.loads(f.read(n))
        return set(list(hdr)[:limit]) | {k for k in hdr if "label_emb" in k or "add_embedding" in k}
    except Exception:
        return set()


def family(path):
    if not path.endswith(".safetensors"):
        name = os.path.basename(path).lower()
        return "sd15" if path.endswith(".ckpt") else None
    k = keys(path)
    j = " ".join(k)
    if "distilled_guidance_layer" in j:
        return "chroma"
    if "joint_blocks" in j:
        return "sd3"
    if "double_blocks" in j or "single_blocks" in j:
        # FLUX.2 uses shared modulation layers and a Qwen text encoder; FLUX.1 has per-block ones.
        return "flux2" if ("double_stream_modulation" in j or "single_stream_modulation" in j) else "flux1"
    if "time_embed" in j and ("video" in j or "time_mixer" in j or "temporal" in j):
        return "svd"
    if "input_blocks" in j or "model.diffusion_model" in j:
        return "sdxl" if "label_emb" in j else "sd15"
    return None


def find_templates():
    """ComfyUI's template JSONs (the comfyui-workflow-templates packages in its venv)."""
    out = {}
    for sp in sys.path:
        for d in glob.glob(os.path.join(sp, "comfyui_workflow_templates*")):
            for f in glob.glob(os.path.join(d, "**", "*.json"), recursive=True):
                name = os.path.basename(f)[:-5]
                if name not in out and "index" not in name and not name.endswith(".schema"):
                    out[name] = f
    return out


def pick_template(fam, templates):
    words, _ = FAMILIES[fam]
    for w in words:
        hits = sorted(n for n in templates if w in n.lower() and not re.search(r"edit|inpaint|kontext|lora|control|redux|fill|depth|canny", n.lower()))
        if fam == "sd15":
            hits = [n for n in hits if n.lower() in ("default", "sd1.5", "sd15") or n.lower().startswith("default")]
        if hits:
            return min(hits, key=len)
    return None


def files(folder, exts=(".safetensors", ".ckpt", ".pt", ".sft")):
    d = os.path.join(MODELS, folder)
    return sorted(f for f in os.listdir(d) if f.endswith(exts)) if os.path.isdir(d) else []


def best(options, hint):
    hits = [o for o in options if hint and hint.lower() in o.lower() and "heretic" not in o.lower()]
    return hits[0] if hits else None


def all_nodes(wf):
    yield from wf.get("nodes", [])
    for sg in wf.get("definitions", {}).get("subgraphs", []):
        yield from sg.get("nodes", [])


def patch(wf, model_file, folder, fam):
    """Point the template's loaders at our files. Returns a list of loaders it couldn't fill."""
    need = FAMILIES[fam][1]
    missing = []
    for n in all_nodes(wf):
        t, w = n.get("type", ""), n.get("widgets_values")
        if not isinstance(w, list) or not w:
            continue
        if t in ("UNETLoader", "UnetLoaderGGUF") and folder == "diffusion_models":
            w[0] = model_file
        elif t in ("CheckpointLoaderSimple", "ImageOnlyCheckpointLoader", "CheckpointLoader") and folder == "checkpoints":
            w[0] = model_file
        elif t == "CLIPLoader":
            c = best(files("text_encoders") + files("clip"), need.get("clip"))
            if c: w[0] = c
            elif need.get("clip"): missing.append(f"text encoder ({need['clip']})")
        elif t in ("DualCLIPLoader", "TripleCLIPLoader"):
            for i, v in enumerate(w):
                if isinstance(v, str) and v.endswith((".safetensors", ".sft")):
                    have = files("text_encoders") + files("clip")
                    stem = v.rsplit(".", 1)[0].split("_fp")[0]
                    c = best(have, stem)
                    if c: w[i] = c
                    else: missing.append(f"text encoder {v}")
        elif t == "VAELoader":
            v = best(files("vae"), need.get("vae") or w[0].rsplit(".", 1)[0])
            if v: w[0] = v
            else: missing.append(f"VAE {w[0]}")
        else:
            continue
        n.get("properties", {}).pop("models", None)      # no "download this model" prompts
    wf.pop("models", None)
    return missing


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()
    templates = find_templates()
    if not templates:
        sys.exit("No ComfyUI templates found: run this with ComfyUI's own python (~/ComfyUI/.venv/bin/python).")
    os.makedirs(OUT, exist_ok=True)
    for folder in ("diffusion_models", "unet", "checkpoints"):
        for f in files(folder):
            path = os.path.join(MODELS, folder, f)
            fam = family(path)
            if any(s in f.lower() for s in SKIP_WORDS):
                print(f"  skip  {folder}/{f}")
                continue
            tpl = pick_template(fam, templates) if fam else None
            print(f"  {(LABEL.get(fam) or '?'):12} {folder}/{f}  ->  template: {tpl or '(none found)'}")
            if a.list or not tpl:
                continue
            wf = json.load(open(templates[tpl]))
            wf = copy.deepcopy(wf)
            missing = patch(wf, f, folder, fam)
            name = f"Monolith - {LABEL[fam]} - {f.rsplit('.', 1)[0]}.json"
            json.dump(wf, open(os.path.join(OUT, name), "w"), indent=1)
            print(f"        saved {name}" + (f"   (still needs: {', '.join(sorted(set(missing)))})" if missing else ""))
    if a.list:
        print(f"\n{len(templates)} templates available, e.g.: " + ", ".join(sorted(templates)[:25]))


if __name__ == "__main__":
    main()
