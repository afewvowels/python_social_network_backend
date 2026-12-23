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
    "krea2":   (["krea2_turbo_t2i", "krea2_turbo", "krea2", "krea_2"], {"clip": "qwen3vl", "vae": "qwen_image_vae"}),
    "sd3":     (["sd3_medium", "sd3.5", "sd3"], {}),
    "sdxl":    (["sdxl_simple", "sdxl"], {}),
    "sd15":    (["default", "sd1.5", "sd15"], {}),
    "svd":     (["svd", "stable_video", "image_to_video"], {}),
}
LABEL = {"krea2": "Krea 2", "flux2": "FLUX.2", "flux1": "FLUX.1", "chroma": "Chroma", "sd3": "SD3", "sdxl": "SDXL",
         "sd15": "SD1.5", "svd": "Stable Video"}
SKIP_WORDS = ("nsfw", ".vae.", "_vae.")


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
    if "blocks.0.attn.wq.weight" in k and "blocks.0.mod.lin" in k:      # Krea 2 (12B single-stream DiT)
        return "krea2"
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


class Graph:
    """Tiny builder for ComfyUI's workflow format (what the UI saves and loads)."""
    def __init__(self):
        self.nodes, self.links = [], []

    def add(self, type_, widgets, inputs=(), outputs=(), pos=(0, 0), size=(320, 120)):
        n = {"id": len(self.nodes) + 1, "type": type_, "pos": list(pos), "size": list(size), "flags": {},
             "order": len(self.nodes), "mode": 0, "properties": {"Node name for S&R": type_},
             "inputs": [{"name": nm, "type": t, "link": None} for nm, t in inputs],
             "outputs": [{"name": nm, "type": t, "links": [], "slot_index": i} for i, (nm, t) in enumerate(outputs)],
             "widgets_values": list(widgets)}
        self.nodes.append(n)
        return n

    def link(self, src, out_slot, dst, in_name):
        i = next(k for k, x in enumerate(dst["inputs"]) if x["name"] == in_name)
        lid = len(self.links) + 1
        t = src["outputs"][out_slot]["type"]
        self.links.append([lid, src["id"], out_slot, dst["id"], i, t])
        src["outputs"][out_slot]["links"].append(lid)
        dst["inputs"][i]["link"] = lid

    def json(self):
        return {"last_node_id": len(self.nodes), "last_link_id": len(self.links), "nodes": self.nodes,
                "links": self.links, "groups": [], "config": {}, "extra": {}, "version": 0.4}


PROMPT = ("A photo of an old brick main street in a small river town on a gray autumn morning, "
          "a little fog, parked cars, power lines")
NEGATIVE = "blurry, watermark, text, logo, deformed, extra fingers"


def text_to_image(ckpt, w, h, steps, cfg, sampler, scheduler, sd3=False):
    g = Graph()
    load = g.add("CheckpointLoaderSimple", [ckpt], outputs=[("MODEL", "MODEL"), ("CLIP", "CLIP"), ("VAE", "VAE")], pos=(40, 200))
    pos = g.add("CLIPTextEncode", [PROMPT], [("clip", "CLIP")], [("CONDITIONING", "CONDITIONING")], (420, 80), (420, 180))
    neg = g.add("CLIPTextEncode", [NEGATIVE], [("clip", "CLIP")], [("CONDITIONING", "CONDITIONING")], (420, 320), (420, 120))
    lat = g.add("EmptySD3LatentImage" if sd3 else "EmptyLatentImage", [w, h, 1], outputs=[("LATENT", "LATENT")], pos=(420, 500))
    ks = g.add("KSampler", [0, "randomize", steps, cfg, sampler, scheduler, 1.0],
               [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
               [("LATENT", "LATENT")], (900, 200), (320, 260))
    dec = g.add("VAEDecode", [], [("samples", "LATENT"), ("vae", "VAE")], [("IMAGE", "IMAGE")], (1260, 200), (200, 60))
    save = g.add("SaveImage", ["monolith"], [("images", "IMAGE")], pos=(1500, 200), size=(512, 512))
    g.link(load, 0, ks, "model"); g.link(load, 1, pos, "clip"); g.link(load, 1, neg, "clip")
    g.link(pos, 0, ks, "positive"); g.link(neg, 0, ks, "negative"); g.link(lat, 0, ks, "latent_image")
    g.link(ks, 0, dec, "samples"); g.link(load, 2, dec, "vae"); g.link(dec, 0, save, "images")
    return g.json()


def image_to_video(ckpt):
    """Stable Video Diffusion: animate a still (load an image, get a short clip as an animated WEBP)."""
    g = Graph()
    load = g.add("ImageOnlyCheckpointLoader", [ckpt], outputs=[("MODEL", "MODEL"), ("CLIP_VISION", "CLIP_VISION"), ("VAE", "VAE")], pos=(40, 200))
    img = g.add("LoadImage", ["example.png", "image"], outputs=[("IMAGE", "IMAGE"), ("MASK", "MASK")], pos=(40, 420), size=(320, 320))
    guide = g.add("VideoLinearCFGGuidance", [1.0], [("model", "MODEL")], [("MODEL", "MODEL")], (420, 80))
    cond = g.add("SVD_img2vid_Conditioning", [1024, 576, 25, 127, 6, 0.0],
                 [("clip_vision", "CLIP_VISION"), ("init_image", "IMAGE"), ("vae", "VAE")],
                 [("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("latent", "LATENT")], (420, 260), (320, 240))
    ks = g.add("KSampler", [0, "randomize", 20, 2.5, "euler", "karras", 1.0],
               [("model", "MODEL"), ("positive", "CONDITIONING"), ("negative", "CONDITIONING"), ("latent_image", "LATENT")],
               [("LATENT", "LATENT")], (820, 200), (320, 260))
    dec = g.add("VAEDecode", [], [("samples", "LATENT"), ("vae", "VAE")], [("IMAGE", "IMAGE")], (1180, 200), (200, 60))
    save = g.add("SaveAnimatedWEBP", ["monolith_video", 6.0, False, 85, "default"], [("images", "IMAGE")], pos=(1420, 200), size=(512, 400))
    g.link(load, 0, guide, "model"); g.link(load, 1, cond, "clip_vision"); g.link(img, 0, cond, "init_image")
    g.link(load, 2, cond, "vae"); g.link(guide, 0, ks, "model"); g.link(cond, 0, ks, "positive")
    g.link(cond, 1, ks, "negative"); g.link(cond, 2, ks, "latent_image"); g.link(ks, 0, dec, "samples")
    g.link(load, 2, dec, "vae"); g.link(dec, 0, save, "images")
    return g.json()


BUILT = {  # families we build directly (no reliable built-in template for these)
    "sd15": lambda f: text_to_image(f, 512, 768, 25, 7.0, "dpmpp_2m", "karras"),
    "sdxl": lambda f: text_to_image(f, 1024, 1024, 30, 6.0, "dpmpp_2m", "karras"),
    "sd3":  lambda f: text_to_image(f, 1024, 1024, 28, 4.5, "dpmpp_2m", "sgm_uniform", sd3=True),
    "svd":  image_to_video,
}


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
        hits = sorted(n for n in templates if w in n.lower() and not re.search(r"edit|inpaint|kontext|lora|control|redux|fill|depth|canny|blur|upscale|wan|hunyuan|ltx|cosmos", n.lower()))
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
    ap.add_argument("--keys", help="print the first tensor names in a model file (to identify it)")
    a = ap.parse_args()
    if a.keys:
        path = os.path.expanduser(a.keys)
        with open(path, "rb") as fh:
            hdr = json.loads(fh.read(struct.unpack("<Q", fh.read(8))[0]))
        meta = hdr.pop("__metadata__", {}) or {}
        print(f"{len(hdr)} tensors, {os.path.getsize(path) / 1e9:.1f} GB")
        print("metadata:")
        for mk, mv in meta.items():
            print(f"  {mk}: {str(mv)[:300]}")
        blocks = {re.sub(r"\.\d+\.", ".N.", t) for t in hdr if re.match(r"\w*blocks\.\d+\.", t)}
        nblocks = len({re.match(r"(\w*blocks\.\d+)\.", t).group(1) for t in hdr if re.match(r"\w*blocks\.\d+\.", t)})
        print(f"{nblocks} blocks; per-block tensors: " + ", ".join(sorted(blocks)))
        print("everything outside the blocks:")
        for t in sorted(t for t in hdr if not re.match(r"\w*blocks\.\d+\.", t)):
            print(f"  {t}  {hdr[t].get('dtype')} {hdr[t].get('shape')}")
        return
    templates = find_templates()
    if not templates:
        sys.exit("No ComfyUI templates found: run this with ComfyUI's own python (~/ComfyUI/.venv/bin/python).")
    os.makedirs(OUT, exist_ok=True)
    for folder in ("diffusion_models", "unet", "checkpoints"):
        for f in files(folder):
            path = os.path.join(MODELS, folder, f)
            fam = family(path)
            if any(s in f.lower() for s in SKIP_WORDS):
                continue
            if fam in BUILT:
                src, tpl = "built-in graph", True
            else:
                tpl = pick_template(fam, templates) if fam else None
                src = f"template {tpl}" if tpl else "(no template found)"
            print(f"  {(LABEL.get(fam) or '?'):12} {folder}/{f}  ->  {src if fam else 'unknown family: run with --keys'}")
            if a.list or not tpl:
                continue
            if fam in BUILT:
                wf, missing = BUILT[fam](f), []
            else:
                wf = copy.deepcopy(json.load(open(templates[tpl])))
                missing = patch(wf, f, folder, fam)
            name = f"Monolith - {LABEL[fam]} - {f.rsplit('.', 1)[0]}.json"
            json.dump(wf, open(os.path.join(OUT, name), "w"), indent=1)
            print(f"        saved {name}" + (f"   (still needs: {', '.join(sorted(set(missing)))})" if missing else ""))
    if a.list:
        print(f"\n{len(templates)} templates available, e.g.: " + ", ".join(sorted(templates)[:25]))


if __name__ == "__main__":
    main()
