"""Try every image model in a ComfyUI on the same few scenes and lay the results out side by side.

  py -m social.model_test --comfy http://<gpu-machine>:8188           # every checkpoint, plus FLUX.2 klein
  py -m social.model_test --comfy http://<gpu-machine>:8188 --list    # just list what's there
  py -m social.model_test --comfy http://<gpu-machine>:8188 --only juggernaut,flux

Writes out/model-test-<time>/index.html. The name under each row is what goes in a persona's `image_model:`.
"""
import argparse
import html
import json
import time
import urllib.error
import urllib.parse

from .feedtest import ROOT
from .image_worker import FLUX_FILES, comfy, flux_workflow, render, workflow

SCENES = {
    "Still life": "a single iced latte in a tall glass on a pink marble vanity beside a gold hand mirror, warm morning light",
    "Room": "an empty velvet booth in a dark nightclub, one warm spotlight, ruby and gold colors, polished floor",
    "Vehicle": "a cherry red 1960s convertible parked inside a brick garage, late sun through the open door",
    "Portrait": "head and shoulders photo of a smiling 40 year old woman in a thick green turtleneck sweater, "
                "curly brown hair, soft window light",
}
NEGATIVE = "text, watermark, logo, blurry, deformed, extra fingers, lowres, nude, nsfw"


def choices(url, node, field):
    """File names a ComfyUI loader node offers (handles both of ComfyUI's list formats)."""
    try:
        spec = json.loads(comfy(url, f"/api/object_info/{node}"))[node]["input"]["required"][field]
    except (urllib.error.HTTPError, KeyError):
        return []
    return spec[0] if isinstance(spec[0], list) else spec[1].get("options", [])


def is_sd15(url, name):
    """SD 1.x wants 512 px. Goes by the file's own metadata, then its name."""
    try:
        meta = json.loads(comfy(url, "/api/view_metadata/checkpoints?" + urllib.parse.urlencode({"filename": name})))
        arch = str(meta.get("modelspec.architecture") or meta.get("ss_base_model_version") or "").lower()
        if arch:
            return "v1" in arch and "xl" not in arch
    except Exception:
        pass
    return any(x in name.lower() for x in ("sd15", "sd1.5", "sd_1.5", "v1-5"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    ap.add_argument("--only", default="", help="comma-separated bits of model names")
    ap.add_argument("--sd15", default="", help="comma-separated bits of names to render at 512 px")
    ap.add_argument("--steps", type=int, default=24)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--seed", type=int, default=7919)
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args()
    url = args.comfy.rstrip("/")
    try:
        comfy(url, "/api/system_stats")
    except Exception as e:
        raise SystemExit(f"ComfyUI isn't answering at {url}: {e}")

    models = list(choices(url, "CheckpointLoaderSimple", "ckpt_name"))
    if FLUX_FILES["unet"] in choices(url, "UNETLoader", "unet_name"):
        models.append("flux2-klein")
    bits = lambda s: [b.strip().lower() for b in s.split(",") if b.strip()]
    if args.only:
        models = [m for m in models if any(b in m.lower() for b in bits(args.only))]
    print(f"{len(models)} models:", *models, sep="\n  ", flush=True)
    others = [u for u in choices(url, "UNETLoader", "unet_name") if u != FLUX_FILES["unet"]]
    if others:
        print("Not tested (separate diffusion models that need their own workflow):", *others, sep="\n  ")
    if args.list or not models:
        return

    out = ROOT / "out" / time.strftime("model-test-%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    rows = []
    for m_i, m in enumerate(models):
        small = m != "flux2-klein" and (any(b in m.lower() for b in bits(args.sd15)) or is_sd15(url, m))
        side = 512 if small else 1024
        cells = []
        for s_i, (scene, prompt) in enumerate(SCENES.items()):
            wf = (flux_workflow(prompt, args.seed, side, side) if m == "flux2-klein"
                  else workflow(m, "photo, " + prompt, NEGATIVE, args.seed, side, side, args.steps, args.cfg))
            t0 = time.time()
            try:
                png, note = render(url, wf), None
                name = f"{m_i:02d}-{s_i}.png"
                (out / name).write_bytes(png)
            except Exception as e:
                name, note = None, str(e)[:160]
            secs = time.time() - t0
            print(f"  {m} / {scene}: {note or f'{secs:.1f}s'}", flush=True)
            label = f"{scene}, {secs:.0f}s" + (" (includes loading)" if s_i == 0 else "")
            cells.append(f'<figure><img src="{name}" alt=""><figcaption>{html.escape(label)}</figcaption></figure>' if name
                         else f"<figure class=bad>{html.escape(note)}</figure>")
        rows.append(f"<h2>{html.escape(m)} <small>{side} px</small></h2><div class=row>{''.join(cells)}</div>")
        (out / "index.html").write_text(   # rewritten after every model, so you can open it early
            "<!doctype html><meta charset=utf-8><title>Model test</title><style>body{background:#17181c;color:#eee;"
            "font:15px system-ui;margin:24px}.row{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}figure{margin:0}"
            "img{width:100%;border-radius:8px}figcaption,small{color:#a5a7b0}h2{font-size:17px;margin:28px 0 8px;"
            "overflow-wrap:anywhere}.bad{color:#ff9c9c}</style><h1>Model test</h1>" + "".join(rows), encoding="utf-8")
    print(f"\nOpen: {out / 'index.html'}")


if __name__ == "__main__":
    main()
