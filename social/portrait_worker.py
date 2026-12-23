"""Render portrait candidates for personas with a local ComfyUI (runs on the GPU tower).

Reads persona sheets (looks / outfit / portrait) from the world's database, so run the feed test
once after editing personas.yaml to push the new sheets. Standalone: needs psycopg + Pillow
(both in the ComfyUI venv) and image_worker.py next to it.

  python portrait_worker.py --world kooknet --handles doreen_fusco,evp_eileen --seeds 2
  python portrait_worker.py --world kooknet --all --seeds 2
  python portrait_worker.py --world kooknet --all --seeds 2 --engine flux2-klein   # FLUX.2 [klein] 4B

Every candidate is saved with its seed, prompt, checkpoint and full workflow, so an approved
portrait can be reproduced exactly.
"""
import argparse
import json
import os
import random
import time

import psycopg

from image_worker import (FLUX_FILES, chunks, flux_batch_ready, flux_workflow, render, render_flux_batch,
                          OUTPUT, image_mime, to_jpeg, workflow)

NEGATIVE = ("text, words, letters, watermark, logo, signature, frame, border, multiple people, two faces, "
            "extra fingers, deformed, cartoon, illustration, painting, anime, 3d render, cgi, plastic skin, "
            "airbrushed, glamour, fashion model")


def build_prompt(sheet):
    # Full override: the persona's own portrait prompt, used as-is (e.g. someone who never shows their face).
    if sheet.get("portrait_prompt"):
        return sheet["portrait_prompt"]
    # Or just replace the standard framing.
    framing = sheet.get("portrait_framing") or "head-and-shoulders portrait photo, square crop with room above the head"
    return (f"{framing}, {sheet.get('portrait', 'casual photo')}. "
            f"{sheet.get('looks', '')}, wearing {sheet.get('outfit', 'everyday clothes')}. "
            "realistic ordinary person, small town western Pennsylvania")


FLUX_SUFFIX = (" A realistic, ordinary-looking person photographed casually, not a model, natural skin texture. "
               "One person only. No text, watermark, logo or border.")


def build_flux_prompt(sheet):
    """FLUX has no negative prompt, so the sheet's portrait_negative becomes a plain 'do not' sentence."""
    # A full portrait_prompt override (a radio tower, a dated glamour headshot) is used as written,
    # without the "ordinary-looking person" suffix.
    suffix = " No watermark or border." if sheet.get("portrait_prompt") else FLUX_SUFFIX
    text = build_prompt(sheet).rstrip(". ") + "." + suffix
    if sheet.get("portrait_negative"):
        text += " Do not show: " + sheet["portrait_negative"] + "."
    return text


def build_negative(sheet):
    extra = sheet.get("portrait_negative")
    return (extra + ", " + NEGATIVE) if extra else NEGATIVE


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="kooknet")
    ap.add_argument("--handles", default="", help="comma-separated handles")
    ap.add_argument("--all", action="store_true", help="every persona in the world")
    ap.add_argument("--seeds", type=int, default=2, help="candidates per persona")
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    ap.add_argument("--engine", choices=["sdxl", "flux2-klein"], default="sdxl")
    ap.add_argument("--checkpoint", default="sd_xl_base_1.0.safetensors", help="SDXL checkpoint")
    ap.add_argument("--steps", type=int, default=28, help="SDXL steps")
    ap.add_argument("--flux-unet", default=None, help="FLUX diffusion model file (default flux-2-klein-4b-fp8.safetensors)")
    ap.add_argument("--flux-clip", default=None, help="FLUX text encoder file (default qwen_3_4b.safetensors; the 9B model uses qwen_3_8b_fp8mixed.safetensors)")
    ap.add_argument("--flux-steps", type=int, default=4)
    ap.add_argument("--cfg", type=float, default=5.0)
    ap.add_argument("--size", type=int, default=1024)
    ap.add_argument("--quality", type=int, default=88)
    ap.add_argument("--format", choices=["webp", "jpeg"], default="webp", help="how portraits are stored (default webp)")
    ap.add_argument("--batch", type=int, default=16, help="FLUX: candidates per two-pass batch (1 = no batching)")
    args = ap.parse_args()
    if args.flux_unet:
        FLUX_FILES["unet"] = args.flux_unet
    if args.flux_clip:
        FLUX_FILES["clip"] = args.flux_clip
    OUTPUT["format"] = args.format

    url = os.environ.get(f"DATABASE_URL_{args.world.upper()}") or os.environ["DATABASE_URL"].rstrip("/") + "/" + args.world
    with psycopg.connect(url) as conn:
        rows = conn.execute("SELECT id, handle, name, sheet FROM personas WHERE NOT is_human ORDER BY id").fetchall()
        wanted = {h.strip().lstrip("@") for h in args.handles.split(",") if h.strip()}
        if not args.all:
            rows = [r for r in rows if r[1] in wanted]
            missing = wanted - {r[1] for r in rows}
            if missing:
                raise SystemExit(f"Not in the database (run the feed test once to push sheets?): {', '.join(sorted(missing))}")
        flux = args.engine == "flux2-klein"
        model = FLUX_FILES["unet"] if flux else args.checkpoint
        # Build every candidate first, so FLUX can render them in two-pass batches.
        jobs = []
        for pid, handle, name, sheet in rows:
            if not sheet.get("looks"):
                print(f"@{handle}: no looks in the database sheet, skipping")
                continue
            prompt = build_flux_prompt(sheet) if flux else build_prompt(sheet)
            negative = "" if flux else build_negative(sheet)
            for _ in range(args.seeds):
                seed = random.randrange(1, 2**31)
                if flux:
                    wf = flux_workflow(prompt, seed, args.size, args.size, steps=args.flux_steps)
                else:
                    wf = workflow(args.checkpoint, prompt, negative, seed=seed, width=args.size, height=args.size,
                                  steps=args.steps, cfg=args.cfg)
                jobs.append({"pid": pid, "handle": handle, "seed": seed, "prompt": prompt, "negative": negative,
                             "wf": wf, "text": prompt, "width": args.size, "height": args.size,
                             "steps": args.flux_steps})
        print(f"{len(jobs)} portrait candidates to render with {args.engine}", flush=True)

        def results():
            if flux and args.batch > 1 and flux_batch_ready(args.comfy):
                for chunk in chunks(jobs, args.batch):
                    yield from zip(chunk, render_flux_batch(args.comfy, chunk))
                return
            for j in jobs:
                t0 = time.time()
                try:
                    res = render(args.comfy, j["wf"])
                except Exception as e:
                    res = e
                yield j, (res, time.time() - t0)

        t_all = time.time()
        for j, (res, secs) in results():
            if isinstance(res, Exception):
                print(f"@{j['handle']} seed {j['seed']}: FAILED {res}", flush=True)
                continue
            jpg = to_jpeg(res, args.quality)
            # The saved workflow is the equivalent single-image one, so a portrait can be reproduced exactly.
            conn.execute("""INSERT INTO portraits (persona_id, seed, prompt, negative, checkpoint, workflow, mime, data)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s)""",
                         (j["pid"], j["seed"], j["prompt"], j["negative"], model, json.dumps(j["wf"]), image_mime(), jpg))
            conn.commit()
            print(f"@{j['handle']} {args.engine} seed {j['seed']}: {secs:.1f}s, {len(jpg) // 1024} KB", flush=True)
        if jobs:
            print(f"done in {time.time() - t_all:.0f}s", flush=True)

if __name__ == "__main__":
    main()
