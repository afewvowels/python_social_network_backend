"""Photo worker: renders post photos with a local ComfyUI and stores them in Postgres.

Runs on the GPU machine (the RTX 4060 tower). Standalone on purpose: only needs psycopg + Pillow
(both in the ComfyUI venv).

Two engines, so they can be compared side by side in the feed:
  --engine sdxl         SDXL checkpoint (default; what the systemd service runs)
  --engine flux2-klein  FLUX.2 [klein] 4B, distilled, 4 steps
  --engine flux3-klein  FLUX 3 Image Klein 5.6B, distilled, 16 steps, with BFL's prompt upsampler

  export DATABASE_URL="postgresql://social:<password>@<pi-ip>:5432"
  python image_worker.py --worlds kooknet                        # forever: render pending photos (SDXL)
  python image_worker.py --worlds kooknet --once                 # render what's pending, then exit
  python image_worker.py --worlds kooknet --engine flux2-klein --backfill
        # render a FLUX version of every post photo that doesn't have one yet (for comparison)

FLUX renders in batches (--batch, default 16): all the prompts are encoded first, then all the
pictures are rendered, so the big text encoder and the diffusion model each load once per batch
instead of once per photo. Needs the ComfyUI nodes in deploy/tower/comfy_nodes (falls back to
one-at-a-time without them).

Each engine's picture is stored as its own variant in the `images` table (post_id, variant) and
served at /api/image/<world>/<post id>?v=<variant>.
"""
import argparse
import io
import json
import os
import time
import urllib.parse
import urllib.request
import uuid

import psycopg


OUTPUT = {"format": "webp"}      # set from --format; WebP is ~25-35% smaller than JPEG at the same look


def image_mime():
    return "image/webp" if OUTPUT["format"] == "webp" else "image/jpeg"


def encode_image(png_bytes, quality):
    """PNG from ComfyUI -> WebP (default) or JPEG, several times smaller."""
    from PIL import Image, features   # comes with ComfyUI
    if OUTPUT["format"] == "webp" and not features.check("webp"):
        print("NOTE: this Pillow has no WebP support; saving JPEG instead", flush=True)
        OUTPUT["format"] = "jpeg"
    img = Image.open(io.BytesIO(png_bytes)).convert("RGB")
    out = io.BytesIO()
    if OUTPUT["format"] == "webp":
        img.save(out, format="WEBP", quality=quality, method=6)
    else:
        img.save(out, format="JPEG", quality=quality, optimize=True, progressive=True)
    return out.getvalue()


to_jpeg = encode_image   # old name, still imported elsewhere


# ---------------------------------------------------------------- prompts

# SDXL: keyword-style prompt + a real negative prompt.
STYLES = {
    "phone": ("candid photo taken on an old smartphone, amateur snapshot, auto exposure, slightly tilted framing, "
              "cluttered ordinary background, flat lighting, mild noise and jpeg compression, unremarkable, "
              "everyday small town western Pennsylvania, ",
              ""),
    "evidence": ("blurry grainy photo taken on an old smartphone in a hurry, low light, motion blur, harsh flash glare, "
                 "heavy noise, badly framed, partly obstructed, unsettling, small town western Pennsylvania at night, ",
                 "sharp focus, clean, "),
}
NEGATIVE = ("professional photography, studio lighting, cinematic, dramatic lighting, bokeh, shallow depth of field, "
            "perfect composition, hdr, stock photo, magazine, "
            "text, words, letters, writing, sign, caption, watermark, logo, brand, face, portrait, close-up of a person, "
            "illustration, painting, cartoon, anime, 3d render, cgi, oversaturated, duplicate objects")

# FLUX: distilled models run at cfg 1 with no negative prompt, so everything is said in plain sentences.
FLUX_STYLES = {
    "phone": ("An ordinary, unremarkable snapshot taken on an old smartphone by someone in a small western "
              "Pennsylvania town. Auto exposure, flat light, slightly tilted framing, a cluttered everyday "
              "background, mild noise and JPEG compression. Not a professional photo. "),
    "evidence": ("A blurry, grainy smartphone photo taken in a hurry at night in a small western Pennsylvania town. "
                 "Low light, motion blur, harsh flash glare, heavy noise, badly framed and partly obstructed. "),
}
# Newspaper photos (social/herald.py). People are fine at a distance in a news photo.
FLUX_STYLES.update({
    "staff": ("A photo by a small-town newspaper's staff photographer in western Pennsylvania: straightforward "
              "composition, available light, slightly soft focus, muted everyday colors, the kind of picture "
              "printed in a local weekly paper. "),
    "archive": ("An old black-and-white photograph from a small-town newspaper archive, scanned from yellowed "
                "newsprint: halftone dots, film grain, faded contrast, small scratches and dust. "),
    "submitted": ("An ordinary phone snapshot a resident mailed in to the local newspaper: auto exposure, "
                  "slightly tilted, cluttered everyday background. "),
})
# Brain Trust (not set in a small town): an ordinary phone photo, and an illustration for news-story posts.
FLUX_STYLES.update({
    "snapshot": ("An ordinary, unremarkable snapshot taken on a smartphone: auto exposure, available light, "
                 "slightly tilted framing, a real cluttered workbench, desk or room in the background, mild noise. "
                 "Not a professional photo. "),
    "illustration": ("A clean editorial illustration for a tech and science news forum: flat shapes, a limited "
                     "color palette, simple geometric forms, soft paper grain, conceptual rather than literal. "
                     "Clearly an illustration, not a photograph. "),
})
STYLES.update({
    "snapshot": ("candid smartphone snapshot, amateur photo, available light, slightly tilted framing, cluttered "
                 "workbench or desk background, mild noise, ", ""),
    "illustration": ("flat editorial illustration, vector art, limited color palette, simple geometric shapes, "
                     "conceptual, paper grain, ", "photo, photograph, photorealistic, "),
})
# Polished still lifes and empty rooms, no people.
FLUX_STYLES["glam"] = ("A polished lifestyle photo of an object or an empty room: flattering warm light, rich color, "
                       "soft background, stylish and a little dramatic. There are no people in the picture. ")
STYLES["glam"] = ("polished lifestyle still life photo, warm flattering light, rich color, no people, ",
                  "person, people, body, skin, nude, nsfw, lingerie, ")
FLUX_ILLUSTRATION_RULES = (" No readable text, letters, logos or brand names. No real, recognizable people: "
                           "any people are simple stylized figures.")
FLUX_NEWS_RULES = (" No readable text, signs, logos or brand names. People only at a distance, from behind or "
                   "in profile; no close-up faces.")
STYLES.update({
    "staff": ("small town newspaper photo, staff photographer, available light, slightly soft, muted colors, "
              "ordinary composition, western Pennsylvania, ", ""),
    "archive": ("old black and white newspaper photograph, scanned newsprint, halftone dots, grain, faded, "
                "scratches, vintage, ", "color, "),
    "submitted": (STYLES["phone"][0], ""),
})

FLUX_RULES = (" No readable text, signs, logos or brand names anywhere in the frame. "
              "No faces visible; any people are seen from behind, far away, or only as hands.")


# ---------------------------------------------------------------- workflows (ComfyUI API format)

def workflow(checkpoint, positive, negative, seed, width, height, steps, cfg):
    """SDXL text-to-image."""
    return {
        "1": {"class_type": "CheckpointLoaderSimple", "inputs": {"ckpt_name": checkpoint}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["1", 1]}},
        "3": {"class_type": "CLIPTextEncode", "inputs": {"text": negative, "clip": ["1", 1]}},
        "4": {"class_type": "EmptyLatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "5": {"class_type": "KSampler", "inputs": {
            "model": ["1", 0], "positive": ["2", 0], "negative": ["3", 0], "latent_image": ["4", 0],
            "seed": seed, "steps": steps, "cfg": cfg, "sampler_name": "dpmpp_2m", "scheduler": "karras",
            "denoise": 1.0}},
        "6": {"class_type": "VAEDecode", "inputs": {"samples": ["5", 0], "vae": ["1", 2]}},
        "7": {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": "kooknet"}},
    }


FLUX_FILES = {
    "unet": "flux-2-klein-4b-fp8.safetensors",
    "clip": "qwen_3_4b.safetensors",
    "vae": "flux2-vae.safetensors",
}


def flux_workflow(positive, seed, width, height, steps=4, files=FLUX_FILES):
    """FLUX.2 [klein] 4B distilled text-to-image (mirrors ComfyUI's official template)."""
    return {
        "1": {"class_type": "UNETLoader", "inputs": {"unet_name": files["unet"], "weight_dtype": "default"}},
        "2": {"class_type": "CLIPLoader", "inputs": {"clip_name": files["clip"], "type": "flux2", "device": "default"}},
        "3": {"class_type": "VAELoader", "inputs": {"vae_name": files["vae"]}},
        "4": {"class_type": "CLIPTextEncode", "inputs": {"text": positive, "clip": ["2", 0]}},
        "5": {"class_type": "ConditioningZeroOut", "inputs": {"conditioning": ["4", 0]}},
        "6": {"class_type": "CFGGuider", "inputs": {"model": ["1", 0], "positive": ["4", 0], "negative": ["5", 0], "cfg": 1.0}},
        "7": {"class_type": "EmptyFlux2LatentImage", "inputs": {"width": width, "height": height, "batch_size": 1}},
        "8": {"class_type": "Flux2Scheduler", "inputs": {"steps": steps, "width": width, "height": height}},
        "9": {"class_type": "RandomNoise", "inputs": {"noise_seed": seed}},
        "10": {"class_type": "KSamplerSelect", "inputs": {"sampler_name": "euler"}},
        "11": {"class_type": "SamplerCustomAdvanced", "inputs": {
            "noise": ["9", 0], "guider": ["6", 0], "sampler": ["10", 0], "sigmas": ["8", 0], "latent_image": ["7", 0]}},
        "12": {"class_type": "VAEDecode", "inputs": {"samples": ["11", 0], "vae": ["3", 0]}},
        "13": {"class_type": "SaveImage", "inputs": {"images": ["12", 0], "filename_prefix": "kooknet_flux"}},
    }


# ---------------------------------------------------------------- FLUX 3 Image Klein
#
# BFL's own ComfyUI workflow (social/workflows/flux3_klein_t2i.json, exported in API format from
# monolith): a Qwen3.5 9B prompt upsampler rewrites the prompt into a detailed caption, then the
# 5.6B distilled model draws it in 16 steps at cfg 1. We fill in the prompt, seed and size.
FLUX3_TEMPLATE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "workflows", "flux3_klein_t2i.json")
FLUX3_VARIANTS = {   # bf16 for monolith; int8 for 8 GB cards (the tower) and GPUs without FP8
    "bf16": {"unet": "flux3-image-klein-bf16.safetensors", "clip": "qwen3vl_4b_bf16.safetensors",
             "upsampler": "qwen3.5_9b_flux3_prompt_upsampler_bf16.safetensors"},
    "int8": {"unet": "flux3-image-klein-int8-convrot.safetensors", "clip": "qwen3vl_4b_int8_convrot.safetensors",
             "upsampler": "qwen3.5_9b_flux3_prompt_upsampler_int8_convrot.safetensors"},
}
FLUX3_FILES = dict(FLUX3_VARIANTS["bf16"])
_flux3_template = None


def flux3_workflow(text, seed, width, height, steps=16, upsample=True, files=FLUX3_FILES):
    global _flux3_template
    if _flux3_template is None:
        with open(FLUX3_TEMPLATE) as f:
            _flux3_template = json.load(f)
    wf = json.loads(json.dumps(_flux3_template))           # fresh copy per photo
    seed %= 2 ** 50
    wf.pop("19", None)                                       # its resolution picker; we set the size directly
    wf["25"]["inputs"].update(width=width, height=height)    # (empty) bounding-box layer
    wf["28"]["inputs"]["value"] = text
    wf["127:116"]["inputs"]["switch"] = upsample
    wf["127:111"]["inputs"]["sampling_mode.seed"] = seed
    wf["127:112"]["inputs"]["clip_name"] = files["upsampler"]
    wf["128:101"]["inputs"]["unet_name"] = files["unet"]
    wf["128:102"]["inputs"]["clip_name"] = files["clip"]
    wf["128:106"]["inputs"].update(width=width, height=height)
    wf["128:107"]["inputs"].update(seed=seed, steps=steps)
    wf["128:132"]["inputs"].update(width=width, height=height)
    wf["9"]["inputs"]["filename_prefix"] = "kooknet_flux3"
    return wf


def flux_text(prompt, style):
    rules = (FLUX_NEWS_RULES if style in ("staff", "archive")
             else FLUX_ILLUSTRATION_RULES if style == "illustration" else FLUX_RULES)
    return FLUX_STYLES.get(style, FLUX_STYLES["phone"]) + prompt.rstrip(".") + "." + rules


def build_post_workflow(engine, prompt, style, seed, width, height, args):
    if engine == "flux3-klein":
        return (flux3_workflow(flux_text(prompt, style), seed, width, height, upsample=args.flux3_upsample),
                FLUX3_FILES["unet"])
    if engine == "flux2-klein":
        return flux_workflow(flux_text(prompt, style), seed, width, height, steps=args.flux_steps), FLUX_FILES["unet"]
    pre, neg_extra = STYLES.get(style, STYLES["phone"])
    negative = neg_extra + NEGATIVE
    if style == "illustration":   # the shared negative bans illustrations; keep only its text/face rules
        negative = neg_extra + "text, words, letters, writing, caption, watermark, logo, brand, realistic face, portrait"
    return workflow(args.checkpoint, pre + prompt, negative, seed=seed, width=width, height=height,
                    steps=args.steps, cfg=args.cfg), args.checkpoint


# ---------------------------------------------------------------- ComfyUI client

def comfy(url, path, data=None):
    req = urllib.request.Request(url + path, data=json.dumps(data).encode() if data is not None else None,
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()


def submit(url, wf):
    return json.loads(comfy(url, "/api/prompt", {"prompt": wf, "client_id": str(uuid.uuid4())}))["prompt_id"]


def wait(url, pid, timeout=900):
    """Wait for a queued prompt to finish; returns its history entry, raises if ComfyUI reported an error."""
    t0 = time.time()
    while time.time() - t0 < timeout:
        hist = json.loads(comfy(url, f"/api/history/{pid}"))
        if pid in hist:
            entry = hist[pid]
            status = entry.get("status", {})
            if status.get("status_str") == "error":
                msgs = [m[1].get("exception_message", "") for m in status.get("messages", []) if m[0] == "execution_error"]
                raise RuntimeError("ComfyUI error: " + ("; ".join(msgs) or "unknown"))
            return entry
        time.sleep(0.5)
    raise TimeoutError("ComfyUI took too long")


def first_image(url, entry):
    for node in entry["outputs"].values():
        for img in node.get("images", []):
            q = urllib.parse.urlencode({"filename": img["filename"], "subfolder": img["subfolder"], "type": img["type"]})
            return comfy(url, f"/api/view?{q}")
    raise RuntimeError(f"ComfyUI finished without an image: {entry.get('status')}")


def render(url, wf, timeout=900):
    return first_image(url, wait(url, submit(url, wf), timeout))


# ---------------------------------------------------------------- FLUX batching
#
# FLUX.2 klein's text encoder (~7.5 GB) and diffusion model (~4 GB) don't fit in 8 GB together.
# One photo at a time means swapping both for every image. Batched: pass 1 encodes every prompt
# (encoder stays on the GPU), pass 2 renders them all (diffusion model stays on the GPU).
# Needs the two small nodes in deploy/tower/comfy_nodes/kooknet_conditioning.

def flux_encode_workflow(text, name, files=FLUX_FILES):
    return {
        "1": {"class_type": "CLIPLoader", "inputs": {"clip_name": files["clip"], "type": "flux2", "device": "default"}},
        "2": {"class_type": "CLIPTextEncode", "inputs": {"text": text, "clip": ["1", 0]}},
        "3": {"class_type": "KooknetSaveConditioning", "inputs": {"conditioning": ["2", 0], "name": name}},
    }


def flux_sample_workflow(name, seed, width, height, steps=4, files=FLUX_FILES):
    wf = flux_workflow("", seed, width, height, steps, files)
    del wf["2"]                       # no text encoder in this pass
    wf["4"] = {"class_type": "KooknetLoadConditioning", "inputs": {"name": name, "delete_after": True}}
    return wf


_batch_ok = None


def flux_batch_ready(url):
    """True if the Kook Net conditioning nodes are installed in ComfyUI (checked once)."""
    global _batch_ok
    if _batch_ok is None:
        try:
            _batch_ok = bool(json.loads(comfy(url, "/api/object_info/KooknetSaveConditioning")))
        except Exception:
            _batch_ok = False
        if not _batch_ok:
            print("NOTE: kooknet_conditioning nodes not found in ComfyUI; rendering FLUX one at a time "
                  "(slower: models swap every image). See deploy/tower/README.md.", flush=True)
    return _batch_ok


def render_flux_batch(url, jobs, timeout=900):
    """jobs: dicts with text, seed, width, height, steps.
    Returns one (png bytes or Exception, seconds) per job, in order. Seconds = the job's share of the
    encoder pass + its own render time."""
    tag = uuid.uuid4().hex[:10]
    names = [f"{tag}_{i}" for i in range(len(jobs))]
    errors = {}
    t0 = time.time()
    enc = {}
    for i, (j, n) in enumerate(zip(jobs, names)):
        try:
            enc[i] = submit(url, flux_encode_workflow(j["text"], n))
        except Exception as e:
            errors[i] = e
    for i, pid in enc.items():
        try:
            wait(url, pid, timeout)
        except Exception as e:
            errors[i] = e
    enc_share = (time.time() - t0) / max(1, len(jobs))

    samp = {}
    for i, (j, n) in enumerate(zip(jobs, names)):
        if i in errors:
            continue
        try:
            samp[i] = submit(url, flux_sample_workflow(n, j["seed"], j["width"], j["height"], j.get("steps", 4)))
        except Exception as e:
            errors[i] = e
    out = []
    t = time.time()
    for i in range(len(jobs)):
        if i in errors:
            out.append((errors[i], enc_share))
            continue
        try:
            png = first_image(url, wait(url, samp[i], timeout))
            out.append((png, enc_share + time.time() - t))
        except Exception as e:
            out.append((e, enc_share))
        t = time.time()
    return out


def chunks(xs, n):
    for i in range(0, len(xs), max(1, n)):
        yield xs[i:i + n]


def comfy_ready(url):
    try:
        comfy(url, "/api/system_stats")
        return True
    except Exception:
        return False


# ---------------------------------------------------------------- database

MIGRATE = """
CREATE TABLE IF NOT EXISTS images (
    post_id BIGINT NOT NULL REFERENCES posts(id) ON DELETE CASCADE,
    mime TEXT NOT NULL, data BYTEA NOT NULL, model TEXT, seconds REAL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now());
ALTER TABLE images ADD COLUMN IF NOT EXISTS variant TEXT NOT NULL DEFAULT 'sdxl';
DO $$ BEGIN
  IF EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'images_pkey'
             AND array_length(conkey, 1) = 1) THEN
    ALTER TABLE images DROP CONSTRAINT images_pkey;
    ALTER TABLE images ADD PRIMARY KEY (post_id, variant);
  ELSIF NOT EXISTS (SELECT 1 FROM pg_constraint WHERE conname = 'images_pkey') THEN
    ALTER TABLE images ADD PRIMARY KEY (post_id, variant);
  END IF;
END $$;
"""


def db_url(world):
    return os.environ.get(f"DATABASE_URL_{world.upper()}") or os.environ["DATABASE_URL"].rstrip("/") + "/" + world


def save_image(conn, post_id, variant, jpg, model, secs):
    with conn.cursor() as cur:
        cur.execute("""INSERT INTO images (post_id, variant, mime, data, model, seconds)
                       VALUES (%s, %s, %s, %s, %s, %s)
                       ON CONFLICT (post_id, variant) DO UPDATE SET mime = EXCLUDED.mime, data = EXCLUDED.data, model = EXCLUDED.model,
                       seconds = EXCLUDED.seconds, created_at = now()""",
                    (post_id, variant, image_mime(), jpg, model, secs))


def size_for(post_id):
    return (1152, 896) if post_id % 3 != 0 else (896, 1152)


def news_size(photo_id):
    return (1216, 832)          # newspaper photos are landscape


def render_posts(items, args, size_fn=None, salt=0):
    """items: (post_id, prompt, style). Yields (post_id, prompt, style, png or Exception, seconds).
    FLUX goes through the two-pass batch when the helper nodes are installed."""
    size_fn = size_fn or size_for
    if args.engine == "flux2-klein" and args.batch > 1 and flux_batch_ready(args.comfy):
        for chunk in chunks(items, args.batch):
            jobs = []
            for pid, prompt, style in chunk:
                w, h = (1216, 832) if style == "illustration" else size_fn(pid)
                jobs.append({"text": flux_text(prompt, style), "seed": pid * 7919 + salt, "width": w, "height": h,
                             "steps": args.flux_steps})
            for (pid, prompt, style), (res, secs) in zip(chunk, render_flux_batch(args.comfy, jobs)):
                yield pid, prompt, style, res, secs
        return
    for pid, prompt, style in items:
        w, h = (1216, 832) if style == "illustration" else size_fn(pid)
        wf, _ = build_post_workflow(args.engine, prompt, style, pid * 7919 + salt, w, h, args)
        t0 = time.time()
        try:
            res = render(args.comfy, wf)
        except Exception as e:
            res = e
        yield pid, prompt, style, res, time.time() - t0


def model_name(args):
    return {"flux2-klein": FLUX_FILES["unet"], "flux3-klein": FLUX3_FILES["unet"]}.get(args.engine, args.checkpoint)


def by_model(rows, models, args):
    """Split claimed photos by their persona's `image_model` (a checkpoint file name, or flux2-klein);
    personas without one use the worker's own settings. Yields (args, rows) so each model loads once."""
    groups = {}
    for post_id, prompt, style, persona_id in rows:
        groups.setdefault(models.get(persona_id), []).append((post_id, prompt, style))
    for model, items in groups.items():
        a = argparse.Namespace(**vars(args))
        if model in ("flux2-klein", "flux3-klein"):
            a.engine = model
        elif model:
            a.engine, a.checkpoint = "sdxl", model
        yield a, items


def run_world(world, args):
    """Queue mode: claim pending photos (a batch at a time for FLUX), render, mark the posts done."""
    done = 0
    with psycopg.connect(db_url(world)) as conn:
        conn.execute(MIGRATE)
        conn.commit()
        while True:
            models = dict(conn.execute("SELECT id, sheet->>'image_model' FROM personas "
                                       "WHERE COALESCE(sheet->>'image_model', '') <> ''").fetchall())
            per_claim = args.batch if args.engine in ("flux2-klein", "flux3-klein") or models else 1
            with conn.cursor() as cur:
                # SKIP LOCKED lets several GPU workers share the queue.
                cur.execute("""UPDATE posts SET image_status = 'rendering'
                               WHERE id IN (SELECT id FROM posts WHERE image_status = 'pending'
                                            ORDER BY id DESC LIMIT %s FOR UPDATE SKIP LOCKED)
                               RETURNING id, image_prompt, COALESCE(image_style, 'phone'), persona_id""", (per_claim,))
                rows = sorted(cur.fetchall(), reverse=True)
                conn.commit()
            if not rows:
                return done
            jobs = ((a, r) for a, items in by_model(rows, models, args) for r in render_posts(items, a))
            for a, (post_id, prompt, style, res, secs) in jobs:
                if isinstance(res, Exception):
                    conn.execute("UPDATE posts SET image_status = 'failed' WHERE id = %s", (post_id,))
                    conn.commit()
                    print(f"[{world}] #{post_id} {model_name(a)} FAILED: {res}", flush=True)
                    continue
                jpg = to_jpeg(res, args.quality)
                save_image(conn, post_id, a.engine, jpg, model_name(a), secs)
                conn.execute("UPDATE posts SET image_status = 'done', image_path = %s WHERE id = %s",
                             (f"/api/image/{world}/{post_id}", post_id))
                conn.commit()
                done += 1
                print(f"[{world}] #{post_id} {model_name(a)} {style} {secs:.1f}s {len(jpg) // 1024} KB  {prompt[:60]}", flush=True)


def run_articles(world, args):
    """Render pending Herald photos (article_photos). Same engine as the post photos."""
    done = 0
    with psycopg.connect(db_url(world)) as conn:
        while True:
            rows = conn.execute("""UPDATE article_photos SET status = 'rendering'
                                   WHERE id IN (SELECT id FROM article_photos WHERE status = 'pending'
                                                ORDER BY article_id DESC, position LIMIT %s FOR UPDATE SKIP LOCKED)
                                   RETURNING id, prompt, style""", (max(1, args.batch),)).fetchall()
            conn.commit()
            if not rows:
                return done
            for pid, prompt, style, res, secs in render_posts(sorted(rows), args, size_fn=news_size, salt=31):
                if isinstance(res, Exception):
                    conn.execute("UPDATE article_photos SET status = 'failed' WHERE id = %s", (pid,))
                    conn.commit()
                    print(f"[{world}] herald photo {pid} FAILED: {res}", flush=True)
                    continue
                jpg = to_jpeg(res, args.quality)
                conn.execute("""UPDATE article_photos SET status = 'done', mime = %s, data = %s, model = %s,
                                seconds = %s WHERE id = %s""", (image_mime(), jpg, model_name(args), secs, pid))
                conn.commit()
                done += 1
                print(f"[{world}] herald photo {pid} {style} {secs:.1f}s {len(jpg) // 1024} KB  {prompt[:60]}", flush=True)


def backfill(world, args):
    """Render an args.engine version of every post photo that doesn't have one yet (newest first)."""
    with psycopg.connect(db_url(world)) as conn:
        conn.execute(MIGRATE)
        conn.commit()
        rows = conn.execute("""SELECT p.id, p.image_prompt, COALESCE(p.image_style, 'phone') FROM posts p
                               WHERE p.image_prompt IS NOT NULL
                               AND NOT EXISTS (SELECT 1 FROM images i WHERE i.post_id = p.id AND i.variant = %s)
                               ORDER BY p.id DESC LIMIT %s""", (args.engine, args.limit)).fetchall()
        print(f"[{world}] {len(rows)} photos to render with {args.engine}", flush=True)
        t_all = time.time()
        ok = 0
        for post_id, prompt, style, res, secs in render_posts(rows, args):
            if isinstance(res, Exception):
                print(f"[{world}] #{post_id} FAILED: {res}", flush=True)
                continue
            jpg = to_jpeg(res, args.quality)
            save_image(conn, post_id, args.engine, jpg, model_name(args), secs)
            conn.execute("UPDATE posts SET image_path = COALESCE(image_path, %s), image_status = 'done' WHERE id = %s",
                         (f"/api/image/{world}/{post_id}", post_id))
            conn.commit()
            ok += 1
            print(f"[{world}] #{post_id} {args.engine} {secs:.1f}s {len(jpg) // 1024} KB", flush=True)
        if ok:
            print(f"[{world}] done: {ok} photos in {time.time() - t_all:.0f}s "
                  f"({(time.time() - t_all) / ok:.1f}s each on average)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--worlds", default="kooknet")
    ap.add_argument("--comfy", default="http://127.0.0.1:8188")
    ap.add_argument("--engine", choices=["sdxl", "flux2-klein", "flux3-klein"], default="sdxl")
    ap.add_argument("--flux3-variant", choices=list(FLUX3_VARIANTS), default="bf16",
                    help="FLUX 3 Image Klein files: bf16 (monolith) or int8 (8 GB cards)")
    ap.add_argument("--flux3-upsample", action=argparse.BooleanOptionalAction, default=True,
                    help="run BFL's prompt upsampler first (recommended; --no-flux3-upsample skips it)")
    ap.add_argument("--checkpoint", default="sd_xl_base_1.0.safetensors", help="SDXL checkpoint")
    ap.add_argument("--steps", type=int, default=24, help="SDXL steps")
    ap.add_argument("--cfg", type=float, default=4.5, help="SDXL cfg: lower = looser, more snapshot-like")
    ap.add_argument("--flux-unet", default=None, help="FLUX diffusion model file (default flux-2-klein-4b-fp8.safetensors)")
    ap.add_argument("--flux-clip", default=None, help="FLUX text encoder file (default qwen_3_4b.safetensors; the 9B model uses qwen_3_8b_fp8mixed.safetensors)")
    ap.add_argument("--flux-steps", type=int, default=4, help="FLUX klein distilled steps")
    ap.add_argument("--batch", type=int, default=16,
                    help="FLUX: prompts per two-pass batch (1 = no batching)")
    ap.add_argument("--quality", type=int, default=85, help="image quality (1-95)")
    ap.add_argument("--format", choices=["webp", "jpeg"], default="webp", help="how photos are stored (default webp)")
    ap.add_argument("--backfill", action="store_true",
                    help="render this engine's version of existing post photos that don't have one, then exit")
    ap.add_argument("--limit", type=int, default=100000, help="max photos per world for --backfill")
    ap.add_argument("--once", action="store_true", help="render everything pending, then exit")
    ap.add_argument("--retry-failed", action="store_true", help="put failed photos back in the queue first")
    args = ap.parse_args()
    if args.flux_unet:
        FLUX_FILES["unet"] = args.flux_unet
    if args.flux_clip:
        FLUX_FILES["clip"] = args.flux_clip
    FLUX3_FILES.update(FLUX3_VARIANTS[args.flux3_variant])
    OUTPUT["format"] = args.format
    worlds = [w.strip() for w in args.worlds.split(",") if w.strip()]

    if args.retry_failed:
        for world in worlds:
            with psycopg.connect(db_url(world)) as c:
                n = c.execute("UPDATE posts SET image_status = 'pending' WHERE image_status IN ('failed', 'rendering')").rowcount
                try:
                    n += c.execute("UPDATE article_photos SET status = 'pending' WHERE status IN ('failed', 'rendering')").rowcount
                except psycopg.errors.UndefinedTable:
                    c.rollback()
                print(f"[{world}] re-queued {n}")

    if args.backfill:
        if not comfy_ready(args.comfy):
            raise SystemExit(f"ComfyUI isn't answering at {args.comfy}; start it first.")
        for world in worlds:
            backfill(world, args)
        return

    while True:
        # Don't claim photos while ComfyUI is down (e.g. still starting after a reboot);
        # otherwise they'd all be marked failed.
        if not comfy_ready(args.comfy):
            if args.once:
                raise SystemExit(f"ComfyUI isn't answering at {args.comfy}; start it first.")
            print(f"waiting for ComfyUI at {args.comfy}...", flush=True)
            time.sleep(15)
            continue
        total = 0
        for world in worlds:
            try:
                total += run_world(world, args)
                try:
                    total += run_articles(world, args)
                except psycopg.errors.UndefinedTable:
                    pass    # no Herald yet in this world
            except (psycopg.errors.UndefinedColumn, psycopg.errors.UndefinedTable):
                print(f"[{world}] no photo tables yet (run the feed test once)", flush=True)
            except psycopg.OperationalError as e:
                print(f"[{world}] database unreachable: {e}", flush=True)
                if args.once:
                    raise
        if args.once:
            break
        if not total:
            time.sleep(10)


if __name__ == "__main__":
    main()
