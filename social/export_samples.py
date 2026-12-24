"""Export candidate PemNet posts (with their FLUX.2 photos and the posters' avatars) for the town
site's Writers' Room. Writes to a private staging folder; Claude/Keith pick from it by hand.

    py -m social.export_samples                       # -> ..\\nextjs_lower_pemmican_com\\_samples\\pemnet
    py -m social.export_samples --photos 30 --text 20 --out somewhere

Output: samples.json (posts with replies, hearts, handles) + photo_<id>.webp + avatar_<handle>.webp.
"""
import argparse
import io
import json
import os
from pathlib import Path

import psycopg

from social.daily import load_env

ROOT = Path(__file__).resolve().parents[1]


def webp(data, width):
    from PIL import Image
    im = Image.open(io.BytesIO(data)).convert("RGB")
    if im.width > width:
        im = im.resize((width, round(im.height * width / im.width)), Image.LANCZOS)
    out = io.BytesIO()
    im.save(out, "WEBP", quality=82, method=6)
    return out.getvalue()


POST = """
SELECT p.id, pe.handle, pe.name, p.text, p.created_at,
       (SELECT count(*) FROM reactions r WHERE r.post_id = p.id) AS hearts,
       (SELECT count(*) FROM posts c WHERE c.parent_id = p.id) AS replies,
       p.image_prompt
FROM posts p JOIN personas pe ON pe.id = p.persona_id
WHERE p.parent_id IS NULL AND {where}
ORDER BY hearts DESC, replies DESC, p.id DESC LIMIT %s"""


def main():
    load_env()
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="kooknet")
    ap.add_argument("--photos", type=int, default=30, help="top posts that have a FLUX.2 photo")
    ap.add_argument("--text", type=int, default=20, help="top text-only posts")
    ap.add_argument("--out", default=str(ROOT.parent / "nextjs_lower_pemmican_com" / "_samples" / "pemnet"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    url = os.environ["DATABASE_URL"].rstrip("/") + "/" + a.world
    posts, avatars = [], set()
    with psycopg.connect(url) as c:
        with_photo = c.execute(POST.format(where="EXISTS (SELECT 1 FROM images i WHERE i.post_id = p.id AND i.variant = 'flux2-klein')"),
                               (a.photos,)).fetchall()
        text_only = c.execute(POST.format(where="p.image_prompt IS NULL"), (a.text,)).fetchall()
        for row, kind in [(r, "photo") for r in with_photo] + [(r, "text") for r in text_only]:
            pid, handle, name, text, created, hearts, replies, prompt = row
            item = {"id": pid, "kind": kind, "handle": handle, "name": name, "text": text,
                    "date": created.date().isoformat(), "hearts": hearts, "replies": replies}
            if kind == "photo":
                data = c.execute("SELECT data FROM images WHERE post_id = %s AND variant = 'flux2-klein'", (pid,)).fetchone()[0]
                (out / f"photo_{pid}.webp").write_bytes(webp(bytes(data), 1024))
                item["photo"] = f"photo_{pid}.webp"
                item["photo_prompt"] = prompt
            item["top_replies"] = [{"handle": h, "text": t} for h, t in c.execute(
                """SELECT pe.handle, p.text FROM posts p JOIN personas pe ON pe.id = p.persona_id
                   WHERE p.parent_id = %s ORDER BY (SELECT count(*) FROM reactions r WHERE r.post_id = p.id) DESC,
                   p.id LIMIT 3""", (pid,)).fetchall()]
            posts.append(item)
            avatars.add(handle)
            avatars.update(r["handle"] for r in item["top_replies"])
        for h in sorted(avatars):
            row = c.execute("""SELECT po.data FROM portraits po JOIN personas pe ON pe.id = po.persona_id
                               WHERE pe.handle = %s AND po.approved LIMIT 1""", (h,)).fetchone()
            if row:
                (out / f"avatar_{h}.webp").write_bytes(webp(bytes(row[0]), 160))
    (out / "samples.json").write_text(json.dumps(posts, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(posts)} posts ({len(with_photo)} with photos), {len(avatars)} avatars -> {out}")


if __name__ == "__main__":
    main()
