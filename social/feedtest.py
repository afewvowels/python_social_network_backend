"""Feed test: can a model write a believable, varied social feed?

Usage (PowerShell):
  $env:OPENROUTER_API_KEY = "<your key>"
  py -m social.feedtest --world kooknet --models qwen/qwen4-35b-a3b --rounds 3
"""
import argparse
import json
import os
import random
import re
import time
from pathlib import Path

import yaml

from .llm import LLM
from .report import write_report

ROOT = Path(__file__).resolve().parent.parent


def world_dir(name):
    """The world's folder: worlds/<name> here, or in a project folder next to this one
    (../<project>/worlds/<name>), so a world can live outside this repo."""
    here = ROOT / "worlds" / name
    if (here / "world.yaml").exists():
        return here
    found = sorted(p.parent for p in ROOT.parent.glob(f"*/worlds/{name}/world.yaml"))
    if len(found) > 1:
        raise SystemExit(f"World {name!r} is in more than one place: {', '.join(map(str, found))}")
    return found[0] if found else here


def load_world(name):
    d = world_dir(name)
    world = yaml.safe_load((d / "world.yaml").read_text(encoding="utf-8"))
    personas = yaml.safe_load((d / "personas.yaml").read_text(encoding="utf-8"))
    world["_catalog"] = load_catalog(name)
    min_age = world.get("min_age")      # optional: every persona needs an `age` of at least this
    if min_age:
        bad = [p["handle"] for p in personas if type(p.get("age")) is not int or p["age"] < min_age]
        if bad:
            raise SystemExit(f"{name}: these personas need an age of {min_age} or over: {', '.join(bad)}")
    return world, personas


# Emoji scale, 0-4. A per-post roll turns the level into a concrete instruction,
# since models ignore vague "use emoji sparingly" rules (gpt-oss especially).
EMOJI_LEVELS = {
    0: (0.0, "Do not use any emoji."),
    1: (0.2, "You may use at most one emoji."),
    2: (0.5, "Use one or two emoji."),
    3: (0.85, "Use lots of emoji, they're part of your style."),
    # 4 is special: this persona speaks ONLY in emoji code.
    4: (1.0, "Write the whole post ONLY in emoji, as a coded message. No words, letters or numbers."),
}


def emoji_rule(world, persona, rng):
    level = int(persona.get("emoji", world.get("emoji_default", 1)))
    chance, allowed = EMOJI_LEVELS[max(0, min(4, level))]
    if level >= 4:
        return allowed
    return allowed if rng.random() < chance else "Do not use any emoji in this post."


def pick_mode(world, persona, kind, rng):
    """What this post is about (everyday / suspicious / theory), drawn by weight; the persona's
    `kook` level shifts the odds. None if the world has no modes (e.g. Brain Trust)."""
    modes = (world.get("modes") or {}).get(kind)
    if not modes:
        return None
    bias = (world.get("kook_bias") or {}).get(persona.get("kook", "medium"), {})
    weights = [m["weight"] * bias.get(m["name"], 1) for m in modes]
    return rng.choices(modes, weights=weights)[0]


def load_catalog(world_name):
    path = world_dir(world_name) / "catalog.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8")) if path.exists() else {}


def persona_block(p, catalog=None):
    lines = [f"You are @{p['handle']} ({p['name']})."]
    if p.get("occupation"):
        lines.append(f"job: {p['occupation']}")
    ints = p.get("interests")
    if isinstance(ints, dict):
        minor = ", ".join(ints.get("minor") or [])
        lines.append(f"main interest: {ints.get('major')}" + (f"; also into: {minor}" if minor else ""))
    if p.get("heritage"):
        lines.append(f"background: {p['heritage']} (just part of your life; mention only when it naturally comes up)")
    if p.get("home"):
        hood = next((n for n in (catalog or {}).get("neighborhoods", []) if n["name"] == p["home"]), None)
        lines.append(f"lives in: {p['home']}" + (f" ({hood['note']})" if hood else ""))
    for k, v in p.items():
        if k in ("handle", "name", "length", "temperature", "emoji", "kook", "occupation", "interests", "home", "looks", "outfit", "props", "portrait",
                 "heritage", "photos", "hearts_per_post", "portrait_framing", "portrait_negative", "portrait_prompt",
                 "beat", "activity", "search", "image_model") or k.startswith("_"):
            continue
        lines.append(f"{k}: {', '.join(v) if isinstance(v, list) else v}")
    return "\n".join(lines)


def pick_shape(world, persona, kind, rng):
    """How long / what form this post or reply should be: drawn from the world's shapes by weight,
    with the persona's `length` (terse, wordy) shifting the odds. None if the world has no shapes."""
    shapes = (world.get("shapes") or {}).get(kind)
    if not shapes:
        return None
    bias = (world.get("length_bias") or {}).get(persona.get("length"), {})
    weights = [s["weight"] * bias.get(s["name"], 1) for s in shapes]
    return rng.choices(shapes, weights=weights)[0] if sum(weights) > 0 else shapes[0]


def feed_block(posts, n=8):
    recent = posts[-n:]
    if not recent:
        return "(the feed is empty)"
    return "\n".join(f"[{p['id']}] @{p['author']}: {p['text']}" for p in recent)


def affinity(a, b):
    """How likely persona a is to reply to persona b: shared interests and neighborhood."""
    def ints(p):
        i = p.get("interests") or {}
        return {i.get("major")} | set(i.get("minor") or []) if isinstance(i, dict) else set()
    score = 1.0 + 0.6 * len((ints(a) & ints(b)) - {None})
    if a.get("home") and a.get("home") == b.get("home"):
        score += 0.8
    return score


def pick_reply_target(p, posts, by_handle, rng, window=24):
    """Pick a recent post to reply to, favoring people p has something in common with
    and spreading replies out instead of everyone piling onto the newest post."""
    pool = [x for x in posts[-window:] if x["author"] != p["handle"]]
    if not pool:
        return None
    reply_counts = {}
    for x in posts:
        if x["parent"]:
            reply_counts[x["parent"]] = reply_counts.get(x["parent"], 0) + 1
    weights = [affinity(p, by_handle.get(x["author"], {})) / (1 + reply_counts.get(x["id"], 0)) for x in pool]
    return rng.choices(pool, weights=weights)[0]


def clean_text(text, p):
    """Fix common model slips: tagging yourself, and emoji-only personas using words."""
    t = text.strip().strip('"').strip()
    self_tag = "@" + p["handle"]
    while t.lower().startswith(self_tag.lower()):
        t = t[len(self_tag):].lstrip(" :,-").strip()
    return t


def breaks_emoji_only(text):
    return any(ch.isalpha() for ch in text)


def short_bio(p):
    i = p.get("interests") or {}
    ints = ", ".join([i.get("major")] + list(i.get("minor") or [])) if isinstance(i, dict) else ""
    return f"@{p['handle']}: {p.get('occupation', '')}; into {ints}; {str(p.get('voice', ''))[:60]}"


def judge_likes(llm, model, world, post, author, personas, by_handle, rng, reasoning, budget=None):
    """Hearts: offer the post to a handful of townsfolk (weighted toward people with something in
    common with the author) and let the model decide who would actually heart it.
    Only people with hearts left in their budget can see it as a candidate."""
    others = [x for x in personas if x["handle"] != author["handle"]
              and (budget is None or budget.get(x["handle"], 0) > 0)]
    if not others:
        return []
    k = min(len(others), 8)
    weights = [affinity(x, author) for x in others]
    chosen = []
    while len(chosen) < k:
        pick = rng.choices(others, weights=weights)[0]
        if pick not in chosen:
            chosen.append(pick)
    roster = "\n".join(short_bio(x) for x in chosen)
    system = (f"You decide who hearts a post on {world.get('likes_context', 'a small-town social network')}. People heart posts they "
              "relate to, find funny, agree with, or want to support a friend on. Most posts get 0-3 hearts; "
              "a really good or relatable one gets more. People don't heart things they find dumb or annoying.")
    user = (f"Post by @{author['handle']} ({author.get('occupation', '')}):\n{post['text']}\n\n"
            f"Who sees it:\n{roster}\n\n"
            "Reply with ONLY a JSON list of the handles (without @) who heart it, e.g. [\"a\", \"b\"] or [].")
    try:
        r = llm.chat(model, system, user, temperature=0.7, max_tokens=80, reasoning=reasoning)
        m = re.search(r"\[.*?\]", r.text, re.S)
        names = json.loads(m.group(0)) if m else []
        valid = {x["handle"] for x in chosen}
        liked = list(dict.fromkeys(h.lstrip("@") for h in names if isinstance(h, str) and h.lstrip("@") in valid))
        if budget is not None:
            for h in liked:
                budget[h] -= 1
        return liked
    except Exception as e:
        print(f"  ! likes for #{post['id']}: {e}")
        return []


# Photo habit, 0-3: the chance we even ask whether a post comes with a photo.
PHOTO_CHANCE = {0: 0.0, 1: 0.12, 2: 0.3, 3: 0.55}


def always_photo(llm, model, world, post, author, rng, reasoning):
    """For worlds with `photos_every_post: true`: describe a photo for this post, every time.
    The pictures are of things and places, never people. If the model call fails or it describes
    a person anyway, fall back to one of the persona's own props so the post still gets a picture."""
    style = world.get("photo_style", "phone")
    props = [x.strip() for x in str(author.get("props", "")).split(",") if x.strip()] or ["a cup of coffee"]
    system = ("You pick the photo that goes with a social media post and describe it for an image generator. "
              "The photo is always a tasteful still life or an empty place: an object, outfit on a hanger, drink, "
              "food, tool, vehicle, room or view. Never any people or body parts, nothing sexual, no underwear, no "
              "readable text, logos or brands.")
    user = (f"Post by @{author['handle']} ({author.get('occupation', '')}, lives in {author.get('home', 'town')}):\n"
            f"{post['text']}\n\nThings they own: {', '.join(props)}\nTheir colors: {author.get('palette', 'any')}\n\n"
            "Describe one photo that fits the post in one sentence, under 40 words. Start with the ONE main subject "
            "and its count, then where it is, then the light and the colors. Reply with only the description.")
    try:
        r = llm.chat(model, system, user, temperature=0.8, max_tokens=90, reasoning=reasoning)
        desc = " ".join(r.text.split()).strip('"')
        if desc and not desc.upper().startswith("NONE") and not PEOPLE.search(desc):
            return {"prompt": desc, "style": style}
    except Exception as e:
        print(f"  ! image for #{post['id']}: {e}")
    return {"prompt": f"{rng.choice(props)} on a table by a window, warm evening light, "
                      f"{author.get('palette', 'soft colors')}", "style": style}


PEOPLE = re.compile(r"\b(wom[ae]n|m[ae]n|girls?|boys?|child(ren)?|kids?|teens?|person|people|couple|model|she|he|her|his|hands?|fingers?|legs?|"
                    r"lips|face|body|bod(y|ies)|skin|chest|breasts?|cleavage|butt|thighs?|nude|naked|lingerie|"
                    r"underwear|panties|bra|topless|sexy|erotic)\b", re.I)


def judge_image(llm, model, world, post, author, rng, reasoning):
    """Decide whether this post naturally comes with a photo, and if so describe it for the image
    generator. The persona's `photos` habit (0-3) sets how often we ask; the model can still say no."""
    if world.get("photos_every_post"):
        return always_photo(llm, model, world, post, author, rng, reasoning)
    habit = int(author.get("photos", world.get("photos_default", 1)))
    # photo_rate (world.yaml) scales every habit at once; capped so the model still gets the final say.
    chance = min(0.95, PHOTO_CHANCE.get(max(0, min(3, habit)), 0) * float(world.get("photo_rate", 1.0)))
    if rng.random() >= chance:
        return None
    evidence = post.get("mode") == "theory" or "Stranger" in str((author.get("interests") or {}))
    style = "evidence" if evidence and rng.random() < 0.5 else world.get("photo_style", "phone")
    system = ("You decide whether a social media post would naturally include a photo the poster took, "
              "and describe that photo for an image generator. Photos are ordinary phone snapshots of "
              "objects, food, places, pets, weather, scenes, projects on a workbench: no text or signs to read, "
              "no logos or brands, and no recognizable faces (people only from behind, far away, or as hands).")
    look = ("a blurry, grainy, badly framed 'evidence' photo, as if taken in a hurry at night or through a window"
            if style == "evidence" else "a casual, slightly imperfect phone snapshot")
    user = (f"Post by @{author['handle']} ({author.get('occupation', '')}, lives in {author.get('home', 'town')}):\n"
            f"{post['text']}\n\n"
            f"If a photo would NOT naturally go with this post, reply with exactly: NONE\n"
            f"Otherwise describe {look} in one sentence (under 40 words). Start with the ONE main subject, "
            "stated literally with its count (\"a single left boot\", not \"boots\"), then where it is, then the light "
            "and what's messy or ordinary in the background. If the photo is of a screen, paper or printout, "
            "say it's a phone photo OF that screen/paper (glare, angle, fingers at the edge). "
            "Reply with only the description.")
    try:
        r = llm.chat(model, system, user, temperature=0.8, max_tokens=90, reasoning=reasoning)
        desc = r.text.strip().strip('"')
        if not desc or desc.upper().startswith("NONE"):
            return None
        return {"prompt": desc, "style": style}
    except Exception as e:
        print(f"  ! image for #{post['id']}: {e}")
        return None


def make_post(llm, model, world, p, posts, by_handle, personas, rng, reasoning, budget, event=None,
              reply_prob=0.45, likes=True, images=True, post_id=None, target=None):
    """One action by persona p: a reply to something in `posts` or a new post of their own.
    Returns the post dict (not yet added to `posts`), or None if the model call failed.
    `posts` items need id, author, parent, text; `budget` is the heart budget dict (or None).
    `target`: reply to this post (skips the reply roll). Posts with a `brief` (a wire story) give
    repliers the story's facts."""
    system = world["rules"] + "\n\n" + persona_block(p, world.get("_catalog"))
    if target is None and rng.random() < reply_prob:
        target = pick_reply_target(p, posts, by_handle, rng)
    if target:
        thread = [x for x in posts if x["id"] == target["parent"]] + [target] if target["parent"] else [target]
        story = next((x for x in thread if x.get("brief")), None)
        user = (f"This thread is about a news story.\nHeadline: {story['headline']}\nBrief: {story['brief']}\n\n"
                if story else "")
        user += ("Thread:\n" + "\n".join(f"[{x['id']}] @{x['author']}: {x['text']}" for x in thread) + "\n\n"
                f"Write a reply to post [{target['id']}] by @{target['author']}. Stay in character. "
                f"Never tag yourself (@{p['handle']}).")
        parent = target["id"]
        shape = pick_shape(world, p, "reply", rng)
    else:
        # Only a few recent posts for context, so new posts come from the persona's own life
        # instead of echoing whatever the feed is talking about.
        user = f"A few recent posts in town (for context only; don't repeat them):\n{feed_block(posts, n=3)}\n\n"
        if event and rng.random() < world.get("news_chance", 1.0):
            user += f"Today's town news (react to it only if you feel like it): {event}\n"
        user += f"Write a new post about your own life. Stay in character. Never tag yourself (@{p['handle']})."
        parent = None
        shape = pick_shape(world, p, "post", rng)
    max_tokens = 400
    mode = pick_mode(world, p, "reply" if parent else "post", rng)
    if mode:
        user += f"\nWhat to write: {mode['say']}"
    user += f"\nEmoji: {emoji_rule(world, p, rng)}"
    if shape:
        user += f"\nLength: {shape['say']}"
        max_tokens = int(shape["words"] * 3 + 40)   # room to finish; the instruction does the limiting
    try:
        r = llm.chat(model, system, user, temperature=p.get("temperature", 0.95), reasoning=reasoning,
                     max_tokens=max_tokens)
        r.text = clean_text(r.text, p)
        if int(p.get("emoji", 0)) >= 4 and breaks_emoji_only(r.text):
            retry = llm.chat(model, system, user + "\nREMINDER: emoji ONLY. Zero letters or words.",
                             temperature=p.get("temperature", 0.95), reasoning=reasoning, max_tokens=max_tokens)
            retry.text = clean_text(retry.text, p)
            if breaks_emoji_only(retry.text):   # last resort: keep only the non-letter characters
                no_tags = re.sub(r"@\w+", "", retry.text)
                retry.text = "".join(ch for ch in no_tags if not (ch.isalpha() or ch.isdigit())).strip(" ,.;:-—_'\"!?") or "🤐"
            r = retry
    except Exception as e:  # keep going; note the failure
        print(f"  ! {p['handle']}: {e}")
        return None
    post = {"id": post_id if post_id is not None else len(posts) + 1, "author": p["handle"], "name": p["name"],
            "parent": parent, "shape": shape["name"] if shape else None, "mode": mode["name"] if mode else None,
            "text": r.text, "model": model, "seconds": round(r.seconds, 2),
            "prompt_tokens": r.prompt_tokens, "completion_tokens": r.completion_tokens, "cost": r.cost}
    if images and not parent:   # photos go on new posts, not replies
        img = judge_image(llm, model, world, post, p, rng, reasoning)
        if img:
            post["image_prompt"], post["image_style"] = img["prompt"], img["style"]
    if likes:
        post["likes"] = judge_likes(llm, model, world, post, p, personas, by_handle, rng, reasoning, budget)
    return post


def run_model(llm, model, world, personas, rounds, reply_prob, reasoning, rng, likes=True, images=True):
    posts = []
    by_handle = {x["handle"]: x for x in personas}
    # Heart budget: each post or reply a persona makes earns them hearts to hand out
    # (world `hearts_per_post`, overridable per persona), banked up to `hearts_cap`.
    per_post = world.get("hearts_per_post", 5)
    cap = world.get("hearts_cap", 20)
    budget = {x["handle"]: x.get("hearts_per_post", per_post) for x in personas}
    events = list(world.get("events", []))
    for rnd in range(rounds):
        event = events[rnd % len(events)] if events else None
        order = personas[:]
        rng.shuffle(order)
        for p in order:
            post = make_post(llm, model, world, p, posts, by_handle, personas, rng, reasoning, budget, event,
                             reply_prob, likes, images)
            if not post:
                continue
            post["round"] = rnd
            budget[p["handle"]] = min(cap, budget[p["handle"]] + p.get("hearts_per_post", per_post))
            posts.append(post)
            print(f"  [{post['id']}] @{p['handle']}{' ↪' + str(post['parent']) if post['parent'] else ''} "
                  f"({post['shape'] or '-'}, {len(post['text'].split())}w, ♥{len(post.get('likes') or [])}"
                  f"{', 📷' if post.get('image_prompt') else ''}): {post['text'][:80]!r}")
    return posts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="kooknet")
    ap.add_argument("--models", nargs="+", default=["qwen/qwen4-35b-a3b"])
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--reply-prob", type=float, default=0.45)
    ap.add_argument("--reasoning", default="none", choices=["none", "low", "medium", "high"])
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--likes", action=argparse.BooleanOptionalAction, default=True,
                    help="decide who hearts each post (one small extra model call per post)")
    ap.add_argument("--images", action=argparse.BooleanOptionalAction, default=True,
                    help="decide which new posts come with a photo and describe it (rendered later)")
    ap.add_argument("--only", default="", help="comma-separated handles to run (others stay quiet)")
    ap.add_argument("--db", action=argparse.BooleanOptionalAction, default=None,
                    help="save the feed to the world's Postgres database (default: on when DATABASE_URL is set)")
    args = ap.parse_args()

    world, personas = load_world(args.world)
    if args.only:
        wanted = {h.strip().lstrip("@") for h in args.only.split(",") if h.strip()}
        missing = wanted - {p["handle"] for p in personas}
        if missing:
            raise SystemExit(f"Unknown handles: {', '.join(sorted(missing))}")
        personas = [p for p in personas if p["handle"] in wanted]
    print(f"{len(personas)} personas, {args.rounds} rounds (about {args.rounds} posts each)")
    llm = LLM()
    stamp = time.strftime("%Y%m%d-%H%M%S")
    out = ROOT / "out" / f"{args.world}-{stamp}"
    out.mkdir(parents=True, exist_ok=True)

    if args.db is None:
        args.db = bool(os.environ.get("DATABASE_URL") or os.environ.get(f"DATABASE_URL_{args.world.upper()}"))
    print(f"Database saving: {'ON' if args.db else 'OFF (set DATABASE_URL or pass --db)'}")

    conn = persona_ids = None
    if args.db:
        from . import db
        conn = db.connect(args.world)
        db.init_schema(conn)
        persona_ids = db.upsert_personas(conn, personas)
        # The latest Herald story is the first piece of town news, so residents can react to it.
        row = conn.execute("SELECT section, headline FROM articles ORDER BY id DESC LIMIT 1").fetchone()
        if row:
            world["events"] = [f"Today's Herald ({row[0]}): \"{row[1]}\""] + list(world.get("events", []))
            print(f"Town news includes today's Herald: {row[1]}")

    results = {}
    for model in args.models:
        print(f"== {model} ({args.reasoning} reasoning)")
        posts = run_model(llm, model, world, personas, args.rounds, args.reply_prob,
                          args.reasoning, random.Random(args.seed), likes=args.likes, images=args.images)
        results[model] = posts
        with open(out / "feed.jsonl", "a", encoding="utf-8") as f:
            for p in posts:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        if conn:
            run_id = db.save_run(conn, model, args.reasoning, posts, persona_ids, note="feedtest")
            print(f"  saved to {args.world} database as run {run_id}")

    report = write_report(out / "report.html", world, results, args)
    print(f"\nReport: {report}")


if __name__ == "__main__":
    main()
