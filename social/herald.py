"""The Lower Pemmican Herald: one newspaper article a day for Kook Net.

  py -m social.herald --world kooknet                  # today's article (skips if one exists)
  py -m social.herald --world kooknet --force          # another one today anyway
  py -m social.herald --world kooknet --section "From the Archive"
  py -m social.herald --world kooknet --assign "The HOA bans inflatable lawn snowmen"
  py -m social.herald --world kooknet --dry-run        # print it, save nothing

Sections follow the weekly schedule in world.yaml (herald.schedule): Monday township news,
Tuesday business, Wednesday community/letters, Thursday unexplained/archive, Friday neighbors,
Saturday sports, Sunday a long read. --section overrides.

Length: 350-500 words most days (herald.daily_words); the Sunday edition gets each section's
longer range (up to 1000). --words overrides; --date 2026-12-20 tries a Sunday.

Steps:
  1. Assignment desk: pick a story from the last few days of Kook Net posts, the world's events
     and the town canon (or Keith's --assign), plus which residents to quote.
  2. Writer: 250-1000 words in Herald house style, quoting real Kook Net residents.
     Copy desk: checks the draft against hard canon (world.yaml herald.facts), the people's sheets and
     itself (names, objects, quote marks), with minimal edits.
  3. Photo desk: 1-2 photos described for the GPU queue (image_worker.py renders them).
  4. The byline persona (or Hannah) posts a link in the feed so the town can react.
"""
import argparse
import datetime as dt
import json
import random
import re

from . import db
from .feedtest import ROOT, judge_likes, load_world, persona_block
from .llm import LLM


def extract_json(text):
    m = re.search(r"(\{.*\}|\[.*\])", text, re.S)
    if not m:
        raise ValueError(f"no JSON in: {text[:200]!r}")
    return json.loads(m.group(1))


def cast_line(p):
    ints = p.get("interests") or {}
    major = ints.get("major") if isinstance(ints, dict) else ""
    return (f"@{p['handle']} = {p['name']}: {p.get('occupation', '')}, lives in {p.get('home', 'town')}; "
            f"into {major}; theory: {p.get('theory', '-')}")


def recent_posts(conn, days=3, limit=40):
    rows = conn.execute(
        """SELECT * FROM (
             SELECT p.id, pe.handle, p.text,
                    (SELECT count(*) FROM reactions r WHERE r.post_id = p.id AND r.kind = 'like') AS hearts,
                    (SELECT count(*) FROM posts c WHERE c.parent_id = p.id) AS replies
             FROM posts p JOIN personas pe ON pe.id = p.persona_id
             WHERE p.parent_id IS NULL AND p.article_id IS NULL AND p.created_at > now() - make_interval(days => %s)
           ) t
           ORDER BY hearts + 2 * replies DESC, id DESC LIMIT %s""", (days, limit)).fetchall()
    return [{"id": r[0], "handle": r[1], "text": r[2], "hearts": r[3], "replies": r[4]} for r in rows]


def recent_headlines(conn, n=20):
    return [r[0] for r in conn.execute(
        "SELECT section || ': ' || headline FROM articles ORDER BY id DESC LIMIT %s", (n,)).fetchall()]


DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def pick_section(cfg, rng, name=None, edition=None):
    sections = cfg["sections"]
    if not name and edition is not None and cfg.get("schedule"):
        todays = cfg["schedule"].get(DAYS[edition.weekday()]) or []
        pool = [s for s in sections if s["name"] in todays]
        if pool:
            return rng.choices(pool, weights=[s.get("weight", 1) for s in pool])[0]
    if name:
        for s in sections:
            if s["name"].lower() == name.lower():
                return s
        raise SystemExit(f"No section {name!r}; choose from: {', '.join(s['name'] for s in sections)}")
    return rng.choices(sections, weights=[s.get("weight", 1) for s in sections])[0]


def assignment_desk(llm, model, world, cfg, section, posts, events, headlines, personas, custom, rng):
    cast = "\n".join(cast_line(p) for p in personas)
    leads = "\n".join(f"[post {p['id']}] @{p['handle']} (♥{p['hearts']}, {p['replies']} replies): {p['text']}"
                      for p in posts) or "(nothing recent)"
    system = cfg["style"] + "\n\nTown canon:\n" + cfg["canon"]
    user = (f"You are the editor of {cfg['name']}, choosing today's one story.\n"
            f"Section: {section['name']} ({section['say']})\n\n")
    if custom:
        user += f"The editor has already assigned this story: {custom}\n\n"
    else:
        user += ("What residents have been posting on Kook Net lately (good story leads; pick something a small "
                 f"paper would actually cover):\n{leads}\n\nTown happenings: {'; '.join(events)}\n\n")
    user += ("Recently published (do NOT repeat these topics):\n" + ("\n".join(headlines) or "(none yet)") + "\n\n"
             f"Residents the paper can quote (use their handles):\n{cast}\n\n"
             "Reply with JSON only:\n"
             '{"story": "one sentence: what happened", "angle": "the deadpan angle that makes it a Herald story", '
             '"sources": ["handle", "handle"], "lead_posts": [post ids it came from, if any]}\n'
             "Use 1-3 sources who would plausibly be involved. For the Letters section, sources is just the one "
             "letter writer.")
    r = llm.chat(model, system, user, temperature=0.9, max_tokens=400, reasoning="none")
    a = extract_json(r.text)
    by_handle = {p["handle"]: p for p in personas}
    a["sources"] = [h.lstrip("@") for h in a.get("sources", []) if h.lstrip("@") in by_handle][:3]
    if not a["sources"]:
        a["sources"] = [rng.choice(personas)["handle"]]
    return a, r


def write_article(llm, model, world, cfg, section, assignment, byline_p, sources, posts, words, edition):
    src_blocks = "\n\n".join(persona_block(p, world.get("_catalog")).replace("You are ", "Resident: ", 1)
                             for p in sources)
    lead_ids = set(assignment.get("lead_posts") or [])
    related = "\n".join(f"@{p['handle']}: {p['text']}" for p in posts if p["id"] in lead_ids) or "(none)"
    system = cfg["style"] + "\n\nTown canon:\n" + cfg["canon"]
    if section["name"] == "Letters":
        who = (f"Write the letter AS this resident, in their own voice, signed at the end with their name and "
               f"neighborhood:\n{persona_block(byline_p, world.get('_catalog'))}\n")
    elif section["name"] == "From the Archive":
        who = (f"Write as {byline_p['name']}, the Herald's volunteer history columnist (meticulous, footnote-minded, "
               f"fond of exact dates), quoting the old Herald where useful. Quote present-day residents only if natural.\n")
    else:
        who = f"Byline: {byline_p['name'] if byline_p else 'Herald Staff'}. Third person, news style.\n"
    user = (f"Edition: {edition:%A, %B} {edition.day}, {edition.year}\nSection: {section['name']}\n"
            f"Story: {assignment['story']}\nAngle: {assignment.get('angle', '')}\n\n{who}\n"
            f"People in the story (quote them in a way that fits their sheet; you may add one or two ordinary "
            f"invented residents for color, with plain names):\n{src_blocks}\n\n"
            f"Kook Net posts the story came from:\n{related}\n\n"
            "Quotes are things people SAID out loud to the reporter: keep their personality and way of talking, "
            "but drop their online posting habits (sign-offs like \"-D\", hashtags, emoji, ALL CAPS, @handles). "
            "Keep each quote to one or two sentences; a paper trims long ramblers with \"...\" or paraphrase. "
            "Attribute facts only to someone who would know them.\n"
            "The resident notes above are private background written by the creators: use them to shape how "
            "people act and talk, but never copy their jokey phrasing into the article as fact (a reporter "
            "wouldn't print \"president of nothing but acts like it\").\n\n"
            f"Length: about {words} words (between {int(words * 0.85)} and {int(words * 1.15)}).\n"
            "Format exactly:\nHEADLINE: <headline, under 14 words, newspaper headline case>\n"
            "DEK: <one-sentence subheadline>\nBODY:\n<paragraphs separated by blank lines, plain text, no markdown, "
            "no subheads>")
    r = llm.chat(model, system, user, temperature=0.85, max_tokens=int(words * 2.2) + 200, reasoning="none")
    return parse_article(r.text), r


def parse_article(raw):
    text = raw.replace("**", "").strip()
    head = re.search(r"HEADLINE:\s*(.+)", text)
    dek = re.search(r"DEK:\s*(.+)", text)
    body = text.split("BODY:", 1)[1] if "BODY:" in text else text
    paras = [re.sub(r"\s+", " ", p).strip() for p in re.split(r"\n\s*\n", body.strip())]
    paras = [p for p in paras if p and not p.startswith(("HEADLINE:", "DEK:", "CHANGES:"))]
    # Drop a stray byline line the writer sometimes puts at the top ("Hannah Szabo", "By Herald Staff").
    while paras and len(paras[0].split()) <= 6 and not re.search(r"[.!?\"”]$", paras[0]):
        paras.pop(0)
    if not head or len(paras) < 3:
        raise ValueError(f"unexpected article format: {text[:300]!r}")
    return {"headline": head.group(1).strip().strip('"'), "dek": dek.group(1).strip() if dek else None,
            "body": "\n\n".join(paras)}


def copy_desk(llm, model, world, cfg, section, article, sources, byline_p):
    """One more pass: check the draft against hard canon, the sheets of the people in it, and itself
    (names, objects, places, quote marks), and fix contradictions with as few changes as possible.
    Returns (article, changes, reply); keeps the draft if the edit looks broken."""
    facts = "\n".join(f"- {f}" for f in cfg.get("facts", []))
    people = "\n".join(cast_line(p) for p in sources + ([byline_p] if byline_p and byline_p not in sources else []))
    system = ("You are the copy editor of a small-town newspaper. You fix errors with the smallest possible "
              "changes and never rewrite the reporter's voice, jokes or structure.")
    user = (f"Town canon (must never be contradicted):\n{facts}\n\nBackground:\n{cfg['canon']}\n\n"
            f"People in the story (names, jobs and neighborhoods must match):\n{people}\n\n"
            f"Draft ({section['name']}):\nHEADLINE: {article['headline']}\nDEK: {article.get('dek') or ''}\n"
            f"BODY:\n{article['body']}\n\n"
            "Fix only these kinds of problems:\n"
            "1. Anything that contradicts the town canon (rewrite just that sentence so it fits).\n"
            "2. Inconsistencies inside the article: the same object, shop, place or person called different "
            "things or described differently in different paragraphs; numbers that change; a source who is "
            "cited one way and then quoted another way.\n"
            "3. Sentences that contradict themselves or don't make sense.\n"
            "4. Broken quotation marks.\n"
            "Keep the length within 5% of the draft. Reply in this exact format:\n"
            "CHANGES: <semicolon-separated list of what you fixed, or NONE>\n"
            "HEADLINE: ...\nDEK: ...\nBODY:\n<paragraphs separated by blank lines>")
    words = len(article["body"].split())
    r = llm.chat(model, system, user, temperature=0.2, max_tokens=int(words * 2.2) + 300, reasoning="none")
    m = re.search(r"CHANGES:\s*(.+)", r.text)
    changes = m.group(1).strip() if m else "?"
    try:
        fixed = parse_article(r.text)
    except ValueError:
        dump = ROOT / "out" / "herald-copydesk-unreadable.txt"
        dump.parent.mkdir(exist_ok=True)
        dump.write_text(r.text, encoding="utf-8")
        return article, f"copy desk reply unreadable; kept the draft (raw reply saved to {dump})", r
    ratio = len(fixed["body"].split()) / max(1, words)
    if not 0.8 <= ratio <= 1.2:
        return article, f"copy desk changed the length too much ({ratio:.0%}); kept the draft", r
    return fixed, changes, r


def photo_desk(llm, model, cfg, section, article, n, rng=None):
    style = section.get("photo", "staff")
    rng = rng or random.Random()
    # Staff photos get a photographer's credit (world.yaml herald.photographers), chosen up front so
    # the photo desk can describe the shot the way that person would take it.
    shooter = None
    if style == "staff" and cfg.get("photographers"):
        pool = cfg["photographers"]
        shooter = rng.choices(pool, weights=[p.get("weight", 1) for p in pool])[0]
    looks = {
        "staff": "taken by the paper's staff photographer: straightforward, available light, ordinary composition",
        "archive": "an old black-and-white photo from the Herald's archive (state the decade), scanned from newsprint",
        "submitted": "a phone snapshot the letter writer sent in with their letter",
    }[style]
    system = ("You are the photo editor of a small-town newspaper. You describe photos for an image generator "
              "and write their captions. Photos: no readable text, signs or logos; no brands; people only at a "
              "distance, from behind or in profile, never a close-up face. Nothing gruesome. The Stranger, if "
              "ever shown, is only an indistinct blurry figure at the very edge of the frame.")
    if shooter and shooter.get("note"):
        looks += f". The photographer is {shooter['credit'].split(' for ')[0].split(' / ')[0]}, {shooter['note']}"
    user = (f"Article ({section['name']}):\nHEADLINE: {article['headline']}\n{article['body'][:3500]}\n\n"
            f"Describe {n} photo(s) for this article, each {looks}. The first is the lead photo. "
            "Each description: one sentence under 45 words, starting with the ONE main subject stated literally "
            "with its count, then the place, then the light and ordinary background details. "
            "Each caption: one newspaper caption sentence (who/what/where, names from the article).\n"
            'Reply with JSON only: [{"description": "...", "caption": "..."}]')
    r = llm.chat(model, system, user, temperature=0.7, max_tokens=500, reasoning="none")
    photos = extract_json(r.text)
    if isinstance(photos, dict):
        photos = [photos]
    credit = (shooter["credit"] if shooter else
              {"staff": "Herald photo", "archive": "Herald archive", "submitted": "Submitted photo"}[style])
    return [{"prompt": p["description"].strip(), "caption": p.get("caption", "").strip(), "style": style,
             "credit": credit} for p in photos[:n] if p.get("description")], r


def promo_post(llm, model, world, cfg, author, article, section):
    system = world["rules"] + "\n\n" + persona_block(author, world.get("_catalog"))
    if section["name"] == "Letters" or author.get("handle") != cfg.get("promo_handle"):
        what = "You just got something published in the Herald. Post about it, proud or defensive, in your own voice."
    else:
        what = "Post a short plug for today's Herald article, in your own voice (tired but professional)."
    opening = article["body"].split("\n\n")[0]
    user = (f"Today's {cfg['name']} {section['name']} piece: \"{article['headline']}\" — {article.get('dek') or ''}\n"
            f"How it opens: {opening}\n"
            "Use the same names for the people, places and things as the article.\n"
            f"{what} Under 35 words. Don't paste a link. Output only the post.")
    r = llm.chat(model, system, user, temperature=0.9, max_tokens=120, reasoning="none")
    return r.text.strip().strip('"'), r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="kooknet")
    ap.add_argument("--model", default="qwen/qwen4-35b-a3b")
    ap.add_argument("--section", default=None, help="force a section (News, Community, Business, ...)")
    ap.add_argument("--assign", default=None, help="assign the story yourself, in a sentence")
    ap.add_argument("--words", type=int, default=None, help="target length (default: drawn from the section's range)")
    ap.add_argument("--photos", type=int, choices=[1, 2], default=None, help="default: 1 or 2 at random")
    ap.add_argument("--date", default=None, help="edition date YYYY-MM-DD (default today)")
    ap.add_argument("--force", action="store_true", help="publish even if today's edition already has an article")
    ap.add_argument("--dry-run", action="store_true", help="print the article, save nothing")
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--no-copy-desk", action="store_true", help="skip the fact-check/consistency pass")
    args = ap.parse_args()

    world, personas = load_world(args.world)
    cfg = world.get("herald")
    if not cfg:
        raise SystemExit(f"{args.world} has no herald: section in world.yaml")
    rng = random.Random(args.seed)
    edition = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    by_handle = {p["handle"]: p for p in personas}

    conn = db.connect(args.world)
    db.init_schema(conn)
    if not args.force and not args.dry_run:
        n = conn.execute("SELECT count(*) FROM articles WHERE edition = %s", (edition,)).fetchone()[0]
        if n:
            print(f"{edition} already has {n} article(s); use --force for another.")
            return
    persona_ids = db.upsert_personas(conn, personas)

    section = pick_section(cfg, rng, args.section, edition)
    posts = recent_posts(conn)
    llm = LLM()
    cost = 0.0

    events = rng.sample(world.get("events", []), min(4, len(world.get("events", []))))
    assignment, r = assignment_desk(llm, args.model, world, cfg, section, posts, events,
                                    recent_headlines(conn), personas, args.assign, rng)
    cost += r.cost or 0
    print(f"[{section['name']}] {assignment['story']}\n  angle: {assignment.get('angle')}\n  sources: {assignment['sources']}")

    sources = [by_handle[h] for h in assignment["sources"]]
    if section["byline"] == "resident":
        byline_p = sources[0]
        byline = f"{byline_p['name']}, {byline_p.get('home', 'Lower Pemmican')}"
    elif section["byline"] in by_handle:
        byline_p = by_handle[section["byline"]]
        byline = (f"By {byline_p['name']}, Herald Staff" if byline_p["handle"] == cfg.get("promo_handle")
                  else f"By {byline_p['name']}, Special to the Herald")
    else:
        byline_p, byline = None, f"By {section['byline']}"
    sunday = edition.weekday() == 6
    word_range = section["words"] if sunday else cfg.get("daily_words", section["words"])
    words = args.words or rng.randint(*word_range)
    print(f"  {'Sunday edition' if sunday else 'daily edition'}: about {words} words")

    article, r = write_article(llm, args.model, world, cfg, section, assignment, byline_p, sources, posts, words, edition)
    cost += r.cost or 0
    copy_changes = "skipped"
    if not args.no_copy_desk:
        article, copy_changes, r = copy_desk(llm, args.model, world, cfg, section, article, sources, byline_p)
        cost += r.cost or 0
    n_photos = args.photos or rng.choice([1, 1, 2])
    photos, r = photo_desk(llm, args.model, cfg, section, article, n_photos, rng)
    cost += r.cost or 0
    wc = len(article["body"].split())

    print(f"\n✏️  copy desk: {copy_changes}")
    print(f"\n{article['headline']}\n{article.get('dek') or ''}\n{byline} · {wc} words\n")
    print(article["body"])
    for i, p in enumerate(photos):
        print(f"\n📷 {i + 1} ({p['style']}, {p['credit']}): {p['prompt']}\n   caption: {p['caption']}")

    promo_author = byline_p if (byline_p and section["byline"] == "resident") else by_handle.get(cfg.get("promo_handle"))
    promo_text, promo_likes = None, []
    if promo_author:
        promo_text, r = promo_post(llm, args.model, world, cfg, promo_author, article, section)
        cost += r.cost or 0
        print(f"\n@{promo_author['handle']}: {promo_text}")
        # Townsfolk heart the promo post like any other post (no heart budget: the paper is a big deal).
        promo_likes = judge_likes(llm, args.model, world, {"id": "promo", "text": promo_text}, promo_author,
                                  personas, by_handle, rng, "none")
        print(f"   ♥ {len(promo_likes)}: {', '.join('@' + h for h in promo_likes) or 'nobody'}")
    print(f"\ncost ${cost:.4f}")
    if args.dry_run:
        return

    with conn.cursor() as cur:
        cur.execute("""INSERT INTO articles (edition, section, headline, dek, body, byline, byline_persona_id, words,
                                             assignment, model, cost)
                       VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                    (edition, section["name"], article["headline"], article.get("dek"), article["body"], byline,
                     persona_ids.get(byline_p["handle"]) if byline_p else None, wc,
                     json.dumps({**assignment, "target_words": words, "copy_desk": copy_changes}), args.model, cost))
        aid = cur.fetchone()[0]
        for i, p in enumerate(photos):
            cur.execute("""INSERT INTO article_photos (article_id, position, prompt, style, caption, credit)
                           VALUES (%s, %s, %s, %s, %s, %s)""", (aid, i, p["prompt"], p["style"], p["caption"], p["credit"]))
        if promo_text:
            cur.execute("""INSERT INTO posts (persona_id, text, model, article_id) VALUES (%s, %s, %s, %s) RETURNING id""",
                        (persona_ids[promo_author["handle"]], promo_text, args.model, aid))
            promo_id = cur.fetchone()[0]
            for h in promo_likes:
                cur.execute("""INSERT INTO reactions (post_id, persona_id, kind) VALUES (%s, %s, 'like')
                               ON CONFLICT DO NOTHING""", (promo_id, persona_ids[h]))
    conn.commit()
    print(f"\nSaved as article {aid} with {len(photos)} photo(s) queued for the GPU tower.")


if __name__ == "__main__":
    main()
