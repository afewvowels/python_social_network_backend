"""The wire desk: RSS feeds -> one short brief per story -> a persona posts it (Brain Trust).

Once a day (the daily loop runs it at `wire.hour`), the desk:
  1. pulls every feed in worlds/<world>/feeds.yaml (Google News feeds only help rank stories),
  2. groups headlines about the same story (title word overlap),
  3. scores the groups (sources covering it, Google News, HN points, who in the cast reads it,
     freshness), skips anything already covered, and caps stories per desk,
  4. reads the article text from 1-2 sources (trafilatura),
  5. has the model write a ~150-word brief (or skip the story if it's on the skip list),
  6. picks a persona to post it (whose beat it's on) and a few others to reply.
The stories wait in `news_items`; the daily loop posts them through the day.

  py -m social.wire --world braintrust --check-feeds    # is every feed reachable? how many items?
  py -m social.wire --world braintrust --dry-run        # pick and brief today's stories, save nothing
  py -m social.wire --world braintrust                  # today's run (skipped if it already ran)
  py -m social.wire --world braintrust --force          # run again anyway (adds more stories)
"""
import argparse
import calendar
import datetime as dt
import html
import json
import random
import re
import time

import feedparser
import requests
import yaml
from urllib.parse import urlparse

from . import db
from .daily import load_env
from .feedtest import ROOT, emoji_rule, judge_likes, persona_block, pick_shape
from .llm import LLM

# Some sites refuse anything that doesn't look like a browser; this is the usual polite compromise.
UA = "Mozilla/5.0 (compatible; BrainTrustWire/1.0; personal hobby project, one fetch per feed per day)"
HOST_GAP = {"www.reddit.com": 6.0}   # seconds between requests to the same host (Reddit rate-limits hard)
_last_hit: dict[str, float] = {}
_session = requests.Session()        # uses certifi's CA bundle, not the OS store (Windows Python's can be stale)
_session.headers["User-Agent"] = UA

STOP = set("""a an the and or but of to in on at for from by with as is are was were be been being it its this that
these those after before over under into about than then new says say said will would could can may might has have
had not no yes how why what when who which where your you our their his her they them we us he she just more most
amid via vs vs. up out off now first last year years day days week weeks report reports update updates""".split())


def load_feeds(world_name):
    path = ROOT / "worlds" / world_name / "feeds.yaml"
    return yaml.safe_load(path.read_text(encoding="utf-8"))["feeds"]


def tokens(title):
    words = re.findall(r"[a-z0-9][a-z0-9'.+-]*", title.lower())
    return {w.strip(".'") for w in words if len(w) > 2 and w not in STOP}


def strip_tags(s):
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


def entry_time(e):
    for k in ("published_parsed", "updated_parsed"):
        t = e.get(k)
        if t:
            return dt.datetime.fromtimestamp(calendar.timegm(t), dt.timezone.utc)   # feedparser times are UTC
    return dt.datetime.now(dt.timezone.utc)


def fetch_hn_search(key, f, max_age_hours=36):
    """Hacker News keyword search via the official Algolia API (hnrss's search feeds time out a lot).
    Feed config: {type: hn_search, query: llama, points: 50}."""
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=max_age_hours)
    try:
        r = _session.get("https://hn.algolia.com/api/v1/search_by_date", timeout=30, params={
            "query": f["query"], "tags": "story", "hitsPerPage": f.get("max_items", 30),
            "numericFilters": f"points>={f.get('points', 20)},created_at_i>={int(cutoff.timestamp())}"})
    except requests.RequestException as e:
        return [], f"{type(e).__name__}: {str(e)[:80]}"
    if r.status_code >= 400:
        return [], f"HTTP {r.status_code}"
    items = []
    for h in r.json().get("hits", []):
        title = h.get("title") or ""
        items.append({"feed": key, "desk": f["desk"], "role": f.get("role", "read"), "source": f["name"],
                      "title": title, "url": h.get("url") or f"https://news.ycombinator.com/item?id={h['objectID']}",
                      "summary": f"Hacker News, {h.get('points', 0)} points, {h.get('num_comments', 0)} comments",
                      "published": dt.datetime.fromtimestamp(h["created_at_i"], dt.timezone.utc),
                      "points": h.get("points", 0), "toks": tokens(title)})
    return items, None


def fetch_feed(key, f, max_age_hours=36):
    """Returns (items, problem). problem is None when the feed looked fine."""
    if f.get("type") == "hn_search":
        return fetch_hn_search(key, f, max_age_hours)
    host = urlparse(f["url"]).netloc
    try:
        for attempt in range(2):
            wait = HOST_GAP.get(host, 0) - (time.time() - _last_hit.get(host, 0))
            if wait > 0:
                time.sleep(wait)
            r = _session.get(f["url"], timeout=30)
            _last_hit[host] = time.time()
            if r.status_code == 429 and attempt == 0:   # rate-limited: wait as asked (capped) and try once more
                time.sleep(min(float(r.headers.get("Retry-After") or 20), 60))
                continue
            break
    except requests.RequestException as e:
        return [], f"{type(e).__name__}: {str(e)[:80]}"
    if r.status_code >= 400:
        return [], f"HTTP {r.status_code}"
    d = feedparser.parse(r.content)
    if not d.entries:
        return [], f"no entries ({d.get('bozo_exception') or 'empty feed'})"
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=max_age_hours)
    items = []
    for e in d.entries[: f.get("max_items", 30)]:
        when = entry_time(e)
        if when < cutoff:
            continue
        title = strip_tags(e.get("title", ""))
        source = f["name"]
        if f.get("role") == "signal" and " - " in title:   # Google News: "Headline - Publisher"
            title, source = title.rsplit(" - ", 1)
        summary = strip_tags(e.get("summary", ""))[:700]
        m = re.search(r"Points:\s*(\d+)", e.get("summary", "") or "")
        items.append({"feed": key, "desk": f["desk"], "role": f.get("role", "read"), "source": source,
                      "title": title, "url": e.get("link", ""), "summary": summary,
                      "published": when, "points": int(m.group(1)) if m else 0, "toks": tokens(title)})
    return items, None


def jaccard(a, b):
    return len(a & b) / len(a | b) if a and b else 0.0


def cluster(items, threshold=0.38):
    """Group headlines about the same story. Greedy, newest first; good enough for a few hundred titles."""
    groups = []
    for it in sorted(items, key=lambda x: x["published"], reverse=True):
        best, best_s = None, 0.0
        if len(it["toks"]) >= 3:
            for g in groups:
                s = max(jaccard(it["toks"], x["toks"]) for x in g[:6])
                if s > best_s:
                    best, best_s = g, s
        if best is not None and best_s >= threshold:
            best.append(it)
        else:
            groups.append([it])
    return groups


def readers_of(group, personas):
    feeds = {x["feed"] for x in group}
    return [p for p in personas if feeds & set(p.get("beat") or [])]


def score(group, personas):
    read = [x for x in group if x["role"] == "read"]
    if not read:
        return None   # only Google News has it: nothing we can read directly
    sources = {x["source"] for x in group}
    signal = any(x["role"] == "signal" for x in group)
    points = max(x["points"] for x in group)
    newest = max(x["published"] for x in group)
    age_h = (dt.datetime.now(dt.timezone.utc) - newest).total_seconds() / 3600
    return (1.0 * len(sources) + (2.0 if signal else 0) + min(points / 150, 2.0)
            + 0.4 * len(readers_of(group, personas)) - age_h / 24)


def already_covered(conn, days=7):
    rows = conn.execute("""SELECT headline, sources FROM news_items
                           WHERE created_at > now() - make_interval(days => %s)""", (days,)).fetchall()
    urls, toks = set(), []
    for headline, sources in rows:
        toks.append(tokens(headline))
        for s in sources or []:
            urls.add(s.get("url"))
            toks.append(tokens(s.get("title", "")))
    return urls, toks


def read_article(url, fallback, limit=5000):
    try:
        import trafilatura
        raw = trafilatura.fetch_url(url)
        text = trafilatura.extract(raw, include_comments=False, include_tables=False) if raw else None
    except Exception:
        text = None
    return (text or fallback or "")[:limit]


BRIEF_SYSTEM = """You are the wire-desk editor for Brain Trust, a forum of makers, engineers, scientists and
game developers. You turn news articles into short, accurate briefs that forum members will react to.
Use only facts from the source texts. No opinions, no speculation, no invented quotes or numbers.
Reply with ONLY a JSON object."""


def write_brief(llm, model, group, texts, skip_topics):
    sources = "\n\n".join(f"SOURCE {i + 1}: {s['source']} - {s['title']}\n{t}" for i, (s, t) in enumerate(texts))
    others = sorted({x["source"] for x in group} - {s["source"] for s, _ in texts})
    skip = "\n".join(f"- {t}" for t in skip_topics)
    user = (f"{sources}\n\n"
            + (f"Also covered by: {', '.join(others)}\n\n" if others else "")
            + f"Skip the story if it is mainly about any of these:\n{skip}\n\n"
            "Return JSON with these keys:\n"
            '  "skip": true or false,\n'
            '  "skip_reason": short reason if skipped, else "",\n'
            '  "headline": a plain, accurate headline (under 14 words),\n'
            '  "brief": about 120-160 words: what happened, the key facts and numbers, and why it matters,\n'
            '  "question": one open question the story raises, for people to argue about,\n'
            '  "topics": 2-5 short topic tags\n')
    r = llm.chat(model, BRIEF_SYSTEM, user, temperature=0.3, max_tokens=700)
    m = re.search(r"\{.*\}", r.text, re.S)
    if not m:
        raise ValueError(f"no JSON in brief: {r.text[:200]!r}")
    return json.loads(m.group(0)), r.cost


def stems(words):
    return {w[:6] for w in words if len(w) > 3}


def interest_overlap(p, story_stems):
    i = p.get("interests") or {}
    text = " ".join([str(i.get("major", ""))] + list(i.get("minor") or [])) if isinstance(i, dict) else ""
    return len(stems(tokens(text)) & story_stems)


def assign(group, desk, personas, used_leads, rng, n_reactors=3, topics=()):
    """Who posts the story and who's tagged to reply: people whose beat it's on, plus anyone whose
    interests match the story's words and topics (a raymarching story on Hacker News finds the shader nerd)."""
    story = stems(set().union(*(x["toks"] for x in group)) | tokens(" ".join(topics)))
    match = {p["handle"]: interest_overlap(p, story) for p in personas}
    readers = readers_of(group, personas)
    readers += [p for p in personas if match[p["handle"]] >= 1 and p not in readers]
    if not readers:   # nobody reads that exact feed: anyone on the same desk
        readers = [p for p in personas if desk in p.get("_desks", [])] or personas
    readers.sort(key=lambda p: -match[p["handle"]])
    fresh = [p for p in readers if p["handle"] not in used_leads] or readers
    lead = rng.choices(fresh, weights=[float(p.get("activity", 1)) * (1 + 2 * match[p["handle"]])
                                       for p in fresh])[0]
    pool = [p for p in readers if p is not lead]
    pool += [p for p in personas if p not in pool and p is not lead and desk in p.get("_desks", [])]
    reactors = []
    while pool and len(reactors) < n_reactors:
        pick = pool.pop(0 if rng.random() < 0.5 else rng.randrange(len(pool)))
        reactors.append(pick["handle"])
    # Big general stories (the news desk has one reader, Marge): anyone in the cast can chime in,
    # people whose interests touch the story first.
    rest = [p for p in personas if p is not lead and p["handle"] not in reactors]
    rest.sort(key=lambda p: (-match[p["handle"]], rng.random()))
    while rest and len(reactors) < n_reactors:
        reactors.append(rest.pop(0 if match[rest[0]["handle"]] else rng.randrange(len(rest)))["handle"])
    # The skeptic likes to show up on hyped tech/AI/science stories.
    if desk in ("tech", "ai", "science") and rng.random() < 0.3:
        for p in personas:
            if "skeptic" in str(p.get("voice", "")).lower() and p is not lead and p["handle"] not in reactors:
                reactors.append(p["handle"])
                break
    return lead["handle"], reactors


def run_wire(conn, world_name, world, personas, today, llm, dry_run=False, log=print):
    cfg = world.get("wire") or {}
    model = cfg.get("model", "qwen/qwen4-35b-a3b")
    feeds = load_feeds(world_name)
    desk_of = {k: f["desk"] for k, f in feeds.items()}
    for p in personas:
        p["_desks"] = sorted({desk_of[k] for k in p.get("beat") or [] if k in desk_of})

    items = []
    for key, f in feeds.items():
        got, problem = fetch_feed(key, f, cfg.get("max_age_hours", 36))
        if problem:
            log(f"  ! {key}: {problem}")
        items += got
    log(f"Pulled {len(items)} headlines from {len(feeds)} feeds")

    urls, old_toks = already_covered(conn) if conn else (set(), [])
    groups = []
    for g in cluster(items):
        if any(x["url"] in urls for x in g):
            continue
        if any(jaccard(x["toks"], t) >= 0.5 for x in g for t in old_toks):
            continue
        s = score(g, personas)
        if s is not None:
            groups.append((s, g))
    groups.sort(key=lambda t: t[0], reverse=True)
    log(f"{len(groups)} new stories after grouping and dropping what's been covered")

    rng = random.Random(f"{world_name}-wire-{today}")
    want = rng.randint(*cfg.get("stories", [8, 12]))
    per_desk = cfg.get("per_desk", 3)
    desk_count, used_leads, picked, cost = {}, set(), [], 0.0
    tries = 0
    for s, g in groups:
        if len(picked) >= want or tries >= want * 2:
            break
        read = sorted([x for x in g if x["role"] == "read"], key=lambda x: x["published"], reverse=True)
        desk = read[0]["desk"]
        if desk_count.get(desk, 0) >= per_desk:
            continue
        tries += 1
        srcs, seen = [], set()
        for x in read:
            if x["source"] not in seen:
                srcs.append(x)
                seen.add(x["source"])
        srcs = srcs[: cfg.get("read_sources", 2)]
        texts = [(x, read_article(x["url"], x["summary"])) for x in srcs]
        try:
            b, c = write_brief(llm, model, g, texts, cfg.get("skip_topics", []))
        except Exception as e:
            log(f"  ! brief failed for {read[0]['title'][:60]!r}: {e}")
            continue
        cost += c
        sources = [{"name": x["source"], "url": x["url"], "title": x["title"], "feed": x["feed"]}
                   for x in g if x["role"] == "read"]
        if b.get("skip"):
            log(f"  - skipped ({b.get('skip_reason', '')}): {read[0]['title'][:70]}")
            if conn and not dry_run:
                conn.execute("""INSERT INTO news_items (edition, desk, headline, brief, sources, url, status, score, model)
                                VALUES (%s, %s, %s, '', %s, %s, 'skipped', %s, %s)""",
                             (today, desk, read[0]["title"], json.dumps(sources), read[0]["url"], s, model))
            continue
        lead, reactors = assign(g, desk, personas, used_leads, rng, cfg.get("reactors", 3),
                                b.get("topics") or [])
        used_leads.add(lead)
        desk_count[desk] = desk_count.get(desk, 0) + 1
        story = {"desk": desk, "headline": b.get("headline") or read[0]["title"], "brief": b.get("brief", ""),
                 "question": b.get("question"), "topics": b.get("topics") or [], "sources": sources,
                 "url": read[0]["url"], "lead": lead, "reactors": reactors, "score": round(s, 2)}
        picked.append(story)
        log(f"  + [{desk}] {story['headline']}  (score {s:.1f}, {len({x['source'] for x in g})} sources) "
            f"-> @{lead}, replies: {', '.join('@' + h for h in reactors)}")
        if conn and not dry_run:
            conn.execute("""INSERT INTO news_items (edition, desk, headline, brief, question, topics, sources, url,
                                                    lead, reactors, score, model, status)
                            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, 'ready')""",
                         (today, desk, story["headline"], story["brief"], story["question"], json.dumps(story["topics"]),
                          json.dumps(sources), story["url"], lead, json.dumps(reactors), s, model))
    if conn and not dry_run:
        conn.commit()
    log(f"Wire desk done: {len(picked)} stories, briefs cost ${cost:.4f}")
    return picked


def make_news_post(llm, model, world, p, item, personas, by_handle, rng, budget):
    """The lead persona shares a wire story with their own take. Returns a post dict with news_id."""
    system = world["rules"] + "\n\n" + persona_block(p, world.get("_catalog"))
    src = ", ".join(sorted({s["name"] for s in item["sources"]}))
    user = (f"You just read this story ({src}):\n"
            f"Headline: {item['headline']}\nBrief: {item['brief']}\n"
            + (f"Open question: {item['question']}\n" if item.get("question") else "")
            + "\nShare it on Brain Trust with your own take, from your own expertise and interests. "
              "A link card to the article is attached automatically, so don't paste a URL or repeat the "
              f"headline word for word. Stay in character. Never tag yourself (@{p['handle']}).")
    user += f"\nEmoji: {emoji_rule(world, p, rng)}"
    shape = pick_shape(world, p, "post", rng)
    max_tokens = 400
    if shape:
        user += f"\nLength: {shape['say']}"
        max_tokens = int(shape["words"] * 3 + 40)
    try:
        r = llm.chat(model, system, user, temperature=p.get("temperature", 0.9), max_tokens=max_tokens)
    except Exception as e:
        print(f"  ! news post by {p['handle']}: {e}")
        return None
    post = {"id": -1, "author": p["handle"], "name": p["name"], "parent": None, "text": r.text.strip().strip('"'),
            "model": model, "seconds": round(r.seconds, 2), "prompt_tokens": r.prompt_tokens,
            "completion_tokens": r.completion_tokens, "cost": r.cost, "news_id": item["id"],
            "headline": item["headline"], "brief": item["brief"], "reactors": item.get("reactors") or []}
    art = illustrate(llm, model, world, item, rng)
    if art:
        post["image_prompt"], post["image_style"] = art, "illustration"
    post["likes"] = judge_likes(llm, model, world, post, p, personas, by_handle, rng, "none", budget)
    return post


def illustrate(llm, model, world, item, rng):
    """Some story posts get an imagined editorial illustration (rendered later by the GPU tower).
    It's art for the story, never a fake news photo: no real people, no logos, no text."""
    if rng.random() >= (world.get("wire") or {}).get("illustration_chance", 0.6):
        return None
    system = ("You art-direct small editorial illustrations for a tech and science news forum. "
              "You describe one simple, conceptual illustration for an image generator.")
    user = (f"Story: {item['headline']}\n{item['brief']}\n\n"
            "Describe one illustration for this story in one sentence (under 40 words): a clear visual "
            "metaphor or the main object, the setting, and a mood. Rules: no real or recognizable people "
            "(stylized figures only), no logos or brand names, no text, no weapons, injuries or disaster victims. "
            "If the story can't be illustrated within these rules, reply with exactly: NONE")
    try:
        r = llm.chat(model, system, user, temperature=0.8, max_tokens=90)
    except Exception as e:
        print(f"  ! illustration for story {item['id']}: {e}")
        return None
    desc = r.text.strip().strip('"')
    return None if not desc or desc.upper().startswith("NONE") else desc


def check_feeds(world_name):
    feeds = load_feeds(world_name)
    bad = 0
    for key, f in feeds.items():
        items, problem = fetch_feed(key, f, max_age_hours=24 * 14)
        if problem:
            bad += 1
            print(f"  FAIL {key:15} {problem:40} {f.get('url') or f.get('query')}")
        else:
            newest = max(x["published"] for x in items) if items else None
            age = f"{(dt.datetime.now(dt.timezone.utc) - newest).total_seconds() / 3600:.0f}h old" if newest else "-"
            print(f"  ok   {key:15} {len(items):3} items, newest {age}")
    print(f"{len(feeds) - bad}/{len(feeds)} feeds OK")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="braintrust")
    ap.add_argument("--check-feeds", action="store_true")
    ap.add_argument("--dry-run", action="store_true", help="pick and brief stories, save nothing")
    ap.add_argument("--force", action="store_true", help="run even if today's wire already ran")
    ap.add_argument("--date", default=None)
    args = ap.parse_args()
    load_env()
    if args.check_feeds:
        check_feeds(args.world)
        return
    from .feedtest import load_world
    world, personas = load_world(args.world)
    today = dt.date.fromisoformat(args.date) if args.date else dt.date.today()
    conn = None
    try:
        conn = db.connect(args.world)
        db.init_schema(conn)
    except SystemExit:
        if not args.dry_run:
            raise
        print("(no DATABASE_URL: dry run without checking what's been covered)")
    if conn and not args.force and not args.dry_run:
        n = conn.execute("SELECT count(*) FROM news_items WHERE edition = %s", (today,)).fetchone()[0]
        if n:
            print(f"The wire already ran for {today} ({n} items). Use --force to run again.")
            return
    run_wire(conn, args.world, world, personas, today, LLM(), dry_run=args.dry_run)


if __name__ == "__main__":
    main()
