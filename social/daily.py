"""Daily world loop: the Herald first thing in the morning, then 30-50 posts spread through the day.

Run it every hour (a systemd timer on the Pi, see deploy/pi/). Each run ("tick") works out how far
through the day it is and makes enough posts to catch up with that share of today's target, so the
feed fills in gradually and catches up by itself if the Pi was off for a while.

  python -m social.daily --world kooknet            # one tick (what the timer runs)
  python -m social.daily --world kooknet --status   # today's numbers, no posting

Settings: `daily:` in worlds/<world>/world.yaml. Secrets come from the environment or a .env file in
the repo root (OPENROUTER_API_KEY, DATABASE_URL); keep that file out of git.
"""
import argparse
import datetime as dt
import os
import random
import subprocess
import sys

from . import db
from .feedtest import ROOT, load_world, make_post
from .llm import LLM


def load_env(path=ROOT / ".env"):
    """Minimal .env reader: KEY=VALUE lines; real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def due_by(now, target, start_hour, end_hour):
    """How many of today's posts should exist by `now`, spread evenly over the active hours."""
    day_start = now.replace(hour=start_hour, minute=0, second=0, microsecond=0)
    day_end = now.replace(hour=end_hour, minute=0, second=0, microsecond=0)   # the last tick finishes the day
    if now < day_start:
        return 0
    frac = min(1.0, (now - day_start) / (day_end - day_start))
    return round(target * frac)


def todays_run(conn, today, model):
    note = f"daily {today.isoformat()}"
    row = conn.execute("SELECT id FROM runs WHERE note = %s ORDER BY id LIMIT 1", (note,)).fetchone()
    if row:
        return row[0]
    rid = conn.execute("INSERT INTO runs (model, reasoning, note) VALUES (%s, 'none', %s) RETURNING id",
                       (model, note)).fetchone()[0]
    conn.commit()
    return rid


def recent_feed(conn, hours=48, limit=200):
    rows = conn.execute(
        """SELECT * FROM (SELECT p.id, pe.handle, p.parent_id, p.text FROM posts p
                          JOIN personas pe ON pe.id = p.persona_id
                          WHERE p.created_at > now() - make_interval(hours => %s)
                          ORDER BY p.id DESC LIMIT %s) t ORDER BY id""", (hours, limit)).fetchall()
    return [{"id": r[0], "author": r[1], "parent": r[2], "text": r[3]} for r in rows]


def heart_budget(conn, world, personas, since):
    """Hearts left to give today: earned per post today (plus a starting handful), minus hearts given today."""
    per_post = world.get("hearts_per_post", 5)
    cap = world.get("hearts_cap", 20)
    made = dict(conn.execute("""SELECT pe.handle, count(*) FROM posts p JOIN personas pe ON pe.id = p.persona_id
                                WHERE p.created_at >= %s GROUP BY pe.handle""", (since,)).fetchall())
    given = dict(conn.execute("""SELECT pe.handle, count(*) FROM reactions r JOIN personas pe ON pe.id = r.persona_id
                                 WHERE r.created_at >= %s GROUP BY pe.handle""", (since,)).fetchall())
    return {p["handle"]: max(0, min(cap, p.get("hearts_per_post", per_post) * (1 + made.get(p["handle"], 0))
                                    - given.get(p["handle"], 0))) for p in personas}


def todays_news(conn, world, today, rng):
    row = conn.execute("SELECT section, headline FROM articles WHERE edition = %s ORDER BY id DESC LIMIT 1",
                       (today,)).fetchone()
    news = [f"Today's Herald ({row[0]}): \"{row[1]}\""] if row else []
    news += random.Random(today.toordinal()).sample(world.get("events", []), min(2, len(world.get("events", []))))
    return news


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--world", default="kooknet")
    ap.add_argument("--model", default=None, help="default: daily.model in world.yaml")
    ap.add_argument("--status", action="store_true", help="print today's numbers and exit")
    ap.add_argument("--no-herald", action="store_true")
    ap.add_argument("--now", default=None, help="pretend it's this local time (YYYY-MM-DDTHH:MM), for testing")
    args = ap.parse_args()
    load_env()

    world, personas = load_world(args.world)
    cfg = world.get("daily") or {}
    model = args.model or cfg.get("model", "qwen/qwen4-35b-a3b")
    now = dt.datetime.fromisoformat(args.now) if args.now else dt.datetime.now()
    today = now.date()
    start_hour, end_hour = cfg.get("hours", [8, 23])
    target = random.Random(f"{args.world}-{today}").randint(*cfg.get("posts", [30, 50]))
    due = due_by(now, target, start_hour, end_hour)

    conn = db.connect(args.world)
    db.init_schema(conn)
    persona_ids = db.upsert_personas(conn, personas)
    run_id = todays_run(conn, today, model)
    made = conn.execute("SELECT count(*) FROM posts WHERE run_id = %s", (run_id,)).fetchone()[0]
    has_paper = conn.execute("SELECT count(*) FROM articles WHERE edition = %s", (today,)).fetchone()[0] > 0
    print(f"{now:%Y-%m-%d %H:%M} {args.world}: target {target} posts today, {made} made, {due} due by now; "
          f"Herald {'out' if has_paper else 'not out yet'}", flush=True)
    # End this read before anything else touches the schema: an open transaction here holds locks
    # that the Herald's schema check (a separate process) would wait on forever.
    conn.commit()
    if args.status:
        return

    # 1. The morning paper.
    if not has_paper and not args.no_herald and now.hour >= cfg.get("herald_hour", 7) and "herald" in world:
        cmd = [sys.executable, "-u", "-m", "social.herald", "--world", args.world, "--model", model,
               "--date", today.isoformat()]
        print("Publishing the Herald...", flush=True)
        conn.commit()
        try:
            r = subprocess.run(cmd, cwd=ROOT, timeout=20 * 60)
            if r.returncode:
                print(f"  ! Herald failed (exit {r.returncode}); will retry next tick", flush=True)
        except subprocess.TimeoutExpired:
            print("  ! Herald took over 20 minutes and was stopped; will retry next tick", flush=True)

    # 2. Posts, to catch up with today's schedule.
    todo = min(due - made, cfg.get("max_per_tick", 12))
    if todo <= 0:
        print("Nothing due this tick.", flush=True)
        return
    rng = random.Random()
    by_handle = {p["handle"]: p for p in personas}
    feed = recent_feed(conn)
    midnight = dt.datetime.combine(today, dt.time()).astimezone()   # local midnight (the DB runs on UTC)
    budget = heart_budget(conn, world, personas, midnight)
    news = todays_news(conn, world, today, rng)
    per_post, cap = world.get("hearts_per_post", 5), world.get("hearts_cap", 20)
    llm = LLM()
    last = feed[-1]["author"] if feed else None
    cost = 0.0
    for _ in range(todo):
        pool = [p for p in personas if p["handle"] != last]
        p = rng.choices(pool, weights=[float(x.get("activity", 1)) for x in pool])[0]
        event = news[0] if news and rng.random() < 0.6 else (rng.choice(news) if news else None)
        post = make_post(llm, model, world, p, feed, by_handle, personas, rng, "none", budget, event,
                         cfg.get("reply_prob", 0.45), post_id=-1)
        if not post:
            continue
        post["id"] = db.save_post(conn, run_id, post, persona_ids)
        feed.append(post)
        last = p["handle"]
        cost += post.get("cost") or 0
        budget[p["handle"]] = min(cap, budget[p["handle"]] + p.get("hearts_per_post", per_post))
        print(f"  #{post['id']} @{p['handle']}{' ↪' + str(post['parent']) if post['parent'] else ''} "
              f"♥{len(post.get('likes') or [])}{' 📷' if post.get('image_prompt') else ''}: {post['text'][:70]!r}",
              flush=True)
    print(f"Done: {todo} actions this tick, posts cost ${cost:.4f} (plus hearts/photo judging).", flush=True)


if __name__ == "__main__":
    main()
