"""Postgres access. Connection string from DATABASE_URL_<WORLD> or DATABASE_URL + world name.

PowerShell example (password is in ~/social-db/.env on the Pi):
  $env:DATABASE_URL = "postgresql://social:<password>@pi-postgres-smn.local:5432"
The world name is appended as the database: .../kooknet, .../braintrust
"""
import json
import os
from pathlib import Path

import psycopg

SCHEMA = Path(__file__).with_name("schema.sql")


def connect(world: str) -> psycopg.Connection:
    url = os.environ.get(f"DATABASE_URL_{world.upper()}")
    if not url:
        base = os.environ.get("DATABASE_URL")
        if not base:
            raise SystemExit("Set DATABASE_URL (or DATABASE_URL_<WORLD>) first.")
        url = base.rstrip("/") + "/" + world
    return psycopg.connect(url, autocommit=False)


def init_schema(conn):
    with conn.cursor() as cur:
        cur.execute(SCHEMA.read_text(encoding="utf-8"))
    conn.commit()


def upsert_personas(conn, personas) -> dict[str, int]:
    ids = {}
    with conn.cursor() as cur:
        for p in personas:
            sheet = {k: v for k, v in p.items() if k not in ("handle", "name")}
            cur.execute(
                """INSERT INTO personas (handle, name, sheet) VALUES (%s, %s, %s)
                   ON CONFLICT (handle) DO UPDATE SET name = EXCLUDED.name, sheet = EXCLUDED.sheet
                   RETURNING id""",
                (p["handle"], p["name"], json.dumps(sheet)),
            )
            ids[p["handle"]] = cur.fetchone()[0]
    conn.commit()
    return ids


def save_run(conn, model, reasoning, posts, persona_ids, note=None) -> int:
    """Insert one model's feed; local post ids are remapped to database ids."""
    with conn.cursor() as cur:
        cur.execute("INSERT INTO runs (model, reasoning, note) VALUES (%s, %s, %s) RETURNING id",
                    (model, reasoning, note))
        run_id = cur.fetchone()[0]
        local_to_db = {}
        for p in posts:
            cur.execute(
                """INSERT INTO posts (persona_id, parent_id, text, run_id, model, seconds,
                                      prompt_tokens, completion_tokens, cost,
                                      image_prompt, image_style, image_status)
                   VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
                (persona_ids[p["author"]], local_to_db.get(p["parent"]), p["text"], run_id, model,
                 p.get("seconds"), p.get("prompt_tokens"), p.get("completion_tokens"), p.get("cost"),
                 p.get("image_prompt"), p.get("image_style"), "pending" if p.get("image_prompt") else None),
            )
            local_to_db[p["id"]] = cur.fetchone()[0]
            for h in p.get("likes") or []:
                if h in persona_ids:
                    cur.execute("""INSERT INTO reactions (post_id, persona_id, kind) VALUES (%s, %s, 'like')
                                   ON CONFLICT DO NOTHING""", (local_to_db[p["id"]], persona_ids[h]))
    conn.commit()
    return run_id


def save_post(conn, run_id, post, persona_ids) -> int:
    """Insert one post whose parent (if any) is already a database id; also saves its hearts."""
    with conn.cursor() as cur:
        cur.execute(
            """INSERT INTO posts (persona_id, parent_id, text, run_id, model, seconds,
                                  prompt_tokens, completion_tokens, cost,
                                  image_prompt, image_style, image_status, news_id)
               VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s) RETURNING id""",
            (persona_ids[post["author"]], post.get("parent"), post["text"], run_id, post.get("model"),
             post.get("seconds"), post.get("prompt_tokens"), post.get("completion_tokens"), post.get("cost"),
             post.get("image_prompt"), post.get("image_style"), "pending" if post.get("image_prompt") else None,
             post.get("news_id")))
        pid = cur.fetchone()[0]
        for h in post.get("likes") or []:
            if h in persona_ids:
                cur.execute("""INSERT INTO reactions (post_id, persona_id, kind) VALUES (%s, %s, 'like')
                               ON CONFLICT DO NOTHING""", (pid, persona_ids[h]))
    conn.commit()
    return pid
