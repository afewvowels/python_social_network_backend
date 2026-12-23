"""Create a new world's database and tables, and load its personas (safe to run again).

  py -m social.create_db <world>
"""
import os
import re
import sys

import psycopg
from psycopg import sql

from . import db
from .daily import load_env
from .feedtest import load_world


def main():
    if len(sys.argv) != 2 or not re.fullmatch(r"[a-z][a-z0-9_]*", sys.argv[1]):
        raise SystemExit("Usage: py -m social.create_db <world>")
    name = sys.argv[1]
    load_env()
    _, personas = load_world(name)
    base = os.environ.get("DATABASE_URL")
    if not base:
        raise SystemExit("Set DATABASE_URL first (see README).")
    with psycopg.connect(base.rstrip("/") + "/postgres", autocommit=True) as admin:
        if not admin.execute("SELECT 1 FROM pg_database WHERE datname = %s", (name,)).fetchone():
            admin.execute(sql.SQL("CREATE DATABASE {}").format(sql.Identifier(name)))
            print(f"Created database {name}.")
    with db.connect(name) as conn:
        db.init_schema(conn)
        print(f"{name} is ready with {len(db.upsert_personas(conn, personas))} personas.")


if __name__ == "__main__":
    main()
