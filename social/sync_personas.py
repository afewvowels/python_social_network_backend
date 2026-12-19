"""Push personas.yaml to the world's database without generating any posts.
Run after editing persona sheets (e.g. before rendering new portraits).

  py -m social.sync_personas kooknet
"""
import sys

from . import db
from .feedtest import load_world


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "kooknet"
    _, personas = load_world(name)
    conn = db.connect(name)
    db.init_schema(conn)
    ids = db.upsert_personas(conn, personas)
    print(f"Synced {len(ids)} personas to the {name} database.")


if __name__ == "__main__":
    main()
