"""Rename a persona's handle in a world's database, keeping their posts, hearts and portraits.
Do this BEFORE syncing a personas.yaml where the handle changed (otherwise the sync makes a new,
empty persona).

  py -m social.rename_persona kooknet gnomewatch_doreen doreen_fusco
"""
import sys

from . import db


def main():
    if len(sys.argv) != 4:
        raise SystemExit("usage: py -m social.rename_persona <world> <old_handle> <new_handle>")
    world, old, new = sys.argv[1:]
    conn = db.connect(world)
    with conn.cursor() as cur:
        cur.execute("SELECT 1 FROM personas WHERE handle = %s", (new,))
        if cur.fetchone():
            raise SystemExit(f"@{new} already exists in {world}; nothing changed.")
        cur.execute("UPDATE personas SET handle = %s WHERE handle = %s", (new, old))
        if cur.rowcount == 0:
            raise SystemExit(f"No @{old} in {world}; nothing changed.")
    conn.commit()
    print(f"Renamed @{old} to @{new} in {world}. Now run: py -m social.sync_personas {world}")


if __name__ == "__main__":
    main()
