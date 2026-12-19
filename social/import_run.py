"""Load a saved feedtest run (out/<world>-<time>/feed.jsonl) into the world's database.

  py -m social.import_run out\\kooknet-20261218-053425
"""
import argparse
import json
from pathlib import Path

from . import db
from .feedtest import load_world


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("run_dir")
    ap.add_argument("--reasoning", default="none")
    args = ap.parse_args()

    run_dir = Path(args.run_dir)
    world_name = run_dir.name.split("-")[0]
    _, personas = load_world(world_name)
    posts = [json.loads(l) for l in (run_dir / "feed.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    conn = db.connect(world_name)
    db.init_schema(conn)
    ids = db.upsert_personas(conn, personas)
    by_model = {}
    for p in posts:
        by_model.setdefault(p.get("model", "unknown"), []).append(p)
    for model, mposts in by_model.items():
        run_id = db.save_run(conn, model, args.reasoning, mposts, ids, note=f"imported {run_dir.name}")
        print(f"{model}: {len(mposts)} posts saved to {world_name} as run {run_id}")


if __name__ == "__main__":
    main()
