"""Check a world's personas against its catalog (occupations, interests, neighborhoods).

  py -m social.check_personas kooknet
"""
import sys
from collections import Counter

from .feedtest import load_world


def main():
    name = sys.argv[1] if len(sys.argv) > 1 else "kooknet"
    world, personas = load_world(name)
    cat = world.get("_catalog") or {}
    if not cat:
        print(f"{name} has no catalog.yaml; nothing to check.")
        return
    occ, ints = set(cat.get("occupations", [])), set(cat.get("interests", []))
    hoods = {n["name"] for n in cat.get("neighborhoods", [])}
    core = set(cat.get("core_interests", []))
    limits = cat.get("occupation_limits", {})
    problems, used, jobs = 0, Counter(), Counter()
    for p in personas:
        h = p["handle"]
        def bad(msg):
            nonlocal problems
            problems += 1
            print(f"  @{h}: {msg}")
        if p.get("occupation") not in occ:
            bad(f"occupation {p.get('occupation')!r} is not in the catalog")
        i = p.get("interests") or {}
        if i.get("major") not in ints:
            bad(f"major interest {i.get('major')!r} is not in the catalog")
        for m in i.get("minor") or []:
            if m not in ints:
                bad(f"minor interest {m!r} is not in the catalog")
        if not 1 <= len(i.get("minor") or []) <= 2:
            bad("needs one or two minor interests")
        if not p.get("looks"):
            bad("needs a looks: line (used for their portrait and photos)")
        if p.get("home") not in hoods:
            bad(f"home {p.get('home')!r} is not a catalog neighborhood")
        mine = [i.get("major")] + list(i.get("minor") or [])
        if core and not core & set(mine):
            bad(f"needs one core interest ({' or '.join(sorted(core))})")
        used.update(mine)
        jobs[p.get("occupation")] += 1
    for job, cap in limits.items():
        if jobs[job] > cap:
            problems += 1
            print(f"  too many {job}s: {jobs[job]} (limit {cap})")
    print(f"{len(personas)} personas, {problems} problem(s).")
    print(f"Catalog: {len(occ)} occupations, {len(ints)} interests, {len(hoods)} neighborhoods.")
    shared = [k for k, c in used.items() if c > 1]
    print("Shared interests (overlap):", ", ".join(shared) or "none yet")


if __name__ == "__main__":
    main()
