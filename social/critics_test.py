"""Critics model test: every LLM on monolith writes the same batch of critic posts about the same
material, then a blind page lets Keith heart and rank them without seeing which model wrote what.

    py -m social.critics_test                                  # Dead Air ep001 + a PemNet digest, all 4 models
    py -m social.critics_test --sources script                 # just the episode script
    py -m social.critics_test --models qwen4,gpt-oss-120b      # just some models
    py -m social.critics_test --resume out\\critics-test-...   # finish a run that stopped (or add models to it)
    py -m social.critics_test --page out\\critics-test-...     # rebuild only the rating page
    py -m social.critics_test --dry-run                        # fake text, to check the page without the box

Needs LLM_BASE_URL (monolith's llama-server, e.g. http://<monolith-ip>:8080/v1) and SWITCHBOARD_URL
(http://<monolith-ip>:8099), in .env or the environment, so each model gets loaded in turn.
The PemNet source also needs DATABASE_URL (it reads the kooknet database).

Writes out/critics-test-<time>/:
  inputs/      the exact material every model saw (frozen, so a resumed run matches)
  results.jsonl  one line per generation (model, critic, task, text, seconds, tokens)
  index.html   the blind rating page: open it in a browser. Ratings save in the browser;
               Export saves them to a file. "Reveal" shows which model wrote what and the totals.
"""
import argparse
import base64
import hashlib
import html
import json
import os
import random
import re
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]
WORLD = ROOT / "worlds" / "critics"
SHOW = ROOT.parent / "llm_show_concept"
DEFAULT_SCRIPT = SHOW / "episodes" / "ep001" / "08_final_script.md"
DEFAULT_BIBLE = SHOW / "bible" / "show_bible.md"

# Names the switchboard knows (switchboard.json llm.models / aliases). gpt-oss goes by its long name
# so social/llm.py gives it reasoning room (it always thinks).
DEFAULT_MODELS = "qwen4,styletune,inkling,gpt-oss-120b"

# Which critics write a full review of which source; every critic writes a hot take on every source.
REVIEWERS = {
    "script": ["vivian_ashcombe", "hal_on_the_dial"],   # the TV critic, and the radio veteran (it's a show about radio)
    "pemnet": ["benny_binges", "the_ledger"],           # the PemNet superfan, and the continuity cop
}
SOURCE_LABELS = {
    "script": "Dead Air ep001 (script)",
    "pemnet": "PemNet digest",
}
SOURCE_INTROS = {
    "script": "You just watched the first episode of the TV sitcom Dead Air, \"Tomorrow's Delia\". "
              "Below is the show's premise and the full shooting script, which is what aired.",
    "pemnet": "You just caught up on this week of PemNet, the Lower Pemmican community site everyone calls "
              "Kook Net. Below is this week's digest: the top posts with their best replies, a few random "
              "posts from the feed, and the latest Herald headlines.",
}


# ---------------------------------------------------------------- inputs

def load_env():
    path = ROOT / ".env"
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def section(md: str, heading: str) -> str:
    """The text under '## heading' up to the next '## '."""
    m = re.search(rf"^## {re.escape(heading)}\s*$(.*?)(?=^## |\Z)", md, re.M | re.S)
    return m.group(1).strip() if m else ""


def script_input(script_path: Path, bible_path: Path) -> str:
    md = script_path.read_text(encoding="utf-8")
    title = md.splitlines()[0].lstrip("# ").strip()
    start = md.find("## COLD OPEN")       # drop the production notes above the script itself
    body = md[start:] if start >= 0 else md
    premise = ""
    if bible_path.exists():
        premise = section(bible_path.read_text(encoding="utf-8"), "Premise")
        if len(premise) > 1800:
            premise = premise[:1800].rsplit("\n", 1)[0]
    parts = [f"SHOW: {title}"]
    if premise:
        parts.append("PREMISE:\n" + premise)
    parts.append("SCRIPT:\n" + body.strip())
    return "\n\n".join(parts)


# Wrapped in a subquery: Postgres can't use the hearts/replies aliases inside an ORDER BY expression.
TOP_POSTS = """
SELECT * FROM (
  SELECT p.id, pe.handle, pe.name, p.text, p.image_prompt,
         (SELECT count(*) FROM reactions r WHERE r.post_id = p.id) AS hearts,
         (SELECT count(*) FROM posts c WHERE c.parent_id = p.id) AS replies
  FROM posts p JOIN personas pe ON pe.id = p.persona_id
  WHERE p.parent_id IS NULL AND p.created_at > now() - make_interval(days => %s::int)
) t
ORDER BY {order} LIMIT %s"""


def pemnet_input(days: int, top: int, extra: int) -> str:
    import psycopg
    url = os.environ.get("DATABASE_URL_KOOKNET") or (os.environ.get("DATABASE_URL", "").rstrip("/") + "/kooknet")
    if url == "/kooknet":
        raise SystemExit("The PemNet source needs DATABASE_URL (or use --pemnet-file, or --sources script).")

    def fmt(row, c):
        pid, handle, name, text, photo, hearts, replies = row
        line = f"{name} (@{handle}) · {hearts} hearts, {replies} replies\n{text.strip()}"
        if photo:
            line += f"\n[photo: {photo.strip()[:160]}]"
        for h, n, t in c.execute(
                """SELECT pe.handle, pe.name, p.text FROM posts p JOIN personas pe ON pe.id = p.persona_id
                   WHERE p.parent_id = %s
                   ORDER BY (SELECT count(*) FROM reactions r WHERE r.post_id = p.id) DESC, p.id LIMIT 3""",
                (pid,)).fetchall():
            line += f"\n    ↳ {n} (@{h}): {t.strip()}"
        return line

    with psycopg.connect(url) as c:
        best = c.execute(TOP_POSTS.format(order="hearts + 2 * replies DESC, id DESC"), (days, top)).fetchall()
        seen = {r[0] for r in best}
        rand = [r for r in c.execute(TOP_POSTS.format(order="random()"), (days, extra + len(best))).fetchall()
                if r[0] not in seen][:extra]
        herald = c.execute("SELECT headline, dek FROM articles ORDER BY edition DESC, id DESC LIMIT 3").fetchall()
        parts = ["TOP POSTS THIS WEEK"] + [fmt(r, c) for r in best]
        if rand:
            parts += ["", "A FEW RANDOM POSTS FROM THE FEED"] + [fmt(r, c) for r in rand]
    if herald:
        parts += ["", "LATEST FROM THE LOWER PEMMICAN HERALD"] + [f"- {h}" + (f": {d}" if d else "") for h, d in herald]
    if not best:
        raise SystemExit(f"No PemNet posts in the last {days} days; try --days 30.")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- prompts

def persona_brief(p: dict) -> str:
    lines = [f"You are {p['name']} (@{p['handle']}), {p.get('archetype', 'a critic')} on The Balcony."]
    for key, label in [("voice", "Voice"), ("rating", "Your rating style"), ("loves", "You love"),
                       ("hates", "You can't stand"), ("pet_peeves", "Pet peeves"),
                       ("guilty_pleasure", "Guilty pleasure"), ("favorite", "Favorite"),
                       ("grudge", "Grudge"), ("life", "About you")]:
        v = p.get(key)
        if v:
            lines.append(f"{label}: {'; '.join(v) if isinstance(v, list) else v}")
    if p.get("rival"):
        lines.append(f"Your rival critic: @{p['rival']}")
    beat = p.get("beat")
    lines.append("Your beat: everything" if beat == "all" else f"Your beat: {beat}"
                 + (f" (also {p['also_covers']})" if p.get("also_covers") else ""))
    return "\n".join(lines)


def build_jobs(personas, tasks, sources):
    jobs = []
    for src in sources:
        for p in personas:
            jobs.append({"id": f"{src}:{p['handle']}:hot_take", "source": src, "critic": p["handle"], "task": "hot_take"})
        for h in REVIEWERS.get(src, []):
            if any(p["handle"] == h for p in personas):
                jobs.append({"id": f"{src}:{h}:review", "source": src, "critic": h, "task": "review"})
    return jobs


def prompts(job, world, by_handle, inputs):
    # Same system prompt for every critic on a source, so llama-server can reuse the cached prefix.
    system = (world["rules"].strip() + "\n\n" + SOURCE_INTROS[job["source"]]
              + "\n\n=== MATERIAL ===\n" + inputs[job["source"]] + "\n=== END OF MATERIAL ===")
    t = world["tasks"][job["task"]]
    p = by_handle[job["critic"]]
    length = {"terse": " Keep it on the short side.", "wordy": " You can run a little long."}.get(p.get("length"), "")
    user = (persona_brief(p) + f"\n\nTask: {t['say']} About {t['words']} words.{length}"
            + "\nWrite the post now, in your voice.")
    return system, user, t["words"]


def served_model(base: str) -> str:
    """What llama-server says it has loaded (its /v1/models id is the model file), or ''."""
    import urllib.request
    try:
        with urllib.request.urlopen(base.rstrip("/") + "/models", timeout=10) as r:
            data = json.loads(r.read())
        ids = [m.get("id", "") for m in data.get("data", [])]
        return ", ".join(i for i in ids if i)
    except Exception:
        return ""


THINK = re.compile(r"<think>.*?</think>", re.S)


def clean(text: str) -> str:
    text = THINK.sub("", text or "")
    text = re.sub(r"^(post|hot take|review)\s*:\s*", "", text.strip(), flags=re.I)
    text = text.strip()
    if len(text) > 1 and text[0] == text[-1] == '"' and text.count('"') == 2:   # only a wrapping pair of quotes
        text = text[1:-1].strip()
    return text


class FakeLLM:
    """--dry-run: canned text so the page can be checked without the box."""
    def chat(self, model, system, user, temperature=0.9, max_tokens=400, reasoning="none"):
        from types import SimpleNamespace
        rnd = random.Random(hash((model, user)))
        words = rnd.randint(25, max(30, max_tokens // 3))
        text = " ".join(rnd.choice("the episode lands its quiet beat Tuck card drawer clock toaster "
                                   "mayonnaise Delia caller silence verdict honestly brilliant tired".split())
                        for _ in range(words)).capitalize() + "."
        return SimpleNamespace(text=text, seconds=rnd.uniform(2, 30), prompt_tokens=3000, completion_tokens=words * 2)


# ---------------------------------------------------------------- run

def run(args):
    load_env()
    world = yaml.safe_load((WORLD / "world.yaml").read_text(encoding="utf-8"))
    personas = yaml.safe_load((WORLD / "personas.yaml").read_text(encoding="utf-8"))
    if args.critics:
        keep = {c.strip() for c in args.critics.split(",")}
        personas = [p for p in personas if p["handle"] in keep]
    by_handle = {p["handle"]: p for p in personas}

    if args.resume:
        out = Path(args.resume)
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        sources = meta["sources"]
        models = [m.strip() for m in (args.models or ",".join(meta["models"])).split(",") if m.strip()]
        meta["models"] = list(dict.fromkeys(meta["models"] + models))
    else:
        out = ROOT / "out" / time.strftime("critics-test-%Y%m%d-%H%M%S")
        (out / "inputs").mkdir(parents=True)
        sources = [s.strip() for s in args.sources.split(",") if s.strip()]
        models = [m.strip() for m in args.models.split(",") if m.strip()]
        meta = {"run": out.name, "sources": sources, "models": models, "created": time.strftime("%Y-%m-%d %H:%M"),
                "temperature": args.temperature, "dry_run": args.dry_run}
        for s in sources:
            if s == "script":
                text = script_input(Path(args.script), Path(args.bible))
            elif s == "pemnet":
                text = (Path(args.pemnet_file).read_text(encoding="utf-8") if args.pemnet_file
                        else pemnet_input(args.days, args.top, args.random))
            else:
                raise SystemExit(f"Unknown source {s!r} (script, pemnet)")
            (out / "inputs" / f"{s}.txt").write_text(text, encoding="utf-8")
    (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
    inputs = {s: (out / "inputs" / f"{s}.txt").read_text(encoding="utf-8") for s in sources}

    jobs = build_jobs(personas, world["tasks"], sources)
    results_path = out / "results.jsonl"
    done = set()
    if results_path.exists():
        for line in results_path.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            if r.get("text"):
                done.add((r["model"], r["job"]))

    base = ""
    if args.dry_run:
        llm = FakeLLM()
    else:
        base = args.llm or os.environ.get("LLM_BASE_URL")
        if not base:
            raise SystemExit("Set LLM_BASE_URL to monolith's llama-server (http://<monolith-ip>:8080/v1), "
                             "or pass --llm.")
        if args.switchboard:
            os.environ["SWITCHBOARD_URL"] = args.switchboard
        if not os.environ.get("SWITCHBOARD_URL"):
            print("Note: SWITCHBOARD_URL isn't set, so the models won't be swapped for you. "
                  "Every request goes to whichever model is loaded.")
        from .llm import LLM
        llm = LLM(base_url=base, api_key="local")

    print(f"{len(jobs)} posts x {len(models)} models -> {out}", flush=True)
    served_by = dict(meta.get("served", {}))      # requested model -> what the server says it has loaded
    for model in models:
        todo = [j for j in jobs if (model, j["id"]) not in done]
        if not todo:
            continue
        print(f"\n== {model}: {len(todo)} to write", flush=True)
        for i, job in enumerate(todo, 1):
            if i == 2 and not args.dry_run:
                # The first request made the switchboard load this model; now check it really did.
                served = served_model(base)
                print(f"  server reports: {served or '(unknown)'}", flush=True)
                clash = [m for m, s in served_by.items() if s and s == served and m != model]
                if clash:
                    raise SystemExit(f"\nThe server is still serving the same file as {clash[0]} ({served}). "
                                     "The swap didn't happen (is something else holding port 8080?). Stopping.")
                served_by[model] = served
                meta["served"] = served_by
                (out / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
            system, user, words = prompts(job, world, by_handle, inputs)
            rec = {"model": model, "job": job["id"], **job}
            try:
                r = llm.chat(model, system, user, temperature=args.temperature, max_tokens=words * 2 + 200)
                text = clean(r.text)
                if not text:   # a model that thinks first can spend the whole budget; try once with more room
                    r = llm.chat(model, system, user, temperature=args.temperature, max_tokens=words * 8 + 2000)
                    text = clean(r.text)
                rec.update(text=text, seconds=round(r.seconds, 1), prompt_tokens=r.prompt_tokens,
                           completion_tokens=r.completion_tokens, error=None if text else "empty reply")
            except Exception as e:
                rec.update(text="", error=str(e)[:300])
            with results_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            status = rec["error"] or f"{len(rec['text'].split())} words, {rec.get('seconds', 0):.0f}s"
            print(f"  [{i}/{len(todo)}] {job['id']}: {status}", flush=True)
        write_page(out, world, personas)   # rewritten after every model, so it can be opened early
    write_page(out, world, personas)
    print(f"\nOpen: {out / 'index.html'}")


# ---------------------------------------------------------------- blind page

def write_page(out: Path, world=None, personas=None):
    meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
    if personas is None:
        personas = yaml.safe_load((WORLD / "personas.yaml").read_text(encoding="utf-8"))
    by_handle = {p["handle"]: p for p in personas}
    latest = {}
    for line in (out / "results.jsonl").read_text(encoding="utf-8").splitlines() if (out / "results.jsonl").exists() else []:
        r = json.loads(line)
        if r.get("text") or (r["model"], r["job"]) not in latest:
            latest[(r["model"], r["job"])] = r      # a later success replaces an earlier error

    groups, key = {}, {}
    for (model, job_id), r in sorted(latest.items(), key=lambda kv: (kv[0][1], kv[0][0])):
        if not r.get("text"):
            continue
        # Stable per post, so ratings saved in the browser survive the page being rebuilt as models finish.
        token = base64.urlsafe_b64encode(hashlib.sha256(f"{meta['run']}|{model}|{job_id}".encode()).digest()[:9]).decode()
        key[token] = {"model": model, "seconds": r.get("seconds"), "tokens": r.get("completion_tokens")}
        g = groups.setdefault(job_id, {"id": job_id, "source": r["source"], "task": r["task"], "critic": r["critic"],
                                       "items": []})
        g["items"].append({"id": token, "text": r["text"]})
    glist = []
    for g in groups.values():
        g["items"].sort(key=lambda it: it["id"])
        random.Random(meta["run"] + g["id"]).shuffle(g["items"])
        p = by_handle.get(g["critic"], {"name": g["critic"], "handle": g["critic"]})
        g.update(name=p["name"], archetype=p.get("archetype", ""), source_label=SOURCE_LABELS.get(g["source"], g["source"]),
                 task_label={"hot_take": "Hot take", "review": "Review"}.get(g["task"], g["task"]))
        glist.append(g)
    glist.sort(key=lambda g: g["id"])
    random.Random(meta["run"]).shuffle(glist)
    glist.sort(key=lambda g: (meta["sources"].index(g["source"]) if g["source"] in meta["sources"] else 9))

    data = {"run": meta["run"], "created": meta.get("created"), "dry_run": meta.get("dry_run"),
            "groups": glist}
    # The model names are only decoded when Keith presses Reveal.
    sealed = base64.b64encode(json.dumps(key)[::-1].encode()).decode()
    page = (PAGE.replace("__DATA__", json.dumps(data, ensure_ascii=False).replace("</", "<\\/"))
                .replace("__SEALED__", sealed)
                .replace("__TITLE__", html.escape(f"Critics model test · {meta['run']}")))
    (out / "index.html").write_text(page, encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>__TITLE__</title>
<style>
:root{--bg:#141519;--card:#1e2027;--line:#30333d;--text:#e9e9ee;--dim:#9a9dab;--accent:#f0b84a;--heart:#ff6b81;--good:#7fd1a0}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--text);font:15px/1.5 system-ui,-apple-system,Segoe UI,sans-serif}
header{position:sticky;top:0;z-index:5;background:rgba(20,21,25,.96);border-bottom:1px solid var(--line);padding:12px 20px}
header h1{font-size:17px;margin:0 0 6px}.bar{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
button,select{font:inherit;color:var(--text);background:#262933;border:1px solid var(--line);border-radius:8px;padding:5px 11px;cursor:pointer}
button:hover{border-color:#555a68}button.on{background:var(--accent);color:#141519;border-color:var(--accent)}
.progress{color:var(--dim);font-size:13px;margin-left:auto}
main{max-width:1500px;margin:0 auto;padding:18px 20px 80px}
.group{margin:0 0 34px}.ghead{display:flex;flex-wrap:wrap;gap:10px;align-items:baseline;margin-bottom:10px}
.ghead h2{font-size:17px;margin:0}.tag{font-size:12px;color:var(--dim);border:1px solid var(--line);border-radius:99px;padding:1px 9px}
.tag.src{color:var(--accent);border-color:#5b4a26}.done .ghead h2::after{content:" ✓";color:var(--good)}
.cards{display:grid;grid-template-columns:repeat(auto-fill,minmax(300px,1fr));gap:12px}
.card{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:14px 14px 10px;display:flex;flex-direction:column}
.card.liked{border-color:#7a3a46}.card.r1{box-shadow:0 0 0 2px var(--accent) inset}
.letter{font-weight:700;color:var(--dim);font-size:13px}.text{white-space:pre-wrap;margin:6px 0 12px;flex:1}
.actions{display:flex;gap:6px;align-items:center;flex-wrap:wrap;border-top:1px solid var(--line);padding-top:9px}
.heart{font-size:16px;padding:3px 10px}.heart.on{background:#3a1f26;border-color:var(--heart);color:var(--heart)}
.rank{padding:3px 9px;font-size:13px;color:var(--dim)}.rank.on{background:var(--accent);color:#141519;border-color:var(--accent)}
.model{display:none;font-size:13px;font-weight:600;color:#141519;background:var(--good);border-radius:99px;padding:1px 10px;margin-left:6px}
button.reveal{border-color:var(--good);color:var(--good);font-weight:600}button.reveal.on{background:var(--good);color:#141519}
.revealed .model{display:inline-block}.meta2{display:none;color:var(--dim);font-size:12px}.revealed .meta2{display:inline}
.note{width:100%;margin-top:8px;background:#191b21;color:var(--text);border:1px solid var(--line);border-radius:8px;padding:6px 9px;font:inherit;font-size:13px}
#results{display:none;background:var(--card);border:1px solid var(--line);border-radius:12px;padding:16px 18px;margin-bottom:28px}
.revealed #results{display:block}table{border-collapse:collapse;width:100%;font-size:14px;margin:6px 0 14px}
th,td{text-align:right;padding:6px 10px;border-bottom:1px solid var(--line)}th:first-child,td:first-child{text-align:left}
th{color:var(--dim);font-weight:500}tr.best td{color:var(--accent);font-weight:600}
.help{color:var(--dim);font-size:13px;margin:0 0 18px}.hidden{display:none}
.dry{background:#3a2a12;color:var(--accent);padding:6px 10px;border-radius:8px;margin-bottom:14px;font-size:13px}
</style></head><body>
<header><h1>__TITLE__</h1><div class="bar" id="bar"></div></header>
<main>
<p class="help">Each group is one critic's post written by each model from the same prompt, in shuffled order.
Heart any post you like (as many as you want), and rank the group 1st, 2nd, 3rd… when you have an opinion.
Your ratings save in this browser; use <b>Export</b> to keep a copy. Press <b>Reveal models</b> when you're done:
each post gets its model's name, and the totals appear at the top.</p>
<div id="results"></div>
<div id="groups"></div>
</main>
<script>
const DATA = __DATA__;
const SEALED = "__SEALED__";
const STORE = "critics-test:" + DATA.run;
let S = load();
let filter = {source: "all", task: "all", unrated: false};
function load(){ try { return JSON.parse(localStorage.getItem(STORE)) || {likes:{}, ranks:{}, notes:{}, revealed:false}; }
                 catch(e){ return {likes:{}, ranks:{}, notes:{}, revealed:false}; } }
function save(){ try { localStorage.setItem(STORE, JSON.stringify(S)); } catch(e){} render(); }
function key(){ return JSON.parse(atob(SEALED).split("").reverse().join("")); }
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));
const LETTERS = "ABCDEFGHIJ";
const ORD = ["1st","2nd","3rd","4th","5th","6th","7th","8th"];

function bar(){
  const sources = [...new Set(DATA.groups.map(g => g.source))];
  const labels = Object.fromEntries(DATA.groups.map(g => [g.source, g.source_label]));
  const ranked = DATA.groups.filter(g => groupDone(g)).length;
  const hearts = Object.values(S.likes).filter(Boolean).length;
  let h = `<button data-f="source" data-v="all" class="${filter.source=="all"?"on":""}">All</button>`;
  for (const s of sources) h += `<button data-f="source" data-v="${s}" class="${filter.source==s?"on":""}">${esc(labels[s])}</button>`;
  h += `<select id="task"><option value="all">All posts</option><option value="hot_take">Hot takes</option><option value="review">Reviews</option></select>`;
  h += `<button id="unrated" class="${filter.unrated?"on":""}">Unranked only</button>`;
  h += `<button id="export">Export</button><button id="import">Import</button>`;
  h += `<button id="reveal" class="reveal ${S.revealed?"on":""}">${S.revealed?"🙈 Hide models":"👁 Reveal models"}</button>`;
  h += `<span class="progress">${ranked} of ${DATA.groups.length} groups ranked · ${hearts} ♥</span>`;
  const b = document.getElementById("bar"); b.innerHTML = h;
  b.querySelector("#task").value = filter.task;
}
function groupDone(g){ return g.items.some(it => S.ranks[it.id] === 1); }

function render(){
  bar();
  document.body.classList.toggle("revealed", !!S.revealed);
  const K = S.revealed ? key() : null;
  let h = "";
  if (DATA.dry_run) h += `<div class="dry">Dry run: fake text, for checking the page only.</div>`;
  for (const g of DATA.groups){
    if (filter.source != "all" && g.source != filter.source) continue;
    if (filter.task != "all" && g.task != filter.task) continue;
    if (filter.unrated && groupDone(g)) continue;
    h += `<section class="group ${groupDone(g)?"done":""}" data-g="${esc(g.id)}"><div class="ghead"><h2>${esc(g.name)}</h2>
      <span class="tag">${esc(g.archetype)}</span><span class="tag">${esc(g.task_label)}</span><span class="tag src">${esc(g.source_label)}</span></div>
      <div class="cards">`;
    g.items.forEach((it, i) => {
      const r = S.ranks[it.id], liked = !!S.likes[it.id];
      let ranks = ""; for (let n = 1; n <= g.items.length; n++)
        ranks += `<button class="rank ${r===n?"on":""}" data-rank="${n}" data-id="${it.id}" data-g="${esc(g.id)}">${ORD[n-1]}</button>`;
      const k = K && K[it.id];
      h += `<article class="card ${liked?"liked":""} ${r===1?"r1":""}"><div><span class="letter">${LETTERS[i]}</span><span class="model">${k ? esc(k.model) : ""}</span>
        <span class="meta2">${k ? ` · ${it.text.split(/\s+/).length} words · ${k.seconds ?? "?"}s` : ""}</span></div>
        <div class="text">${esc(it.text)}</div>
        <div class="actions"><button class="heart ${liked?"on":""}" data-like="${it.id}" title="I like this post">♥</button>${ranks}</div></article>`;
    });
    h += `</div><input class="note" data-note="${esc(g.id)}" placeholder="Note (optional)" value="${esc(S.notes[g.id]||"")}"></section>`;
  }
  document.getElementById("groups").innerHTML = h || `<p class="help">Nothing left here. 🎉</p>`;
  document.getElementById("results").innerHTML = S.revealed ? results(K) : "";
}

function results(K){
  const models = [...new Set(Object.values(K).map(k => k.model))];
  const blank = () => ({items:0, likes:0, groups:0, firsts:0, rankSum:0, points:0, words:0, secs:0});
  const tally = (pred) => {
    const T = Object.fromEntries(models.map(m => [m, blank()]));
    for (const g of DATA.groups){
      if (!pred(g)) continue;
      const ranked = g.items.filter(it => S.ranks[it.id]);
      const n = g.items.length;
      for (const it of g.items){
        const t = T[K[it.id].model]; t.items++; t.words += it.text.split(/\s+/).length; t.secs += K[it.id].seconds || 0;
        if (S.likes[it.id]) t.likes++;
      }
      if (!ranked.length) continue;
      // Unranked cards in a ranked group share the places below the ranked ones.
      const maxR = Math.max(...ranked.map(it => S.ranks[it.id]));
      const rest = g.items.filter(it => !S.ranks[it.id]);
      for (const it of g.items){
        const r = S.ranks[it.id] || (maxR + 1 + (rest.length - 1) / 2);
        const t = T[K[it.id].model];
        t.groups++; t.rankSum += r; t.points += n > 1 ? (n - r) / (n - 1) : 1; if (r === 1) t.firsts++;
      }
    }
    return T;
  };
  const table = (title, T) => {
    const rows = models.map(m => ({m, ...T[m]})).filter(r => r.items);
    if (!rows.length) return "";
    const score = r => r.groups ? r.points / r.groups : -1;
    const best = Math.max(...rows.map(score));
    rows.sort((a,b) => score(b) - score(a) || b.likes - a.likes);
    let h = `<h3>${esc(title)}</h3><table><tr><th>Model</th><th>Score</th><th>Avg place</th><th>1st places</th><th>Hearts</th><th>Heart rate</th><th>Avg words</th><th>Avg seconds</th></tr>`;
    for (const r of rows){
      h += `<tr class="${r.groups && score(r)===best?"best":""}"><td>${esc(r.m)}</td>
        <td>${r.groups ? Math.round(100*score(r)) : "–"}</td><td>${r.groups ? (r.rankSum/r.groups).toFixed(2) : "–"}</td>
        <td>${r.firsts}</td><td>${r.likes}</td><td>${Math.round(100*r.likes/r.items)}%</td>
        <td>${Math.round(r.words/r.items)}</td><td>${(r.secs/r.items).toFixed(1)}</td></tr>`;
    }
    return h + "</table>";
  };
  let h = `<h2 style="margin-top:0">Results</h2><p class="help">Score: 100 = ranked 1st every time, 0 = last every time
    (averaged over the groups you ranked). Heart rate: share of that model's posts you hearted.</p>`;
  h += table("Overall", tally(() => true));
  for (const s of [...new Set(DATA.groups.map(g => g.source))])
    h += table(DATA.groups.find(g => g.source==s).source_label, tally(g => g.source == s));
  h += table("Hot takes", tally(g => g.task == "hot_take")) + table("Reviews", tally(g => g.task == "review"));
  return h;
}

document.addEventListener("click", e => {
  const t = e.target.closest("button"); if (!t) return;
  if (t.dataset.like){ S.likes[t.dataset.like] = !S.likes[t.dataset.like]; save(); }
  else if (t.dataset.rank){
    const g = DATA.groups.find(g => g.id == t.dataset.g), n = +t.dataset.rank, id = t.dataset.id;
    if (S.ranks[id] === n) delete S.ranks[id];
    else { for (const it of g.items) if (S.ranks[it.id] === n) delete S.ranks[it.id]; S.ranks[id] = n; }
    save();
  }
  else if (t.dataset.f){ filter[t.dataset.f] = t.dataset.v; render(); }
  else if (t.id == "unrated"){ filter.unrated = !filter.unrated; render(); }
  else if (t.id == "reveal"){
    if (!S.revealed && !confirm("Show which model wrote each post? (You can hide it again.)")) return;
    S.revealed = !S.revealed; save();
  }
  else if (t.id == "export"){
    const out = {run: DATA.run, exported: new Date().toISOString(), ...S,
      key: S.revealed ? key() : undefined};
    const a = document.createElement("a");
    a.href = URL.createObjectURL(new Blob([JSON.stringify(out, null, 1)], {type: "application/json"}));
    a.download = `ratings-${DATA.run}.json`; a.click();
  }
  else if (t.id == "import"){
    const inp = document.createElement("input"); inp.type = "file"; inp.accept = ".json";
    inp.onchange = async () => { try { const d = JSON.parse(await inp.files[0].text());
      S = {likes: d.likes||{}, ranks: d.ranks||{}, notes: d.notes||{}, revealed: !!d.revealed}; save(); }
      catch(err){ alert("Couldn't read that file: " + err); } };
    inp.click();
  }
});
document.addEventListener("change", e => {
  if (e.target.id == "task"){ filter.task = e.target.value; render(); }
  else if (e.target.dataset.note){ S.notes[e.target.dataset.note] = e.target.value; try { localStorage.setItem(STORE, JSON.stringify(S)); } catch(err){} }
});
render();
</script></body></html>
"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", default=None, help=f"comma-separated switchboard names (default {DEFAULT_MODELS})")
    ap.add_argument("--sources", default="script,pemnet", help="script, pemnet, or both")
    ap.add_argument("--critics", default="", help="comma-separated handles (default: the whole cast)")
    ap.add_argument("--script", default=str(DEFAULT_SCRIPT))
    ap.add_argument("--bible", default=str(DEFAULT_BIBLE))
    ap.add_argument("--pemnet-file", default="", help="use a saved digest instead of reading the database")
    ap.add_argument("--days", type=int, default=7, help="PemNet: how far back to look")
    ap.add_argument("--top", type=int, default=12, help="PemNet: top posts in the digest")
    ap.add_argument("--random", type=int, default=5, help="PemNet: random extra posts in the digest")
    ap.add_argument("--temperature", type=float, default=0.9)
    ap.add_argument("--llm", default="", help="OpenAI-compatible base URL (default LLM_BASE_URL)")
    ap.add_argument("--switchboard", default="", help="switchboard URL (default SWITCHBOARD_URL)")
    ap.add_argument("--resume", default="", help="an earlier run folder to finish or add models to")
    ap.add_argument("--page", default="", help="just rebuild the rating page for this run folder")
    ap.add_argument("--dry-run", action="store_true", help="fake text instead of calling a model")
    args = ap.parse_args()
    if args.page:
        write_page(Path(args.page))
        print(f"Open: {Path(args.page) / 'index.html'}")
        return
    if args.models is None:
        args.models = "" if args.resume else DEFAULT_MODELS
    run(args)


if __name__ == "__main__":
    main()
