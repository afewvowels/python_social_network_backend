"""Writes a scrollable, feed-style HTML report for judging the vibe."""
import html
import itertools
import re


def _words(t):
    return set(re.findall(r"[a-z']+", t.lower()))


def sameness(posts):
    """Average word overlap between posts (0 = all different, 1 = identical)."""
    sets = [_words(p["text"]) for p in posts if p["text"]]
    pairs = list(itertools.combinations(sets, 2))
    if not pairs:
        return 0.0
    return sum(len(a & b) / max(1, len(a | b)) for a, b in pairs) / len(pairs)


def _post_html(p, children):
    kids = "".join(_post_html(c, children) for c in children.get(p["id"], []))
    return (f'<div class="post"><div class="who"><b>{html.escape(p["name"])}</b> '
            f'<span>@{html.escape(p["author"])} · #{p["id"]} · {html.escape(p.get("shape") or "")} · {p["seconds"]}s</span></div>'
            f'<div class="txt">{html.escape(p["text"])}</div>'
            f'{f"<div class=kids>{kids}</div>" if kids else ""}</div>')


def write_report(path, world, results, args):
    rows, feeds = [], []
    for model, posts in results.items():
        n = len(posts)
        secs = sum(p["seconds"] for p in posts) / n if n else 0
        toks = sum(p["completion_tokens"] for p in posts)
        cost = sum(p["cost"] for p in posts)
        rows.append(f"<tr><td>{html.escape(model)}</td><td>{n}</td><td>{secs:.1f}s</td>"
                    f"<td>{toks}</td><td>${cost:.4f}</td><td>{sameness(posts):.2f}</td></tr>")
        children = {}
        for p in posts:
            if p["parent"]:
                children.setdefault(p["parent"], []).append(p)
        tops = "".join(_post_html(p, children) for p in reversed(posts) if not p["parent"])
        feeds.append(f'<section><h2>{html.escape(model)}</h2>{tops}</section>')

    doc = f"""<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{html.escape(world['name'])} feed test</title>
<style>
body{{font-family:system-ui,sans-serif;background:#15161a;color:#e8e6e3;margin:0;padding:24px}}
h1{{margin:0 0 4px}} .sub{{color:#999;margin-bottom:20px}}
table{{border-collapse:collapse;margin-bottom:24px}} td,th{{border:1px solid #333;padding:6px 10px;text-align:left}}
.feeds{{display:flex;gap:24px;overflow-x:auto;align-items:flex-start}}
section{{min-width:380px;max-width:480px;flex:1}}
h2{{font-size:15px;color:#9ad}}
.post{{background:#1e2026;border:1px solid #2c2f37;border-radius:10px;padding:10px 12px;margin:8px 0}}
.kids{{margin-left:14px;border-left:2px solid #333;padding-left:8px}}
.kids .post{{background:#191b20}}
.who span{{color:#888;font-size:12px}} .txt{{margin-top:4px;white-space:pre-wrap;line-height:1.4}}
</style></head><body>
<h1>{html.escape(world['name'])}</h1>
<div class="sub">{html.escape(world.get('tagline',''))} · {args.rounds} rounds · reasoning: {args.reasoning}</div>
<table><tr><th>Model</th><th>Posts</th><th>Avg time</th><th>Output tokens</th><th>Cost</th><th>Sameness (lower = more varied)</th></tr>
{''.join(rows)}</table>
<div class="feeds">{''.join(feeds)}</div>
</body></html>"""
    path.write_text(doc, encoding="utf-8")
    return path
