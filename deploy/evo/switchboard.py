"""Switchboard for monolith (the EVO-X3): one box, one job at a time, swapped on demand.

monolith runs either ONE language model (a llama@<name> unit on port 8080) or the image group
(ComfyUI + the photo worker), never two things at once. The switchboard decides which.

  * On demand: clients POST /want/llm?model=<name>&minutes=10 before using the LLM. The call
    blocks until that model is up (swapping out images or another model if needed) and holds it
    for that long. llm.py does this automatically when SWITCHBOARD_URL is set. Unknown or
    OpenRouter-style names are looked up in "aliases"; if none matches, the current model is used.
  * Automatic: every 30 s, if nobody holds the LLM and photos are waiting, it swaps to images;
    when the queue is empty (or after max_images_minutes), it swaps back to the last model.
  * Manual: `swap llm [model]`, `swap images` (pause the automatic rules for a while),
    `swap auto`, `swap status`.

Runs as root (it starts and stops systemd units). Settings in switchboard.json.
"""
import json
import os
import subprocess
import sys
import threading
import time
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

CFG = json.load(open(os.environ.get("SWITCHBOARD_CONFIG", os.path.join(os.path.dirname(__file__), "switchboard.json"))))
STATE = os.environ.get("SWITCHBOARD_STATE", "/var/lib/switchboard/state.json")
MODELS = CFG["llm"]["models"]                      # name -> systemd unit
ALIASES = {k.lower(): v for k, v in CFG["llm"].get("aliases", {}).items()}

lock = threading.Lock()          # one swap at a time
s = {"mode": None, "model": CFG["llm"]["default_model"], "since": 0.0, "llm_until": 0.0,
     "auto_paused_until": 0.0, "switching": None, "pending": None, "empty_checks": 0, "last_error": None}


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def systemctl(*args):
    return subprocess.run(["systemctl", *args], capture_output=True, text=True)


def healthy(url, timeout=3):
    try:
        with urllib.request.urlopen(url, timeout=timeout) as r:
            return r.status == 200
    except Exception:
        return False


def resolve(name):
    """A client's model name -> one of ours, or None."""
    if not name:
        return None
    n = name.lower()
    return n if n in MODELS else ALIASES.get(n)


def job_units(mode, model):
    return [MODELS[model]] if mode == "llm" else CFG["images"]["units"]


def job_health(mode):
    return CFG["llm"]["health"] if mode == "llm" else CFG["images"]["health"]


def all_units():
    return list(MODELS.values()) + CFG["images"]["units"]


def job_up(mode, model):
    return all(systemctl("is-active", u).stdout.strip() == "active" for u in job_units(mode, model)) and \
        all(healthy(h) for h in job_health(mode))


def save_state():
    os.makedirs(os.path.dirname(STATE), exist_ok=True)
    json.dump({"mode": s["mode"], "model": s["model"]}, open(STATE, "w"))


def switch(mode, why, model=None):
    """Make `mode` (and for llm, `model`) the one thing running. Caller holds `lock`."""
    model = model or s["model"]
    if s["mode"] == mode and (mode == "images" or s["model"] == model) and job_up(mode, model):
        return True
    prev = (s["mode"], s["model"])
    label = f"llm/{model}" if mode == "llm" else "images"
    s["switching"] = label
    log(f"switching to {label} ({why})")
    wanted = set(job_units(mode, model))
    try:
        for u in all_units():                          # everything else off first
            if u not in wanted:
                systemctl("stop", u)
        time.sleep(CFG.get("settle_seconds", 5))       # let the memory come back
        for u in job_units(mode, model):
            r = systemctl("start", u)
            if r.returncode:
                raise RuntimeError(f"start {u}: {r.stderr.strip()}")
        timeout = (CFG["llm"] if mode == "llm" else CFG["images"]).get("ready_timeout", 600)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if job_up(mode, model):
                s.update(mode=mode, since=time.time(), last_error=None, empty_checks=0)
                if mode == "llm":
                    s["model"] = model
                save_state()
                log(f"{label} is up")
                return True
            time.sleep(3)
        raise TimeoutError(f"{label} not healthy after {timeout} s")
    except Exception as e:
        s["last_error"] = str(e)
        log("SWITCH FAILED:", e)
        for u in job_units(mode, model):               # don't leave the box with nothing running:
            systemctl("stop", u)                         # put back whatever was there before
        if prev[0] and prev != (mode, model if mode == "llm" else prev[1]):
            for u in job_units(*prev):
                systemctl("start", u)
            log(f"restored {prev[0]}" + (f"/{prev[1]}" if prev[0] == "llm" else ""))
            s["since"] = time.time()                     # and don't retry right away
        return False
    finally:
        s["switching"] = None


def pending_photos():
    """Posts and Herald photos waiting for a render, summed over the worlds. None if unknown."""
    try:
        import psycopg
    except ImportError:
        return None
    base = os.environ.get("DATABASE_URL", "").rstrip("/")
    if not base:
        return None
    total = 0
    for w in CFG.get("worlds", []):
        try:
            with psycopg.connect(f"{base}/{w}", connect_timeout=5) as c:
                total += c.execute("SELECT count(*) FROM posts WHERE image_status = 'pending'").fetchone()[0]
                if c.execute("SELECT to_regclass('article_photos')").fetchone()[0]:
                    total += c.execute("SELECT count(*) FROM article_photos WHERE status = 'pending'").fetchone()[0]
        except Exception as e:
            log(f"queue check failed for {w}: {e}")
            return None
    return total


def auto_loop():
    a = CFG["auto"]
    while True:
        time.sleep(a.get("check_seconds", 30))
        now = time.time()
        s["pending"] = pending_photos()
        if not a.get("enabled", True) or now < s["auto_paused_until"] or s["switching"]:
            continue
        dwell = now - s["since"]
        with lock:
            if s["mode"] == "llm":
                if now >= s["llm_until"] and dwell >= a["min_dwell_minutes"] * 60 and \
                        (s["pending"] or 0) >= a["min_pending_to_switch"]:
                    switch("images", f"{s['pending']} photos waiting, LLM idle")
            elif s["mode"] == "images":
                s["empty_checks"] = s["empty_checks"] + 1 if s["pending"] == 0 else 0
                if s["empty_checks"] >= 2 or dwell >= a["max_images_minutes"] * 60:
                    switch("llm", "queue empty" if s["empty_checks"] >= 2 else "images had their turn")


def status():
    now = time.time()
    return {"mode": s["mode"], "model": s["model"] if s["mode"] == "llm" else None,
            "next_llm_model": s["model"], "switching": s["switching"],
            "for_minutes": round((now - s["since"]) / 60, 1),
            "llm_held_minutes": max(0, round((s["llm_until"] - now) / 60, 1)),
            "auto": "paused" if now < s["auto_paused_until"] else ("on" if CFG["auto"].get("enabled", True) else "off"),
            "auto_paused_minutes": max(0, round((s["auto_paused_until"] - now) / 60, 1)),
            "pending_photos": s["pending"], "models": list(MODELS), "last_error": s["last_error"]}


class Handler(BaseHTTPRequestHandler):
    def _send(self, code, body):
        data = json.dumps(body, indent=1).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass

    def do_GET(self):
        self._send(200, status())

    def do_POST(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        model = resolve(q.get("model"))
        if q.get("model") and not model and u.path == "/mode/llm":
            return self._send(400, {"error": f"unknown model {q['model']!r}", "models": list(MODELS)})
        if u.path == "/want/llm":          # a client is about to use the LLM: swap if needed, hold it
            minutes = min(float(q.get("minutes", 10)), 240)
            s["llm_until"] = max(s["llm_until"], time.time() + minutes * 60)
            with lock:
                ok = switch("llm", f"requested by a client{' for ' + model if model else ''}", model)
            return self._send(200 if ok else 503, status())
        if u.path in ("/mode/llm", "/mode/images"):      # manual: swap and pause the automatic rules
            hours = float(q.get("hold_hours", CFG["auto"].get("manual_hold_hours", 2)))
            s["auto_paused_until"] = time.time() + hours * 3600
            with lock:
                ok = switch(u.path.rsplit("/", 1)[1], "manual", model)
            return self._send(200 if ok else 503, status())
        if u.path == "/auto":
            s["auto_paused_until"] = 0
            return self._send(200, status())
        self._send(404, {"error": "unknown path"})


def main():
    # Start in whatever was running last (default: the LLM, default model).
    if os.path.exists(STATE):
        st = json.load(open(STATE))
        s["model"] = st.get("model") if st.get("model") in MODELS else s["model"]
        start = st.get("mode") or "llm"
    else:
        start = CFG.get("default_mode", "llm")
    with lock:
        switch(start, "startup")
    threading.Thread(target=auto_loop, daemon=True).start()
    host, port = CFG.get("listen", "0.0.0.0"), CFG.get("port", 8099)
    log(f"switchboard on {host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
