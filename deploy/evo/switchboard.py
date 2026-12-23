"""Switchboard for monolith (the EVO-X3): one box, two jobs, swapped on demand.

The box's 128 GB can't hold the LLMs and the big image models at once, so this runs either the
"llm" group of systemd units or the "images" group, never both.

  * On demand: clients POST /want/llm?minutes=10 before using the LLM. The call blocks until the
    LLM servers are up (switching from images if needed) and holds the LLM for that long.
    llm.py does this automatically when SWITCHBOARD_URL is set.
  * Automatic: every 30 s, if nobody holds the LLM and photos are waiting in the queue, it switches
    to images; when the queue is empty (or after max_images_minutes), it switches back.
  * Manual: the `swap` command (POST /mode/llm or /mode/images) switches and pauses the automatic
    rules for a while (default 2 h); `swap auto` resumes them.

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
STATE = os.environ.get("SWITCHBOARD_STATE", "/var/lib/switchboard/mode")

lock = threading.Lock()          # one switch at a time
s = {"mode": None, "since": 0.0, "llm_until": 0.0, "auto_paused_until": 0.0, "switching": None,
     "pending": None, "empty_checks": 0, "last_error": None}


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


def group_up(name):
    g = CFG["groups"][name]
    return all(systemctl("is-active", u).stdout.strip() == "active" for u in g["units"]) and \
        all(healthy(h) for h in g.get("health", []))


def switch(target, why):
    """Stop the other group, start `target`, wait until it answers. Caller holds `lock`."""
    if s["mode"] == target and group_up(target):
        return True
    other = "images" if target == "llm" else "llm"
    prev = s["mode"]
    s["switching"] = target
    log(f"switching to {target} ({why})")
    try:
        for u in CFG["groups"][other]["units"]:
            systemctl("stop", u)
        time.sleep(CFG.get("settle_seconds", 5))          # let the GPU memory come back
        for u in CFG["groups"][target]["units"]:
            r = systemctl("start", u)
            if r.returncode:
                raise RuntimeError(f"start {u}: {r.stderr.strip()}")
        deadline = time.time() + CFG["groups"][target].get("ready_timeout", 600)
        while time.time() < deadline:
            if group_up(target):
                s.update(mode=target, since=time.time(), last_error=None, empty_checks=0)
                os.makedirs(os.path.dirname(STATE), exist_ok=True)
                open(STATE, "w").write(target)
                log(f"{target} is up")
                return True
            time.sleep(3)
        raise TimeoutError(f"{target} not healthy after {CFG['groups'][target].get('ready_timeout', 600)} s")
    except Exception as e:
        s["last_error"] = str(e)
        log("SWITCH FAILED:", e)
        for u in CFG["groups"][target]["units"]:       # don't leave the box with nothing running:
            systemctl("stop", u)                         # put back whatever was there before
        if prev and prev != target:
            for u in CFG["groups"][prev]["units"]:
                systemctl("start", u)
            log(f"restored {prev}")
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
                t = c.execute("SELECT to_regclass('article_photos')").fetchone()[0]
                if t:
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
    return {"mode": s["mode"], "switching": s["switching"], "for_minutes": round((now - s["since"]) / 60, 1),
            "llm_held_minutes": max(0, round((s["llm_until"] - now) / 60, 1)),
            "auto": "paused" if now < s["auto_paused_until"] else ("on" if CFG["auto"].get("enabled", True) else "off"),
            "auto_paused_minutes": max(0, round((s["auto_paused_until"] - now) / 60, 1)),
            "pending_photos": s["pending"], "last_error": s["last_error"]}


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
        if u.path == "/want/llm":          # a client is about to use the LLM: switch if needed, hold it
            minutes = min(float(q.get("minutes", 10)), 240)
            s["llm_until"] = max(s["llm_until"], time.time() + minutes * 60)
            with lock:
                ok = switch("llm", "requested by a client")
            return self._send(200 if ok else 503, status())
        if u.path in ("/mode/llm", "/mode/images"):      # manual: switch and pause the automatic rules
            hours = float(q.get("hold_hours", CFG["auto"].get("manual_hold_hours", 2)))
            s["auto_paused_until"] = time.time() + hours * 3600
            target = u.path.rsplit("/", 1)[1]
            with lock:
                ok = switch(target, "manual")
            return self._send(200 if ok else 503, status())
        if u.path == "/auto":
            s["auto_paused_until"] = 0
            return self._send(200, status())
        self._send(404, {"error": "unknown path"})


def main():
    # Start in whatever was running last (default: the LLM).
    start = open(STATE).read().strip() if os.path.exists(STATE) else CFG.get("default_mode", "llm")
    with lock:
        switch(start, "startup")
    threading.Thread(target=auto_loop, daemon=True).start()
    host, port = CFG.get("listen", "0.0.0.0"), CFG.get("port", 8099)
    log(f"switchboard on {host}:{port}")
    ThreadingHTTPServer((host, port), Handler).serve_forever()


if __name__ == "__main__":
    sys.exit(main())
