#!/usr/bin/env python3
"""Live dashboard: python3 viewer/serve.py [EXTRA_IP ...]. Always on http://127.0.0.1:8765; each extra IP (for example the Tailscale one) gets its own listener.
Only the page and its data are served, read-only."""
import functools, http.server, pathlib, subprocess, sys, threading, time, build_data
V = pathlib.Path(__file__).resolve().parent


class H(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/": self.path = "/dashboard.html"
        if self.path not in ("/dashboard.html", "/data.json"): return self.send_error(404)
        super().do_GET()
    def log_message(self, *a): pass


def watch():
    seen = None
    while True:
        now = {f: f.stat().st_mtime for f in [*(V.parent / "runs").glob("*.json"), *(V.parent / "runs/memory").glob("*.json")]}
        if now != seen:
            try: build_data.build(); subprocess.run(["node", str(V / "build.mjs")], check=True, capture_output=True); seen = now
            except Exception as err: print("not rebuilt yet:", err)
        time.sleep(10)


threading.Thread(target=watch, daemon=True).start()
def listen(ip): http.server.ThreadingHTTPServer((ip, 8765), functools.partial(H, directory=str(V))).serve_forever()


for ip in sys.argv[1:]: threading.Thread(target=listen, args=(ip,), daemon=True).start()
print("listening on 127.0.0.1", *sys.argv[1:], "port 8765")
listen("127.0.0.1")
