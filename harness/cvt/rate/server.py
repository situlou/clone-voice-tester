"""The local rating page: 127.0.0.1 only. The browser only ever sees random clip ids."""

from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from cvt.config import DataPaths
from cvt.rate import session as ses

STATIC = Path(__file__).parent / "static"
FILES = {"/": ("index.html", "text/html; charset=utf-8"), "/rate.js": ("rate.js", "text/javascript; charset=utf-8")}


def make_server(paths: DataPaths, session: str, port: int = 0) -> ThreadingHTTPServer:
    info = ses.load_key(paths)["sessions"][session]
    dimension = info["dimension"]
    order = [i["clip"] for i in info["items"]]
    clips = paths.ratings / "clips" / session
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args) -> None:
            pass

        def _send(self, code: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: dict) -> None:
            self._send(code, json.dumps(data).encode("utf-8"))

        def _local(self) -> bool:  # another web page must not reach this server under a different host name
            port = self.server.server_address[1]
            ok = self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
            if not ok:
                self._json(403, {"error": "forbidden"})
            return ok

        def _state(self) -> dict:
            done = ses.rated(paths, session)
            return {"dimension": dimension, "total": len(order), "done": sum(c in done for c in order),
                    "next": next((c for c in order if c not in done), None)}

        def do_GET(self) -> None:
            if not self._local():
                return
            if self.path in FILES:
                name, ctype = FILES[self.path]
                self._send(200, (STATIC / name).read_bytes(), ctype)
            elif self.path == "/state":
                with lock:
                    self._json(200, self._state())
            elif self.path.startswith("/clip/") and self.path[6:] in order:
                self._send(200, (clips / f"{self.path[6:]}.wav").read_bytes(), "audio/wav")
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            if not self._local():
                return
            if self.path != "/rate" or self.headers.get("Content-Type") != "application/json":
                self._json(404, {"error": "not found"})
                return
            try:
                data = json.loads(self.rfile.read(min(int(self.headers.get("Content-Length", 0)), 10_000)))
                clip, broken, score = data["clip"], data.get("broken") is True, data.get("score")
            except (ValueError, KeyError, TypeError, AttributeError):
                self._json(400, {"error": "bad request"})
                return
            valid = type(score) is int and 1 <= score <= 5
            if clip not in order or not (broken or valid):
                self._json(400, {"error": "bad rating"})
                return
            with lock:
                if clip not in ses.rated(paths, session):  # a double click must not count twice
                    ses.record(paths, session, dimension, clip, score, broken)
                self._json(200, self._state())

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(paths: DataPaths, session: str, open_browser: bool = True) -> None:
    server = make_server(paths, session)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Rating page: {url}\nPress Ctrl+C here to stop. Every rating is already saved.", flush=True)
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
