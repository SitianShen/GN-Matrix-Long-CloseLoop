"""Serve the collection viewer and observe per-episode append-only telemetry."""

import argparse
import hashlib
import json
import mimetypes
import re
import shutil
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, unquote, urlsplit

from build_site import render_page

HERE = Path(__file__).resolve().parent
SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,159}")
MAX_LINE = 256 * 1024
MIME = {
    ".json": "application/json", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
    ".png": "image/png", ".webp": "image/webp",
}


class ViewerHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def send_payload(self, body, content_type):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        request = urlsplit(self.path)
        try:
            if request.path == "/":
                self.send_payload(self.server.page, "text/html; charset=utf-8")
            elif request.path == "/compare" and self.server.comparison:
                self.send_payload((HERE / "compare.html").read_bytes(), "text/html; charset=utf-8")
            elif request.path == "/api/comparison" and self.server.comparison and self.server.comparison.is_file():
                self.send_payload(self.server.comparison.read_bytes(), "application/json")
            elif request.path == "/live.js" and self.server.events:
                self.send_payload((HERE / "live.js").read_bytes(), "text/javascript; charset=utf-8")
            elif request.path == "/api/episodes" and self.server.events:
                episodes = []
                matches = [self.server.events / (self.server.episode + ".jsonl")] if self.server.episode else self.server.events.glob("*.jsonl")
                for path in sorted(matches):
                    if not SAFE_NAME.fullmatch(path.stem) or not path.is_file() or path.is_symlink():
                        continue
                    try:
                        with path.open("rb") as stream:
                            first = json.loads(stream.readline(MAX_LINE))
                    except (OSError, ValueError):
                        continue
                    episodes.append({"episode": path.stem, "label": first.get("episodeLabel"),
                                     "route": first.get("route"), "assetRevision": self.server.asset_revision})
                self.send_payload(json.dumps(episodes).encode(), "application/json")
            elif request.path == "/api/events" and self.server.events:
                name = parse_qs(request.query).get("episode", [""])[0]
                self.stream(name)
            elif request.path.startswith("/assets/") and self.server.assets:
                self.asset(unquote(request.path.removeprefix("/assets/")))
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True

    def asset(self, name):
        if self.server.episode and name.partition("/")[0] != self.server.episode:
            self.send_error(404)
            return
        path = (self.server.assets / name).resolve()
        if not (
            path.is_relative_to(self.server.assets)
            and path.is_file()
            and path.suffix.lower() in MIME
        ):
            self.send_error(404)
            return
        with path.open("rb") as asset:
            self.send_response(200)
            self.send_header("Content-Type", mimetypes.guess_type(path.name)[0] or MIME[path.suffix])
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Cache-Control", "public, max-age=86400, immutable")
            self.end_headers()
            shutil.copyfileobj(asset, self.wfile)

    def stream(self, name):
        if not SAFE_NAME.fullmatch(name) or (self.server.episode and name != self.server.episode):
            self.send_error(404)
            return
        path = self.server.events / (name + ".jsonl")
        if not path.is_file() or path.is_symlink():
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("X-Accel-Buffering", "no")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        self.connection.settimeout(10)
        self.wfile.write(b"retry: 1200\n\n")
        last_id = self.headers.get("Last-Event-ID", "")
        with path.open("rb") as stream:
            size = stream.seek(0, 2)
            if last_id.isdecimal() and len(last_id) < 19 and int(last_id) <= size:
                stream.seek(int(last_id))
            else:
                stream.seek(0)
            heartbeat = 0.0
            while True:
                start = stream.tell()
                line = stream.readline(MAX_LINE + 1)
                if len(line) > MAX_LINE:
                    while line and not line.endswith(b"\n"):
                        line = stream.readline(MAX_LINE + 1)
                    continue
                if line.endswith(b"\n"):
                    try:
                        state = json.loads(line)
                    except (ValueError, UnicodeError):
                        continue
                    if isinstance(state, dict) and state.get("episode") == name:
                        payload = json.dumps(state, separators=(",", ":"), ensure_ascii=True).encode()
                        self.wfile.write(b"id: %d\ndata: %s\n\n" % (stream.tell(), payload))
                        self.wfile.flush()
                        if state.get("done") is True:
                            break
                    continue
                stream.seek(start)
                now = time.monotonic()
                if now - heartbeat >= 5:
                    self.wfile.write(b": heartbeat\n\n")
                    self.wfile.flush()
                    heartbeat = now
                time.sleep(0.2)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8765)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", type=Path, help="Demo JSON from build_demo.py")
    mode.add_argument("--events-dir", type=Path, help="Directory of episode JSONL files")
    parser.add_argument("--episode", help="Serve only this recorded sequence")
    parser.add_argument("--assets-dir", type=Path, help="Directory of immutable map and frame files")
    parser.add_argument("--comparison", type=Path, help="Enable paired live replay with this result JSON")
    args = parser.parse_args()
    if args.episode and (not args.events_dir or not SAFE_NAME.fullmatch(args.episode)):
        parser.error("--episode requires --events-dir and a valid sequence name")
    if args.comparison and not args.events_dir:
        parser.error("--comparison requires --events-dir")
    for path in (args.events_dir, args.assets_dir):
        if path and not path.is_dir():
            parser.error(f"Directory does not exist: {path}")
    demo = args.demo.read_text(encoding="utf-8") if args.demo else "null"
    page = render_page(demo, live=bool(args.events_dir))
    with ThreadingHTTPServer(("127.0.0.1", args.port), ViewerHandler) as server:
        server.events = args.events_dir.resolve() if args.events_dir else None
        server.assets = args.assets_dir.resolve() if args.assets_dir else None
        server.asset_revision = hashlib.sha256(str(server.assets).encode()).hexdigest()[:16] if server.assets else None
        server.page = page.encode()
        server.episode = args.episode
        server.comparison = args.comparison.resolve() if args.comparison else None
        print(f"Collection viewer: http://127.0.0.1:{server.server_port}", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
