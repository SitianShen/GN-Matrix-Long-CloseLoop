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

from build_site import collection_sources, render_page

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
            elif request.path == "/live.js" and self.server.sources:
                self.send_payload((HERE / "live.js").read_bytes(), "text/javascript; charset=utf-8")
            elif request.path == "/api/episodes" and self.server.sources:
                episodes = []
                names = {file.stem for root, _ in self.server.sources for file in root.glob("*.jsonl")}
                for name in sorted(names):
                    match = self.trace_source(name)
                    if not match:
                        continue
                    path, _ = match
                    try:
                        with path.open("rb") as stream:
                            first = json.loads(stream.readline(MAX_LINE))
                    except (OSError, ValueError):
                        continue
                    episodes.append({"episode": name, "label": first.get("episodeLabel"),
                                     "route": first.get("route"), "assetRevision": self.server.asset_revision})
                self.send_payload(json.dumps(episodes).encode(), "application/json")
            elif request.path == "/api/events" and self.server.sources:
                name = parse_qs(request.query).get("episode", [""])[0]
                self.stream(name)
            elif request.path.startswith("/assets/") and (self.server.assets or self.server.sources):
                self.asset(unquote(request.path.removeprefix("/assets/")))
            else:
                self.send_error(404)
        except (BrokenPipeError, ConnectionResetError, TimeoutError):
            self.close_connection = True

    def trace_source(self, name):
        if not SAFE_NAME.fullmatch(name) or (self.server.episode and name != self.server.episode):
            return None
        matches = []
        for root, assets in self.server.sources:
            path = root / (name + ".jsonl")
            if path.is_file() and not path.is_symlink():
                matches.append((path, assets))
        return matches[0] if len(matches) == 1 else None

    def asset(self, name):
        episode = name.partition("/")[0]
        if self.server.episode and episode != self.server.episode:
            self.send_error(404)
            return
        root = self.server.assets
        if self.server.multi_telemetry:
            match = self.trace_source(episode)
            root = match[1] if match else None
        if root is None:
            self.send_error(404)
            return
        path = (root / name).resolve()
        if not (
            path.is_relative_to(root)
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
        match = self.trace_source(name)
        if not match:
            self.send_error(404)
            return
        path, _ = match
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
    mode.add_argument("--telemetry-root", type=Path, action="append",
                      help="Telemetry directory with events/ and assets/. Repeat to show several captures.")
    mode.add_argument("--collection-root", type=Path, help="Archive containing completed scene/type/id directories")
    parser.add_argument("--episode", help="Serve only this recorded sequence")
    parser.add_argument("--assets-dir", type=Path, help="Directory of immutable map and frame files")
    parser.add_argument("--comparison", type=Path, help="Enable paired live replay with this result JSON")
    args = parser.parse_args()
    if args.episode and (not args.events_dir or not SAFE_NAME.fullmatch(args.episode)):
        parser.error("--episode requires --events-dir and a valid sequence name")
    if args.comparison and not args.events_dir:
        parser.error("--comparison requires --events-dir")
    if (args.telemetry_root or args.collection_root) and args.assets_dir:
        parser.error("Multi-episode sources supply their own assets directories")
    if args.collection_root:
        try:
            sources = [(telemetry / "events", telemetry / "assets")
                       for telemetry, _, _ in collection_sources(args.collection_root)]
        except ValueError as error:
            parser.error(str(error))
    elif args.telemetry_root:
        sources = [(root.resolve() / "events", root.resolve() / "assets") for root in args.telemetry_root]
    elif args.events_dir:
        sources = [(args.events_dir.resolve(), args.assets_dir.resolve() if args.assets_dir else None)]
    else:
        sources = []
    for path in (args.assets_dir, *(folder for pair in sources for folder in pair)):
        if path and not path.is_dir():
            parser.error(f"Directory does not exist: {path}")
    demo = args.demo.read_text(encoding="utf-8") if args.demo else "null"
    page = render_page(demo, live=bool(sources))
    with ThreadingHTTPServer(("127.0.0.1", args.port), ViewerHandler) as server:
        server.sources = sources
        server.assets = args.assets_dir.resolve() if args.assets_dir else None
        server.multi_telemetry = bool(args.telemetry_root or args.collection_root)
        roots = [str(assets) for _, assets in sources if assets]
        server.asset_revision = hashlib.sha256(json.dumps(roots).encode()).hexdigest()[:16] if roots else None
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
