"""Render the standalone bilingual collection console for static hosting."""

import argparse
from concurrent.futures import ProcessPoolExecutor
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import shutil

HERE = Path(__file__).resolve().parent
ROUTE_TYPES = {"alternate_loop", "branch_backtrack", "multiple_revisits"}
PUBLIC_IMAGE_SIZE = (360, 270)
PUBLIC_IMAGE_QUALITY = 46
PUBLIC_SITE_LIMIT = 950_000_000


def render_fragment(demo="null"):
    fragment = (HERE / "viewer.html").read_text(encoding="utf-8")
    copy = (HERE / "locales.js").read_text(encoding="utf-8")
    return fragment.replace("__UI_COPY__", copy, 1).replace(
        "__DEMO_DATA__", demo.replace("<", "\\u003c"), 1
    )


def render_page(demo="null", live=False, recording=None):
    # A UI update can reuse the same exported recording and asset revision.
    client_revision = hashlib.sha256((HERE / "live.js").read_bytes()).hexdigest()[:16] if recording else None
    live_url = f"./live.js?v={client_revision}" if client_revision else "./live.js"
    client = f'<script defer src="{live_url}"></script>' if live or recording is not None else ""
    credit = ""
    if recording is not None:
        client += '<link rel="icon" type="image/png" sizes="64x64" href="./favicon.png">'
        manifest = json.dumps(recording, ensure_ascii=False).replace("<", "\\u003c")
        client += f'<script id="gn-recording" type="application/json">{manifest}</script>'
        credit = ('<footer style="padding:9px 3px;font:14px system-ui">'
                  '<a href="https://huggingface.co/datasets/spatialverse/InteriorGS">InteriorGS</a>'
                  ' · Miao et al., ICLR 2026</footer>')
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="description" content="A bilingual console for exploring closed-loop navigation, '
        'with point-cloud updates, trajectories, and paired camera inputs.">'
        '<title>GN-Matrix · Closed-loop Console</title>'
        '<style>html{color-scheme:light dark;background:light-dark(#dfe6ef,#090e18)}'
        'body{margin:18px auto;padding:0 11px;max-width:1320px}</style>'
        + client + "</head><body><main>" + render_fragment(demo) + "</main>" + credit + "</body></html>"
    )


def asset_urls(value):
    if isinstance(value, dict):
        for item in value.values():
            yield from asset_urls(item)
    elif isinstance(value, list):
        for item in value:
            yield from asset_urls(item)
    elif isinstance(value, str) and value.startswith("/assets/"):
        yield value.removeprefix("/assets/")


def version_asset_urls(value, revision, packed=False):
    if isinstance(value, dict):
        return {key: version_asset_urls(item, revision, packed) for key, item in value.items()}
    if isinstance(value, list):
        return [version_asset_urls(item, revision, packed) for item in value]
    if isinstance(value, str) and value.startswith("/assets/"):
        name = value.removeprefix("/assets/")
        if packed and name.endswith(".json"):
            name = name.removesuffix(".json") + ".bin.gz"
        return f"/assets/{revision}/{name}"
    return value


def read_recording(events):
    with events.open(encoding="utf-8") as source:
        states = [json.loads(line) for line in source if line.strip()]
    episode = events.stem
    if not states or not states[-1].get("done") or any(
        state.get("schema") != 1 or state.get("episode") != episode for state in states
    ):
        raise ValueError(f"Expected a completed recording at {events}")
    return states


def recording_assets(states, episode, assets):
    source_root = assets.resolve()
    for name in sorted(set(asset_urls(states))):
        relative = PurePosixPath(name)
        source = (source_root / relative).resolve()
        if (
            not relative.parts or relative.parts[0] != episode or ".." in relative.parts
            or "\\" in name or not source.is_relative_to(source_root) or not source.is_file()
        ):
            raise ValueError(f"Expected an asset belonging to this recording: {name}")
        yield relative, source


def recording_manifest(first, revision):
    return {
        "episode": first["episode"], "label": first.get("episodeLabel"),
        "route": first.get("route"), "revision": revision,
    }


def export_recording(events, assets, output):
    """Export a finished single-episode recording to a static site directory."""
    states = read_recording(events)
    replay_json = json.dumps(states, ensure_ascii=False, separators=(",", ":"))
    revision = hashlib.sha256(replay_json.encode("utf-8")).hexdigest()[:16]
    files = [
        (PurePosixPath(revision) / relative, source)
        for relative, source in recording_assets(states, events.stem, assets)
    ]

    root = output.parent
    root.mkdir(parents=True, exist_ok=True)
    # Keep a static export scoped to the selected recording, even on subsequent builds.
    published_assets = root / "assets"
    if published_assets.exists():
        existing = {path.relative_to(published_assets).as_posix() for path in published_assets.rglob("*") if path.is_file()}
        if existing - {str(relative) for relative, _ in files}:
            raise ValueError("The output has other recording assets; choose a fresh publishing directory")
    for relative, source in files:
        target = published_assets / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)
    manifest = recording_manifest(states[0], revision)
    published = version_asset_urls(states, revision)
    (root / "replay.json").write_text(json.dumps(published, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    shutil.copyfile(HERE / "live.js", root / "live.js")
    shutil.copyfile(HERE / "favicon.png", root / "favicon.png")
    (root / ".nojekyll").touch()
    output.write_text(render_page(recording=manifest), encoding="utf-8")



def collection_sources(root):
    """Return the verified archive's rollout summaries and telemetry, in scene order."""
    root = root.resolve()
    sources = []
    for summary in sorted(root.glob("*/*/*/dataset/rollout_summary.jsonl")):
        scene, category, trajectory, _, _ = summary.relative_to(root).parts
        if not re.fullmatch(r"\d{4}_\d{6}", scene) or category not in ROUTE_TYPES or not trajectory.isdecimal():
            raise ValueError(f"Unexpected collection directory: {summary.parent.parent}")
        line, = summary.read_text(encoding="utf-8").splitlines()
        report = json.loads(line)
        if (
            report["episode"] != f"{scene}/{trajectory}" or report["route_type"] != category
            or not report["route_complete"]
            or report["observed_route_checkpoints"] != report["total_route_checkpoints"]
        ):
            raise ValueError(f"Expected a successful rollout for {summary.parent.parent}")
        telemetry = summary.parent.parent / "telemetry"
        events, = (telemetry / "events").glob("*.jsonl")
        if events.stem.split("__")[:2] != [scene, trajectory] or not (telemetry / "assets").is_dir():
            raise ValueError(f"Telemetry does not match {summary.parent.parent}")
        sources.append((telemetry, events, report))
    if not sources:
        raise ValueError(f"No completed archive recordings found in {root}")
    if len({events.stem for _, events, _ in sources}) != len(sources):
        raise ValueError("Each archived recording must have a unique episode ID")
    return sources


def pack_map(source, target):
    import numpy as np

    points = np.asarray(json.loads(source.read_bytes()), dtype=np.float32).reshape(-1, 6)
    # The collector's display map already uses float32 coordinates and byte RGB.
    layout = np.dtype([("xyz", "<f4", (3,)), ("rgb", "u1", (3,))])
    packed = np.empty(len(points), dtype=layout)
    packed["xyz"] = points[:, :3]
    packed["rgb"] = points[:, 3:]
    target.write_bytes(gzip.compress(packed.tobytes(), compresslevel=4, mtime=0))


def pack_image(source, target):
    from PIL import Image

    with Image.open(source) as image:
        image.thumbnail(PUBLIC_IMAGE_SIZE, Image.Resampling.LANCZOS)
        image.save(target, format="WEBP", quality=PUBLIC_IMAGE_QUALITY, method=3)


def pack_recording(telemetry, events, report, destination):
    states = read_recording(events)
    step_count = report["executed_steps"]
    if (
        len(states) != step_count + 1 or not states[-1].get("routeComplete")
        or any(row["step"] != i or row["seq"] != i for i, row in enumerate(states))
        or any(row.get("route") != report["route_type"] for row in states)
    ):
        raise ValueError(f"Unexpected recording sequence at {events}")
    format_id = f"webp-{PUBLIC_IMAGE_SIZE}-{PUBLIC_IMAGE_QUALITY}/packed-f32-rgb"
    replay = json.dumps(states, ensure_ascii=False, separators=(",", ":"))
    revision = hashlib.sha256((format_id + replay).encode("utf-8")).hexdigest()[:16]
    for relative, source in recording_assets(states, events.stem, telemetry / "assets"):
        target = destination / "assets" / revision / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.suffix == ".json":
            pack_map(source, target.with_suffix(".bin.gz"))
        elif source.suffix == ".webp":
            pack_image(source, target)
        else:
            raise ValueError(f"Unexpected replay media type: {source.name}")
    replay_path = f"recordings/{revision}.json.gz"
    payload = json.dumps(
        version_asset_urls(states, revision, packed=True), ensure_ascii=False, separators=(",", ":"),
    ).encode("utf-8")
    (destination / replay_path).write_bytes(gzip.compress(payload, compresslevel=4, mtime=0))
    return {**recording_manifest(states[0], revision), "replay": replay_path}


def export_collection(collection_root, output, workers):
    sources = collection_sources(collection_root)
    destination = output.parent
    destination.mkdir(parents=True, exist_ok=True)
    if any(destination.iterdir()):
        raise ValueError("Use an empty directory for a collection export")
    (destination / "recordings").mkdir()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = [pool.submit(pack_recording, telemetry, events, report, destination)
                for telemetry, events, report in sources]
        recordings = []
        for job in jobs:
            recording = job.result()
            recordings.append(recording)
            print(f"Exported {recording['episode']}", flush=True)
    shutil.copyfile(HERE / "live.js", destination / "live.js")
    shutil.copyfile(HERE / "favicon.png", destination / "favicon.png")
    (destination / ".nojekyll").touch()
    output.write_text(render_page(recording={"episodes": recordings}), encoding="utf-8")
    size = sum(path.stat().st_size for path in destination.rglob("*") if path.is_file())
    if size >= PUBLIC_SITE_LIMIT:
        raise ValueError(f"Collection export exceeds its Pages budget: {size:,} bytes")
    print(f"Exported {len(recordings)} recordings in {size:,} bytes", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", type=Path)
    mode.add_argument("--replay-events", type=Path, help="Finished single-episode collection JSONL")
    mode.add_argument("--collection-root", type=Path, help="Archive containing scene/type/id directories")
    parser.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8))
    parser.add_argument("--assets-dir", type=Path, help="Assets generated alongside the replay events")
    parser.add_argument("--output", type=Path, default=Path("dist/index.html"))
    args = parser.parse_args()
    if args.collection_root:
        if args.workers < 1:
            parser.error("--workers must be positive")
        export_collection(args.collection_root, args.output, args.workers)
    elif args.replay_events:
        if not args.assets_dir:
            parser.error("--replay-events requires --assets-dir")
        export_recording(args.replay_events, args.assets_dir, args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_page(args.demo.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
