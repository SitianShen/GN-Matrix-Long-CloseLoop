"""Render the standalone bilingual collection console for static hosting."""

import argparse
import hashlib
import json
from pathlib import Path, PurePosixPath
import shutil

HERE = Path(__file__).resolve().parent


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


def version_asset_urls(value, revision):
    if isinstance(value, dict):
        return {key: version_asset_urls(item, revision) for key, item in value.items()}
    if isinstance(value, list):
        return [version_asset_urls(item, revision) for item in value]
    if isinstance(value, str) and value.startswith("/assets/"):
        return f"/assets/{revision}/{value.removeprefix('/assets/')}"
    return value


def export_recording(events, assets, output):
    """Export a finished single-episode recording to a static site directory."""
    with events.open(encoding="utf-8") as source:
        states = [json.loads(line) for line in source if line.strip()]
    episode = events.stem
    if not states or not states[-1].get("done") or any(
        state.get("schema") != 1 or state.get("episode") != episode for state in states
    ):
        raise ValueError("Expected a completed recording for this event file")

    # A repeated rollout of the same episode reuses file names. Scope browser
    # cache entries to this recording so old maps and frames cannot mix in.
    replay_json = json.dumps(states, ensure_ascii=False, separators=(",", ":"))
    revision = hashlib.sha256(replay_json.encode("utf-8")).hexdigest()[:16]
    source_root = assets.resolve()
    files = []
    for name in sorted(set(asset_urls(states))):
        relative = PurePosixPath(name)
        source = (source_root / relative).resolve()
        if (
            not relative.parts or relative.parts[0] != episode or ".." in relative.parts
            or "\\" in name or not source.is_relative_to(source_root) or not source.is_file()
        ):
            raise ValueError(f"Expected an asset belonging to this recording: {name}")
        files.append((PurePosixPath(revision) / relative, source))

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
    first = states[0]
    manifest = {
        "episode": episode, "label": first.get("episodeLabel"), "route": first.get("route"), "revision": revision,
    }
    published = version_asset_urls(states, revision)
    (root / "replay.json").write_text(json.dumps(published, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    shutil.copyfile(HERE / "live.js", root / "live.js")
    shutil.copyfile(HERE / "favicon.png", root / "favicon.png")
    (root / ".nojekyll").touch()
    output.write_text(render_page(recording=manifest), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--demo", type=Path)
    mode.add_argument("--replay-events", type=Path, help="Finished single-episode collection JSONL")
    parser.add_argument("--assets-dir", type=Path, help="Assets generated alongside the replay events")
    parser.add_argument("--output", type=Path, default=Path("dist/index.html"))
    args = parser.parse_args()
    if args.replay_events:
        if not args.assets_dir:
            parser.error("--replay-events requires --assets-dir")
        export_recording(args.replay_events, args.assets_dir, args.output)
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(render_page(args.demo.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
