"""Render the standalone bilingual collection console for static hosting."""

import argparse
from pathlib import Path

HERE = Path(__file__).resolve().parent


def render_fragment(demo="null"):
    fragment = (HERE / "viewer.html").read_text(encoding="utf-8")
    copy = (HERE / "locales.js").read_text(encoding="utf-8")
    return fragment.replace("__UI_COPY__", copy, 1).replace(
        "__DEMO_DATA__", demo.replace("<", "\\u003c"), 1
    )


def render_page(demo="null", live=False):
    client = '<script defer src="/live.js"></script>' if live else ""
    return (
        '<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width,initial-scale=1">'
        '<meta name="description" content="A bilingual console for exploring closed-loop navigation, '
        'with point-cloud updates, trajectories, and paired camera inputs.">'
        '<title>GN-Matrix · Closed-loop Console</title>'
        '<style>html{color-scheme:light dark;background:light-dark(#dfe6ef,#090e18)}'
        'body{margin:18px auto;padding:0 11px;max-width:1320px}</style>'
        + client + "</head><body><main>" + render_fragment(demo) + "</main></body></html>"
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--demo", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("dist/index.html"))
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(render_page(args.demo.read_text(encoding="utf-8")), encoding="utf-8")


if __name__ == "__main__":
    main()
