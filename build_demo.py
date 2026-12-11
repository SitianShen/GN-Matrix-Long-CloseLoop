"""Build the self-contained design preview from three recorded GN-Matrix routes."""

import argparse
import base64
import io
import json
import re
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

from build_site import render_fragment

SCENE = "0289_840757"
ROUTES = (("alternate_loop", 13471), ("branch_backtrack", 13778), ("multiple_revisits", 13970))
FRAME_SIZE = (120, 90)


def read_cloud(scene):
    # InteriorGS uses SplatTransform chunks of 256 vertices with 11/10/11-bit XYZ.
    with (scene / "3dgs_compressed.ply").open("rb") as source:
        header = b""
        while not header.endswith(b"end_header\n"):
            line = source.readline()
            if not line or len(header) > 8192:
                raise ValueError("Invalid InteriorGS PLY header")
            header += line
        chunks, count = (int(re.search(rb"element " + field + rb" (\d+)", header)[1])
                         for field in (b"chunk", b"vertex"))
        bounds = np.frombuffer(source.read(chunks * 72), dtype="<f4").reshape(-1, 18)
        vertices = np.frombuffer(source.read(count * 16), dtype="<u4").reshape(-1, 4)
    indices = np.arange(0, count, max(1, count // 52000))
    bounds = bounds[indices // 256]
    position = vertices[indices, 0]
    color = vertices[indices, 3]
    local = np.column_stack((position >> 21, (position >> 11) & 1023, position & 2047))
    xyz = bounds[:, :3] + (bounds[:, 3:6] - bounds[:, :3]) * (local / [2047, 1023, 2047])
    rgb = np.column_stack((color >> 24, (color >> 16) & 255, (color >> 8) & 255)) / 255
    rgb = bounds[:, 12:15] + (bounds[:, 15:18] - bounds[:, 12:15]) * rgb
    metadata = json.loads((scene / "occupancy.json").read_text())
    low, high = np.asarray(metadata["min"]), np.asarray(metadata["max"])
    keep = (
        (xyz[:, 2] > -0.20) & (xyz[:, 2] < 2.20) & ((color & 255) >= 48)
        & (xyz[:, :2] >= low[:2] - 0.3).all(axis=1)
        & (xyz[:, :2] <= high[:2] + 0.3).all(axis=1)
    )
    packed = np.empty(int(keep.sum()), dtype=[("xyz", "<i2", (3,)), ("rgb", "u1", (3,))])
    packed["xyz"] = np.rint(xyz[keep] * 100).astype("<i2")
    packed["rgb"] = np.rint(np.clip(rgb[keep], 0, 1) * 255).astype(np.uint8)
    return base64.b64encode(packed.tobytes()).decode(), [*low[:2], *high[:2]]


def reference_thumbnails(video, rows):
    width, height = FRAME_SIZE
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-threads", "1", "-i", str(video),
        "-filter_threads", "1", "-vf", f"scale={width}:{height}", "-threads", "1",
        "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1",
    ])
    size = width * height * 3
    if len(raw) % size or len(raw) // size != len(rows):
        raise ValueError(f"RGB and pose frame counts differ: {video}")
    images = []
    for i in np.unique(np.linspace(0, len(rows) - 1, 47, dtype=int)):
        image = Image.frombytes("RGB", FRAME_SIZE, raw[i * size:(i + 1) * size])
        buffer = io.BytesIO()
        image.save(buffer, format="WEBP", quality=37, method=6)
        images.append([
            rows[i]["raw_frame_index"], "data:image/webp;base64,"
            + base64.b64encode(buffer.getvalue()).decode(),
        ])
    return images


def read_route(dataset, route, route_id):
    partition = dataset / "test_unseen" / route
    clip = partition / "replay" / SCENE / str(route_id)
    report = json.loads(clip.with_suffix(".json").read_text())
    row = pq.read_table(
        partition / "trajectories.parquet",
        columns=["instruction", "grounded_instruction"],
        filters=[("scene", "=", SCENE), ("trajectory_id", "=", route_id)],
    ).to_pylist()[0]
    frames = pq.read_table(
        clip.with_suffix(".poses.parquet"),
        columns=["raw_frame_index", "camera_to_gs"],
    ).to_pylist()
    return {
        "episode": f"{SCENE}/{route_id}",
        "route": route,
        "prompt": row["grounded_instruction"],
        "instruction": row["instruction"],
        "length": round(report["executed_length_m"], 1),
        "revisits": report["revisit_raw_frames"],
        "path": [
            [
                frame["raw_frame_index"], round(mat[3], 2), round(mat[7], 2),
                round(float(np.arctan2(mat[6], mat[2])), 3),
            ]
            for frame in frames for mat in [frame["camera_to_gs"]]
        ],
        "frames": reference_thumbnails(clip.with_suffix(".mp4"), frames),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--scenes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fragment", action="store_true", help="Inline the UI into an HTML fragment")
    args = parser.parse_args()
    cloud, bounds = read_cloud(args.scenes / SCENE)
    demo = {
        "cloud": cloud,
        "bounds": bounds,
        "routes": [read_route(args.dataset, route, key) for route, key in ROUTES],
    }
    content = json.dumps(demo, separators=(",", ":")).replace("<", "\\u003c")
    if args.fragment:
        content = render_fragment(content)
        if len(content.encode()) >= 1_000_000:
            raise ValueError("Visualization fragment is too large")
    args.output.write_text(content, encoding="utf-8")


if __name__ == "__main__":
    main()
