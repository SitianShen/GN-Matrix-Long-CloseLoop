"""Synthesize a building, three routes, and paired camera views for the public replay."""

import argparse
import base64
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


BOUNDS = [0, 0, 15, 11]
WALL_COLOR = (183, 198, 203)
BOXES = [((0, 0, -.10), (15, 11, 0), (151, 125, 101))]
WALLS = [
    (0, 0, 15, 0), (15, 0, 15, 11), (15, 11, 0, 11), (0, 11, 0, 0),
    (0, 4.2, 3.2, 4.2), (4.8, 4.2, 10.2, 4.2), (12, 4.2, 15, 4.2),
    (0, 7.3, 5.2, 7.3), (6.9, 7.3, 10.4, 7.3), (12.1, 7.3, 15, 7.3),
    (8, 0, 8, 1.3), (8, 2.8, 8, 4.2), (8.8, 7.3, 8.8, 8.4), (8.8, 9.8, 8.8, 11),
]
for ax, ay, bx, by in WALLS:
    BOXES.append(((min(ax, bx) - .07, min(ay, by) - .07, 0),
                  (max(ax, bx) + .07, max(ay, by) + .07, 2.68), WALL_COLOR))
    BOXES.append(((min(ax, bx) - .095, min(ay, by) - .095, 0),
                  (max(ax, bx) + .095, max(ay, by) + .095, .10), (68, 76, 76)))

BOXES += [
    ((.4, .4, 0), (3, 1.25, .81), (101, 134, 151)),
    ((.4, .4, .75), (3, .68, 1.13), (126, 157, 168)),
    ((2.7, 2, .36), (4.6, 2.85, .52), (192, 159, 115)),
    ((5.3, 3.35, 0), (7.4, 3.9, 1.23), (175, 146, 110)),
    ((10, .55, 0), (14.4, 1.18, .91), (139, 153, 163)),
    ((13.6, 1.12, 0), (14.4, 2.75, .91), (139, 153, 163)),
    ((11, 1.55, 0), (12.65, 2.25, .75), (159, 118, 78)),
    ((.28, 7.75, 0), (.9, 10.45, 1.88), (146, 106, 77)),
    ((2.3, 9.55, 0), (4.8, 10.7, .61), (122, 148, 117)),
    ((3.3, 9.15, .42), (4.9, 9.9, .56), (188, 161, 126)),
    ((9.45, 10.05, 0), (11.6, 10.56, 1.18), (122, 159, 154)),
    ((13.3, 9.5, 0), (14.5, 10.5, .79), (177, 143, 109)),
    ((.6, 5, 0), (1.2, 5.58, .62), (122, 109, 85)),
    ((.65, 5.065, .6), (1.14, 5.49, 1.18), (88, 133, 97)),
    ((13.58, 5.7, 0), (14.32, 6.22, .76), (172, 140, 105)),
    ((14.05, 5.75, .75), (14.22, 6.15, 1.48), (192, 180, 116)),
]


def cloud():
    rng = np.random.default_rng(243)
    xyz, colors = [], []
    for low, high, color in BOXES:
        lo, hi = np.array(low), np.array(high)
        for axis in range(3):
            free = np.array([i for i in range(3) if i != axis])
            area = np.prod((hi - lo)[free])
            for side in [lo, hi]:
                if axis == 2 and side[axis] > 2.3:
                    continue
                n = math.ceil(area * (48 if axis == 2 else 100))
                points = rng.uniform(lo, hi, (n, 3))
                points[:, axis] = side[axis]
                xyz.append(points)
                colors.append(np.array(color) + rng.normal(0, 9, (n, 3)))
    points, rgb = np.concatenate(xyz), np.concatenate(colors)
    valid = (points[:, 2] <= 2.28) & (points[:, 2] >= -.02)
    packed = np.empty(valid.sum(), dtype=[("xyz", "<i2", (3,)), ("rgb", "u1", (3,))])
    packed["xyz"] = np.rint(points[valid] * 100).astype("<i2")
    packed["rgb"] = np.rint(rgb[valid]).clip(0, 255).astype(np.uint8)
    return base64.b64encode(packed.tobytes()).decode()


def render_camera(x, y, yaw):
    width, height = 136, 94
    xx, yy = np.meshgrid(np.linspace(-.83, .83, width), np.linspace(.47, -.54, height))
    forward = np.array([math.cos(yaw), math.sin(yaw), 0])
    right = np.array([forward[1], -forward[0], 0])
    directions = forward + xx[..., None] * right + yy[..., None] * [0, 0, 1] - [0, 0, .08]
    camera = np.array([x, y, 1.35])
    distances = np.full((height, width), np.inf)
    materials = np.zeros((height, width, 3))
    shade = np.ones((height, width))
    floor = np.zeros((height, width), dtype=bool)
    inv = 1.0 / np.where(abs(directions) < 1e-8, 1e-8, directions)
    for low, high, color in BOXES + [((0, 0, 2.68), (15, 11, 2.72), (210, 212, 202))]:
        first, second = (np.array(low) - camera) * inv, (np.array(high) - camera) * inv
        near_by_axis = np.minimum(first, second)
        near = near_by_axis.max(axis=2)
        far = np.maximum(first, second).min(axis=2)
        visible = (near > .018) & (near < far) & (near < distances)
        distances[visible] = near[visible]
        materials[visible] = color
        shade[visible] = np.array([.78, .91, 1.03])[near_by_axis[visible].argmax(axis=1)]
        floor[visible] = high[2] == 0
    depth = np.where(np.isfinite(distances), distances, 20)
    pos = camera + depth[..., None] * directions
    floor_grid = (np.mod(pos[..., 0] + .66, .48) < .018) | (np.mod(pos[..., 1], 1.18) < .017)
    shade[floor & floor_grid] *= .83
    shade *= (1 - .075 * (xx * xx + yy * yy)) * (1 / (1 + depth * .045) + .08)
    grain = np.sin(pos[..., 0] * 39 + pos[..., 1] * 11 + pos[..., 2] * 33) * 1.6
    rgb = materials * shade[..., None] + grain[..., None] + [11, 13, 16]
    stream = io.BytesIO()
    Image.fromarray(rgb.clip(0, 255).astype("uint8"), "RGB").save(stream, "WEBP", quality=42, method=6)
    return "data:image/webp;base64," + base64.b64encode(stream.getvalue()).decode()


ROUTES = [
    ("alternate_loop",
     [(4, 5.8), (4, 3.35), (4.8, 3.35), (4.8, 1.85), (8.9, 1.85), (11.1, 2.95),
      (11.1, 5.7), (4, 5.8), (5.95, 5.8), (6, 8.9), (3.65, 8.9)],
     "Pass through the south doorway and loop through the connected rooms. Return to the junction, then cross the north doorway and stop by the bench."),
    ("branch_backtrack",
     [(6, 5.9), (6, 8.9), (2.45, 8.9), (6, 8.9), (6, 5.9), (11.1, 5.9),
      (11.1, 8.7), (12.6, 9.0)],
     "Head north from the corridor, inspect the far end of the side room, retrace your steps and stop in the room beyond the east doorway."),
    ("multiple_revisits",
     [(11.05, 5.9), (11.1, 8.9), (9.3, 8.9), (9.3, 9.1), (11.1, 9.1), (11.05, 5.9),
      (4, 5.9), (4, 3.3), (5.2, 3.28), (4, 3.3), (4, 5.9), (11.05, 5.9), (13.5, 5.9)],
     "Make a short loop through the north room and return to the corridor. Visit the south room and return along the same route. Continue east and stop."),
]


def route_records(kind, waypoints, prompt, index):
    route, traversed, visits = [], set(), []
    distance = 0.0
    for a, b in zip(waypoints, waypoints[1:]):
        if a in traversed and route:
            visits.append(3 * len(route))
        traversed.add(a)
        dx, dy = b[0] - a[0], b[1] - a[1]
        meters = math.hypot(dx, dy)
        count = max(1, math.ceil(meters / .075))
        heading = math.atan2(dy, dx)
        for n in range(count):
            route.append([len(route) * 3, round(a[0] + dx * n / count, 3),
                          round(a[1] + dy * n / count, 3), round(heading, 3)])
        distance += meters
    route.append([len(route) * 3, *waypoints[-1], route[-1][3]])
    frames = []
    for i in np.unique(np.linspace(0, len(route) - 1, 76, dtype=int)):
        step, x, y, yaw = route[i]
        shift = .26 + .12 * math.sin(i / 14)
        px, py = x - math.sin(yaw) * shift, y + math.cos(yaw) * shift
        pyaw = yaw + .10 * math.cos(i / 10)
        if any(lo[0] < px < hi[0] and lo[1] < py < hi[1] and lo[2] < 1.35 < hi[2] for lo, hi, _ in BOXES):
            px, py = x, y
        frames.append([step, render_camera(x, y, yaw), render_camera(px, py, pyaw),
                       [round(px, 3), round(py, 3), .10], [round(math.hypot(px - x, py - y), 3), round(abs(math.degrees(yaw - pyaw)), 2)]])
    return {"episode": "SIM-0" + str(index), "route": kind, "prompt": prompt,
            "length": round(distance, 1), "revisits": visits, "path": route, "frames": frames}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {"synthetic": True, "bounds": BOUNDS, "cloud": cloud(),
               "routes": [route_records(*row, index=i) for i, row in enumerate(ROUTES, 1)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
