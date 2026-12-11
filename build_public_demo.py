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


WIDTH, HEIGHT = 120, 86
XX, YY = np.meshgrid(np.linspace(-.83, .83, WIDTH), np.linspace(.47, -.54, HEIGHT))
TILT = .08
VOXEL_SIZE = .068
MIN_COVERAGE = .10
PAIR_DISTANCE_M = .45
PAIR_YAW_DEG = 15


def camera(x, y, yaw):
    origin = np.array([x, y, 1.35], dtype=np.float32)
    forward = np.array([math.cos(yaw), math.sin(yaw)], dtype=np.float32)
    right = np.array([forward[1], -forward[0]], dtype=np.float32)
    return origin, forward, right


def render_observation(x, y, yaw):
    """Simulate the observation sensor. Only executed cameras call this function."""
    origin, forward, right = camera(x, y, yaw)
    directions = np.dstack(
        (forward[0] + XX * right[0], forward[1] + XX * right[1], YY - TILT)
    )
    distances = np.full((HEIGHT, WIDTH), np.inf)
    materials = np.zeros((HEIGHT, WIDTH, 3))
    shade = np.ones((HEIGHT, WIDTH))
    floor = np.zeros((HEIGHT, WIDTH), dtype=bool)
    inv = 1.0 / np.where(abs(directions) < 1e-8, 1e-8, directions)
    for low, high, color in BOXES + [((0, 0, 2.68), (15, 11, 2.72), (210, 212, 202))]:
        first, second = (np.array(low) - origin) * inv, (np.array(high) - origin) * inv
        near_by_axis = np.minimum(first, second)
        near = near_by_axis.max(axis=2)
        far = np.maximum(first, second).min(axis=2)
        visible = (near > .018) & (near < far) & (near < distances)
        distances[visible] = near[visible]
        materials[visible] = color
        shade[visible] = np.array([.78, .91, 1.03])[near_by_axis[visible].argmax(axis=1)]
        floor[visible] = high[2] == 0
    finite = np.isfinite(distances)
    depth = np.where(finite, distances, 20)
    positions = origin + depth[..., None] * directions
    floor_grid = (np.mod(positions[..., 0] + .66, .48) < .018) | (np.mod(positions[..., 1], 1.18) < .017)
    shade[floor & floor_grid] *= .83
    shade *= (1 - .075 * (XX * XX + YY * YY)) * (1 / (1 + depth * .045) + .08)
    grain = np.sin(positions[..., 0] * 39 + positions[..., 1] * 11 + positions[..., 2] * 33) * 1.6
    rgb = (materials * shade[..., None] + grain[..., None] + [11, 13, 16]).clip(0, 255).astype("uint8")
    # Ignore the ceiling in the maintained map to give the orbit view a cutaway.
    usable = finite & (positions[..., 2] <= 2.4) & (depth < 15)
    return rgb, positions[usable].astype(np.float32), rgb[usable]


def encode_rgb(rgb):
    stream = io.BytesIO()
    Image.fromarray(rgb, "RGB").save(stream, "WEBP", quality=42, method=4)
    return "data:image/webp;base64," + base64.b64encode(stream.getvalue()).decode()


def encode_points(points, colors):
    packed = np.empty(len(points), dtype=[("xyz", "<i2", (3,)), ("rgb", "u1", (3,))])
    packed["xyz"] = np.rint(points * 100).astype("<i2")
    packed["rgb"] = colors
    return base64.b64encode(packed.tobytes()).decode()


def fill_nearby(rgb, supported):
    """Fill pixels at Euclidean distance <= 2 from a z-buffer hit."""
    covered = supported.copy()
    shifted = np.pad(supported, 2, constant_values=False)
    samples = np.pad(rgb, ((2, 2), (2, 2), (0, 0)), constant_values=0)
    offsets = sorted((dx * dx + dy * dy, dx, dy) for dx in range(-2, 3)
                     for dy in range(-2, 3) if 0 < dx * dx + dy * dy <= 4)
    for _, dx, dy in offsets:
        ys, xs = slice(2 + dy, HEIGHT + 2 + dy), slice(2 + dx, WIDTH + 2 + dx)
        fill = ~covered & shifted[ys, xs]
        rgb[fill] = samples[ys, xs][fill]
        covered |= fill
    return float(covered.mean())


class CausalPointMap:
    """Accumulate observed voxels and use this same snapshot for all novel views."""

    def __init__(self):
        self.voxels = set()
        self.points = np.empty((0, 3), dtype=np.float32)
        self.colors = np.empty((0, 3), dtype=np.uint8)

    def add(self, points, colors):
        grid = np.floor(points / VOXEL_SIZE).astype(np.int32)
        keys, indices = np.unique(grid, axis=0, return_index=True)
        new = []
        for key, index in zip(map(tuple, keys), indices):
            if key not in self.voxels:
                self.voxels.add(key)
                new.append(index)
        added = np.rint(points[new] * 100).astype(np.float32) / 100
        added_rgb = colors[new]
        self.points = np.concatenate((self.points, added))
        self.colors = np.concatenate((self.colors, added_rgb))
        return encode_points(added, added_rgb), len(added)

    def render(self, x, y, yaw):
        hit = np.zeros((HEIGHT, WIDTH), dtype=bool)
        rgb = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        origin, forward, right = camera(x, y, yaw)
        relative = self.points - origin
        z = relative[:, :2] @ forward
        front = z > .025
        relative, z = relative[front], z[front]
        u = (relative[:, :2] @ right) / z
        v = relative[:, 2] / z + TILT
        px = np.rint((u + .83) * ((WIDTH - 1) / 1.66)).astype(int)
        py = np.rint((.47 - v) * ((HEIGHT - 1) / 1.01)).astype(int)
        visible = (px >= 0) & (py >= 0) & (px < WIDTH) & (py < HEIGHT)
        pixels = np.ravel_multi_index((py[visible], px[visible]), hit.shape)
        order = np.argsort(z[visible], kind="stable")
        indices, first = np.unique(pixels[order], return_index=True)
        hit.flat[indices] = True
        rgb.reshape(-1, 3)[indices] = self.colors[front][visible][order[first]]
        return rgb, fill_nearby(rgb, hit)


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


def rounded_path(waypoints):
    """Round ordinary corners and retain in-place yaw on tight reversals."""
    waypoints = np.asarray(waypoints, dtype=np.float64)
    knots = [waypoints[0]]
    waypoint_knots = [0]
    for before, at, after in zip(waypoints, waypoints[1:], waypoints[2:]):
        incoming, outgoing = at - before, after - at
        length_in, length_out = np.linalg.norm(incoming), np.linalg.norm(outgoing)
        along, next_dir = incoming / length_in, outgoing / length_out
        if -.80 < float(along @ next_dir) < .999:
            cut = min(.65, .31 * length_in, .31 * length_out)
            start, end = at - along * cut, at + next_dir * cut
            u = np.linspace(0, 1, 15)[:, None]
            curve = (1 - u) ** 2 * start + 2 * u * (1 - u) * at + u ** 2 * end
            waypoint_knots.append(len(knots) + len(curve) // 2)
            knots.extend(curve)
        else:
            waypoint_knots.append(len(knots))
            knots.append(at)
    knots.append(waypoints[-1])
    waypoint_knots.append(len(knots) - 1)
    polyline = np.array(knots)
    distances = np.r_[0, np.cumsum(np.linalg.norm(np.diff(polyline, axis=0), axis=1))]
    sample = np.r_[np.arange(0, distances[-1], .075), distances[-1]]
    positions = np.column_stack([np.interp(sample, distances, axis) for axis in polyline.T])
    deltas = np.diff(positions, axis=0)
    headings = np.arctan2(deltas[:, 1], deltas[:, 0])
    headings = np.r_[headings, headings[-1]]
    steps, moving_indices = [], []
    for (x, y), heading in zip(positions, headings):
        if steps:
            previous = steps[-1][3]
            dyaw = math.atan2(math.sin(heading - previous), math.cos(heading - previous))
            turns = math.ceil(abs(dyaw) / math.radians(14))
            if turns > 1:
                px, py = steps[-1][1:3]
                for t in range(1, turns):
                    yaw = previous + dyaw * t / turns
                    steps.append([len(steps) * 3, px, py, round(yaw, 4)])
        moving_indices.append(len(steps))
        steps.append([len(steps) * 3, round(x, 3), round(y, 3), round(heading, 4)])
    seen = set()
    visits = []
    for index, point in zip(waypoint_knots, map(tuple, waypoints)):
        if point in seen:
            nearest = int(np.argmin(abs(sample - distances[index])))
            visits.append(steps[moving_indices[nearest]][0])
        seen.add(point)
    return steps, visits, float(distances[-1])


def planned_views(captures, source, phase):
    """An illustrative plan made at the source query for use at the next query."""
    for index in range(source + 2, min(source + 10, len(captures))):
        target_step, x, y, yaw = captures[index]
        offset = .17 + .16 * math.sin(index / 7 + phase)
        px, py = x - math.sin(yaw) * offset, y + math.cos(yaw) * offset
        pyaw = yaw + .13 * math.cos(index / 6 + phase)
        error = [math.hypot(px - x, py - y), abs(math.degrees(yaw - pyaw))]
        yield index, target_step, px, py, pyaw, error


def route_records(kind, waypoints, prompt, index):
    path, visits, distance = rounded_path(waypoints)
    indices = np.unique(np.r_[np.linspace(0, len(path) - 1, 56, dtype=int),
                              np.array(visits, dtype=int) // 3])
    poses = [path[i] for i in indices]
    memory = CausalPointMap()
    captures = []
    next_plan = []
    for i, (step, x, y, yaw) in enumerate(poses):
        observation, points, colors = render_observation(x, y, yaw)
        mesh_delta, added = memory.add(points, colors)
        previews = []
        for slot in range(8):
            item = {"label": "P" + str(slot + 1), "slot": slot, "valid": False}
            if slot < len(next_plan):
                target, target_step, px, py, pyaw, error = next_plan[slot]
                rgb, coverage = memory.render(px, py, pyaw)
                valid = coverage >= MIN_COVERAGE
                item.update(valid=valid, coverage=round(coverage, 6),
                            targetStep=target_step, pos=[round(px, 3), round(py, 3), .1])
                if valid:
                    item["url"] = encode_rgb(rgb)
                    if error[0] <= PAIR_DISTANCE_M and error[1] <= PAIR_YAW_DEG:
                        item.update(match=target, distanceM=round(error[0], 3), yawErrorDeg=round(error[1], 2))
            else:
                item["detailKey"] = "noPlan" if i == 0 else "noCandidatePose"
            previews.append(item)
        captures.append({
            "step": step, "rgb": encode_rgb(observation), "delta": mesh_delta, "added": added,
            "mapRev": i + 1, "query": i, "sourceQuery": i - 1, "preview": previews,
        })
        next_plan = list(planned_views(poses, i, index))
    return {"episode": f"SIM-{index:02d}", "route": kind, "prompt": prompt,
            "length": round(distance, 1), "revisits": visits, "path": path, "captures": captures}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    payload = {"synthetic": True, "bounds": BOUNDS, "minCoverage": MIN_COVERAGE,
               "routes": [route_records(*row, index=i) for i, row in enumerate(ROUTES, 1)]}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(payload, separators=(",", ":")), encoding="utf-8")


if __name__ == "__main__":
    main()
