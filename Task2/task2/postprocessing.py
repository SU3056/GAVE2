"""Apply Task2 hysteresis thresholding and vessel endpoint tracking."""
from pathlib import Path
import argparse

import numpy as np
from PIL import Image
from scipy import ndimage
from scipy.spatial import cKDTree
from skimage.graph import route_through_array
from skimage.morphology import binary_dilation, disk, skeletonize
import torch
import torch.nn.functional as F
from tqdm import tqdm

MAX_OUTPUT_BYTES = 1_000_000
MAX_GAP_PIXELS, MIN_GAP_PIXELS = 32, 3
DIRECTION_TRACE_PIXELS, MIN_DIRECTION_COSINE = 8, 0.25
PATH_MARGIN_PIXELS, MIN_PATH_PROBABILITY = 8, 0.02
MIN_PATH_MEAN_PROBABILITY, MAX_PATH_DETOUR = 0.08, 1.7
MAX_NORMALIZED_PATH_COST, MAX_CANDIDATE_PAIRS = 2.5, 400
CONNECTION_RADIUS, CLASS_LOOKUP_RADIUS = 1, 2


def double_threshold_iteration(probabilities, high, low, support=None):
    candidates = probabilities >= low
    foreground = probabilities >= high
    if support is not None:
        candidates &= support
        foreground &= support
    while True:
        expanded = F.max_pool2d(foreground.unsqueeze(1).float(), 3, 1, 1).bool().squeeze(1)
        updated = expanded & candidates
        if torch.equal(updated, foreground):
            return foreground
        foreground = updated


def postprocess_channels(probabilities, vessel_high, vessel_low, class_high, class_low):
    vessel = double_threshold_iteration(probabilities[1:2], vessel_high, vessel_low)
    support = vessel.expand(2, -1, -1)
    artery_vein = double_threshold_iteration(probabilities[[0, 2]], class_high, class_low, support=support)
    return torch.stack((artery_vein[0], vessel[0], artery_vein[1]))


def endpoint_direction(skeleton, endpoint):
    current, previous, walked = endpoint, None, [endpoint]
    for _ in range(DIRECTION_TRACE_PIXELS):
        choices = []
        cy, cx = current
        for dy in (-1, 0, 1):
            for dx in (-1, 0, 1):
                neighbor = (cy + dy, cx + dx)
                if (dy == 0 and dx == 0) or neighbor == previous:
                    continue
                ny, nx = neighbor
                if 0 <= ny < skeleton.shape[0] and 0 <= nx < skeleton.shape[1] and skeleton[ny, nx]:
                    choices.append(neighbor)
        if not choices:
            break
        if len(choices) > 1 and previous is not None:
            last = np.asarray(current, dtype=np.float32) - np.asarray(previous, dtype=np.float32)
            choices.sort(key=lambda point: float(np.dot(np.asarray(point, dtype=np.float32) - current, last)), reverse=True)
        previous, current = current, choices[0]
        walked.append(current)
    if len(walked) < 2:
        return None
    direction = np.asarray(endpoint, dtype=np.float32) - np.asarray(walked[-1], dtype=np.float32)
    norm = np.linalg.norm(direction)
    return direction / norm if norm > 0 else None


def candidate_endpoint_pairs(skeleton):
    kernel = np.ones((3, 3), dtype=np.uint8)
    kernel[1, 1] = 0
    count = ndimage.convolve(skeleton.astype(np.uint8), kernel, mode="constant", cval=0)
    endpoints = [tuple(point) for point in np.argwhere(skeleton & (count == 1))]
    if len(endpoints) < 2:
        return []
    directions = [endpoint_direction(skeleton, point) for point in endpoints]
    components, _ = ndimage.label(skeleton, structure=np.ones((3, 3), dtype=np.uint8))
    pairs = []
    for first, second in cKDTree(np.asarray(endpoints, dtype=np.float32)).query_pairs(MAX_GAP_PIXELS):
        a, b = endpoints[first], endpoints[second]
        if directions[first] is None or directions[second] is None or components[a] == components[b]:
            continue
        offset = np.asarray(b, dtype=np.float32) - a
        distance = float(np.linalg.norm(offset))
        if distance < MIN_GAP_PIXELS:
            continue
        unit = offset / distance
        ca = float(np.dot(directions[first], unit))
        cb = float(np.dot(directions[second], -unit))
        if ca >= MIN_DIRECTION_COSINE and cb >= MIN_DIRECTION_COSINE:
            pairs.append((distance + 8.0 * (2.0 - ca - cb), a, b))
    pairs.sort(key=lambda item: item[0])
    return pairs[:MAX_CANDIDATE_PAIRS]


def minimum_cost_path(probability, support, start, goal):
    y0 = max(min(start[0], goal[0]) - PATH_MARGIN_PIXELS, 0)
    y1 = min(max(start[0], goal[0]) + PATH_MARGIN_PIXELS + 1, probability.shape[0])
    x0 = max(min(start[1], goal[1]) - PATH_MARGIN_PIXELS, 0)
    x1 = min(max(start[1], goal[1]) + PATH_MARGIN_PIXELS + 1, probability.shape[1])
    local_probability, local_support = probability[y0:y1, x0:x1], support[y0:y1, x0:x1]
    start_l, goal_l = (start[0] - y0, start[1] - x0), (goal[0] - y0, goal[1] - x0)
    allowed = local_support & (local_probability >= MIN_PATH_PROBABILITY)
    allowed[start_l] = allowed[goal_l] = True
    costs = -np.log(np.clip(local_probability, 1e-4, 1.0)).astype(np.float64) + 0.05
    costs[~allowed] = np.inf
    try:
        indices, total_cost = route_through_array(costs, start_l, goal_l, fully_connected=True, geometric=True)
    except (ValueError, RuntimeError):
        return None
    if not np.isfinite(total_cost):
        return None
    path = [(int(y + y0), int(x + x0)) for y, x in indices]
    straight = float(np.linalg.norm(np.asarray(goal) - start))
    length = sum(np.sqrt(2.0) if a[0] != b[0] and a[1] != b[1] else 1.0 for a, b in zip(path, path[1:]))
    values = np.asarray([probability[y, x] for y, x in path], dtype=np.float32)
    if length > straight * MAX_PATH_DETOUR or values.mean() < MIN_PATH_MEAN_PROBABILITY or total_cost / max(length, 1.0) > MAX_NORMALIZED_PATH_COST:
        return None
    return path


def local_class(artery, vein, point):
    y, x = point
    y0, y1 = max(y - CLASS_LOOKUP_RADIUS, 0), min(y + CLASS_LOOKUP_RADIUS + 1, artery.shape[0])
    x0, x1 = max(x - CLASS_LOOKUP_RADIUS, 0), min(x + CLASS_LOOKUP_RADIUS + 1, artery.shape[1])
    a, v = artery[y0:y1, x0:x1].any(), vein[y0:y1, x0:x1].any()
    return 1 if a and not v else 2 if v and not a else 0


def track_vessels(probabilities, binary_channels, support):
    artery, vessel, vein = (binary_channels[i].astype(bool).copy() for i in range(3))
    skeleton = skeletonize(vessel)
    radius_map = ndimage.distance_transform_edt(vessel)
    used, accepted = set(), 0
    for _, start, goal in candidate_endpoint_pairs(skeleton):
        if start in used or goal in used:
            continue
        path = minimum_cost_path(probabilities[1], support, start, goal)
        if path is None:
            continue
        radius = int(np.clip(round((radius_map[start] + radius_map[goal]) / 2.0), 1, 3))
        points = np.zeros(vessel.shape, dtype=bool)
        ys, xs = zip(*path)
        points[np.asarray(ys), np.asarray(xs)] = True
        connection = binary_dilation(points, footprint=disk(max(CONNECTION_RADIUS, radius))) & support
        start_class, goal_class = local_class(artery, vein, start), local_class(artery, vein, goal)
        vessel |= connection
        if start_class == goal_class == 1:
            artery |= connection
        elif start_class == goal_class == 2:
            vein |= connection
        used.update((start, goal))
        accepted += 1
    artery &= vessel
    vein &= vessel
    return np.stack((artery, vessel, vein)), accepted


def parse_args():
    p = argparse.ArgumentParser(description="Postprocess Task2 probability maps.")
    p.add_argument("--probability-dir", type=Path, default=Path(__file__).resolve().parent / "probabilities")
    p.add_argument("--output-dir", type=Path, default=Path(__file__).resolve().parent / "Task2")
    p.add_argument("--vessel-high", type=float, default=0.5)
    p.add_argument("--vessel-low", type=float, default=0.2)
    p.add_argument("--class-high", type=float, default=0.6)
    p.add_argument("--class-low", type=float, default=0.15)
    return p.parse_args()


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for prob_path in tqdm(sorted(args.probability_dir.glob("*.npz")), desc="Task2 postprocessing"):
        data = np.load(prob_path)
        probabilities = data["probabilities"].clip(0, 1)
        support = data["support"].astype(bool)
        binary = postprocess_channels(
            torch.from_numpy(probabilities),
            args.vessel_high,
            args.vessel_low,
            args.class_high,
            args.class_low,
        ).numpy()
        tracked, count = track_vessels(probabilities, binary, support)
        output_path = args.output_dir / f"{prob_path.stem}.png"
        Image.fromarray(tracked.transpose(1, 2, 0).astype(np.uint8) * 255, mode="RGB").save(output_path, format="PNG", optimize=True, compress_level=9)
        if output_path.stat().st_size > MAX_OUTPUT_BYTES:
            raise RuntimeError(f"Output exceeds 1 MB: {output_path}")
        tqdm.write(f"{output_path.name}: added {count} tracked connection(s)")


if __name__ == "__main__":
    main()
