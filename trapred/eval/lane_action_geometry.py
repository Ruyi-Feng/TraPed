"""Identify lane changes, merges, and diverges from ground-truth geometry."""

from __future__ import annotations

import numpy as np


def _points_to_polyline(query: np.ndarray, polyline: np.ndarray) -> np.ndarray:
    """Vectorized point-to-segment-polyline distance for ``query[T,2]``."""
    query = np.asarray(query, dtype=np.float64).reshape(-1, 2)
    start = np.asarray(polyline[:-1], dtype=np.float64)
    delta = np.diff(polyline.astype(np.float64), axis=0)
    denom = np.sum(delta * delta, axis=1)
    valid = denom > 1.0e-8
    fraction = np.zeros((len(query), len(start)), dtype=np.float64)
    numerator = np.sum((query[:, None, :] - start[None, :, :]) * delta[None, :, :], axis=2)
    fraction[:, valid] = np.clip(numerator[:, valid] / denom[None, valid], 0.0, 1.0)
    projection = start[None, :, :] + fraction[..., None] * delta[None, :, :]
    distance = np.linalg.norm(query[:, None, :] - projection, axis=2)
    distance[:, ~valid] = np.inf
    return distance.min(axis=1)


def _acute_angle_deg(a: np.ndarray, b: np.ndarray) -> float:
    denom = max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1.0e-8)
    cosine = float(np.clip(abs(np.dot(a, b)) / denom, 0.0, 1.0))
    return float(np.degrees(np.arccos(cosine)))


def lane_action_geometry(item: dict) -> dict | None:
    """Detect a real lane transition in the GT future, in ego coordinates."""
    points = item["map_pts"].numpy()[..., :2]
    valid = item["map_valid"].numpy() > 0.5
    source = item["map_src"].numpy()
    centres = [(i, points[i]) for i in range(len(points)) if valid[i] and int(source[i]) == 1]
    if len(centres) < 2:
        return None

    gt = item["future"].numpy()
    gt_valid = item["future_valid"].numpy() > 0.5
    gt = gt[gt_valid]
    if len(gt) < 20 or float(gt[-1, 0]) < 15.0:
        return None
    path = np.vstack([np.zeros((1, 2), dtype=np.float32), gt])
    distance = np.column_stack([
        _points_to_polyline(path, line) for _, line in centres
    ])

    # Median distance makes the assignment robust to one noisy map point.
    n_early = min(5, len(path))
    n_late = min(10, len(path))
    source_lane = int(np.argmin(np.median(distance[:n_early], axis=0)))
    target_lane = int(np.argmin(np.median(distance[-n_late:], axis=0)))
    if source_lane == target_lane:
        return None

    source_token, source_line = centres[source_lane]
    target_token, target_line = centres[target_lane]
    source_start = float(np.median(distance[:n_early, source_lane]))
    target_start = float(np.median(distance[:n_early, target_lane]))
    source_end = float(np.median(distance[-n_late:, source_lane]))
    target_end = float(np.median(distance[-n_late:, target_lane]))
    start_margin = target_start - source_start
    end_margin = source_end - target_end
    if source_start > 2.8 or target_end > 2.8:
        return None
    if start_margin < 0.75 or end_margin < 0.75:
        return None

    nearest = distance.argmin(axis=1)
    if float(np.mean(nearest[:n_early] == source_lane)) < 0.60:
        return None
    if float(np.mean(nearest[-n_late:] == target_lane)) < 0.70:
        return None

    transition = distance[:, source_lane] - distance[:, target_lane]
    crossings = np.flatnonzero(transition >= 0.0)
    if not len(crossings):
        return None
    switch_step = int(crossings[0])
    if switch_step < 3 or switch_step > len(path) - 5:
        return None
    lateral_shift = float(gt[-1, 1] - gt[0, 1])
    if abs(lateral_shift) < 1.6:
        return None

    # Exclude two centreline fragments that merely continue the same lane.
    pair_sep = _points_to_polyline(source_line, target_line)
    if float(pair_sep.max()) < 2.2:
        return None

    # A merge is a lane transition whose source line approaches the target line
    # in the forward (+x) direction; otherwise it is an ordinary lane change.
    order = np.argsort(source_line[:, 0])
    oriented = source_line[order]
    band = max(3, len(oriented) // 4)
    backward_sep = float(np.median(_points_to_polyline(oriented[:band], target_line)))
    forward_sep = float(np.median(_points_to_polyline(oriented[-band:], target_line)))
    convergence = backward_sep - forward_sep
    if convergence > 1.5 and forward_sep < 4.5:
        action_type = "merge"
    elif convergence < -1.5 and backward_sep < 4.5:
        # The source and destination share a common upstream section then
        # separate forward of the ego: mainline -> exit ramp.
        action_type = "diverge"
    elif abs(convergence) <= 1.5:
        action_type = "lane_change"
    else:
        # Reject ambiguous or non-topological transitions.
        return None

    switch_xy = path[switch_step]
    score = (
        min(start_margin, 5.0) + min(end_margin, 5.0)
        + 0.7 * min(abs(lateral_shift), 6.0)
        + (1.5 if action_type == "merge" else 0.0)
    )
    return {
        "score": float(score),
        "action_type": action_type,
        "source_token": int(source_token),
        "target_token": int(target_token),
        "switch_step": switch_step,
        "switch_x": float(switch_xy[0]),
        "switch_y": float(switch_xy[1]),
        "lateral_shift": lateral_shift,
        "source_start_distance": source_start,
        "target_end_distance": target_end,
        "start_lane_margin": float(start_margin),
        "end_lane_margin": float(end_margin),
        "backward_lane_separation": backward_sep,
        "forward_lane_separation": forward_sep,
        "convergence": float(convergence),
    }
