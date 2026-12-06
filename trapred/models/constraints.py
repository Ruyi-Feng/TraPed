"""Traffic-rule and kinematic diagnostics for multi-modal trajectories."""
from __future__ import annotations

import torch
import torch.nn.functional as F

from trapred.data.map_tokens import SRC_CENTER
from trapred.data.windows import IDX_VALID


def _collision_terms(
    traj: torch.Tensor, batch: dict, dt: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Approximate ego/neighbor overlap using constant-velocity neighbors."""
    b, k, t, _ = traj.shape
    agents = batch["agents"].float()
    if agents.size(1) <= 1:
        zero = traj.new_zeros(b, k).float()
        return zero, zero
    last = agents[:, 1:, -1]
    neighbor_valid = last[..., IDX_VALID] > 0.5
    time = torch.arange(1, t + 1, device=traj.device, dtype=torch.float32) * dt
    neighbor_future = (
        last[..., :2].unsqueeze(2)
        + last[..., 2:4].unsqueeze(2) * time.view(1, 1, t, 1)
    )
    relative = traj.float().unsqueeze(2) - neighbor_future.unsqueeze(1)
    ego_length = agents[:, 0, -1, 11].clamp_min(3.0)
    ego_width = agents[:, 0, -1, 12].clamp_min(1.5)
    neighbor_length = last[..., 11].clamp_min(3.0)
    neighbor_width = last[..., 12].clamp_min(1.5)
    longitudinal = (
        0.5 * (ego_length.unsqueeze(1) + neighbor_length) + 0.75
    ).view(b, 1, -1, 1)
    lateral = (
        0.5 * (ego_width.unsqueeze(1) + neighbor_width) + 0.35
    ).view(b, 1, -1, 1)
    normalized = torch.sqrt(
        (relative[..., 0] / longitudinal).square()
        + (relative[..., 1] / lateral).square()
        + 1.0e-8
    )
    normalized = normalized.masked_fill(
        ~neighbor_valid[:, None, :, None], float("inf")
    )
    nearest = normalized.amin(dim=2)
    has_neighbor = neighbor_valid.any(dim=-1).view(b, 1, 1)
    violation = (nearest < 1.0) & has_neighbor
    penalty = (
        torch.relu(1.0 - nearest).square() * has_neighbor.to(nearest.dtype)
    ).mean(dim=-1)
    rate = violation.float().mean(dim=-1)
    return penalty, rate


def nearest_centerline_geometry(
    traj: torch.Tensor, batch: dict, *, map_radius: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return nearest centreline distance, tangent and coverage mask."""
    b, k, t, _ = traj.shape
    map_xy = batch["map_pts"][..., :2].float()
    poly_valid = (
        (batch["map_valid"] > 0.5) & (batch["map_src"] == SRC_CENTER)
    )
    start = map_xy[:, :, :-1].reshape(b, -1, 2)
    delta = (map_xy[:, :, 1:] - map_xy[:, :, :-1]).reshape(b, -1, 2)
    segment_valid = poly_valid.unsqueeze(-1).expand(
        -1, -1, map_xy.size(2) - 1
    ).reshape(b, -1)
    segment_valid = segment_valid & (delta.square().sum(dim=-1) > 1.0e-8)

    points = traj.float().reshape(b, k * t, 2)
    nearest = points.new_full((b, k * t), float("inf"))
    nearest_tangent = points.new_zeros((b, k * t, 2))
    # Chunk segments to keep all-mode training memory bounded.
    for offset in range(0, start.size(1), 128):
        seg_start = start[:, offset:offset + 128]
        seg_delta = delta[:, offset:offset + 128]
        seg_valid = segment_valid[:, offset:offset + 128]
        rel = points.unsqueeze(2) - seg_start.unsqueeze(1)
        denom = seg_delta.square().sum(dim=-1).unsqueeze(1).clamp_min(1.0e-8)
        fraction = (
            (rel * seg_delta.unsqueeze(1)).sum(dim=-1) / denom
        ).clamp(0.0, 1.0)
        projection = seg_start.unsqueeze(1) + fraction.unsqueeze(-1) * seg_delta.unsqueeze(1)
        distance = torch.linalg.vector_norm(points.unsqueeze(2) - projection, dim=-1)
        distance = distance.masked_fill(~seg_valid.unsqueeze(1), float("inf"))
        chunk_nearest, chunk_index = distance.min(dim=-1)
        tangent = seg_delta / torch.linalg.vector_norm(
            seg_delta, dim=-1, keepdim=True
        ).clamp_min(1.0e-8)
        tangent = tangent.gather(
            1, chunk_index.unsqueeze(-1).expand(-1, -1, 2)
        )
        update = chunk_nearest < nearest
        nearest = torch.where(update, chunk_nearest, nearest)
        nearest_tangent = torch.where(update.unsqueeze(-1), tangent, nearest_tangent)
    nearest = nearest.reshape(b, k, t)
    has_centerline = segment_valid.any(dim=-1).view(b, 1, 1)
    in_map_range = torch.linalg.vector_norm(traj.float(), dim=-1) <= map_radius
    covered = has_centerline & in_map_range & torch.isfinite(nearest)
    nearest = torch.where(covered, nearest, torch.zeros_like(nearest))
    nearest_tangent = nearest_tangent.reshape(b, k, t, 2)
    nearest_tangent = torch.where(
        covered.unsqueeze(-1), nearest_tangent, torch.zeros_like(nearest_tangent)
    )
    return nearest, nearest_tangent, covered


def trajectory_constraint_terms(
    traj: torch.Tensor,
    batch: dict,
    dt: float,
    *,
    max_accel: float = 8.0,
    max_lateral_accel: float = 4.5,
    max_jerk: float = 15.0,
    max_yaw_rate: float = 0.55,
    max_lateral_speed: float = 8.0,
    max_speed: float = 55.0,
    reverse_tolerance: float = 0.5,
    lane_radius: float = 5.0,
    max_heading_error: float = 1.0472,
    map_radius: float = 95.0,
) -> dict[str, torch.Tensor]:
    """Compute differentiable per-candidate penalties and feasibility flags.

    The ego frame uses +x as the current vehicle heading, so negative vx is a
    highway reversal.  Lane distance is evaluated only where map coverage is
    available; trajectories beyond the 100 m local map are not falsely marked.
    """
    if traj.ndim != 4 or traj.size(-1) != 2:
        raise ValueError("traj must have shape [B,K,T,2]")
    dt = max(float(dt), 1.0e-4)
    b, k, _, _ = traj.shape
    pos = torch.cat([traj.new_zeros(b, k, 1, 2), traj], dim=2).float()
    velocity = (pos[:, :, 1:] - pos[:, :, :-1]) / dt
    vx = velocity[..., 0]
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    collision_penalty, collision_violation_rate = _collision_terms(traj, batch, dt)

    observed_v = batch["agents"][:, 0, -1, 2:4].float()
    previous_v = torch.cat([
        observed_v[:, None, None].expand(-1, k, 1, -1),
        velocity[:, :, :-1],
    ], dim=2)
    acceleration = (velocity - previous_v) / dt
    accel_norm = torch.linalg.vector_norm(acceleration, dim=-1)
    lateral_accel = acceleration[..., 1].abs()
    if acceleration.size(2) > 1:
        jerk = (acceleration[:, :, 1:] - acceleration[:, :, :-1]) / dt
        jerk_norm = torch.linalg.vector_norm(jerk, dim=-1)
    else:
        jerk_norm = traj.new_zeros(b, k, 0).float()

    if velocity.size(2) > 1:
        v0, v1 = velocity[:, :, :-1], velocity[:, :, 1:]
        cross = v0[..., 0] * v1[..., 1] - v0[..., 1] * v1[..., 0]
        dot = (v0 * v1).sum(dim=-1)
        moving = (
            torch.linalg.vector_norm(v0, dim=-1) > 2.0
        ) & (torch.linalg.vector_norm(v1, dim=-1) > 2.0)
        # atan2(0, 0) has undefined gradients even when later masked out.
        safe_cross = torch.where(moving, cross.abs(), torch.zeros_like(cross))
        safe_dot = torch.where(moving, dot, torch.ones_like(dot))
        yaw_rate = torch.atan2(safe_cross, safe_dot) / dt
        yaw_excess = F.relu(yaw_rate - max_yaw_rate) / max(max_yaw_rate, 1e-4)
        yaw_penalty = (
            yaw_excess.square() * moving.to(yaw_excess.dtype)
        ).sum(dim=-1) / moving.sum(dim=-1).clamp_min(1)
        max_yaw = torch.where(
            moving, yaw_rate, torch.zeros_like(yaw_rate)
        ).amax(dim=-1)
    else:
        yaw_penalty = traj.new_zeros(b, k).float()
        max_yaw = traj.new_zeros(b, k).float()

    centre_distance, centre_tangent, covered = nearest_centerline_geometry(
        traj, batch, map_radius=map_radius
    )
    lane_excess = F.relu(centre_distance - lane_radius) / max(lane_radius, 1e-4)
    lane_penalty = (
        lane_excess.square() * covered.to(lane_excess.dtype)
    ).sum(dim=-1) / covered.sum(dim=-1).clamp_min(1)
    lane_violation_rate = (
        ((centre_distance > lane_radius) & covered).float().sum(dim=-1)
        / covered.sum(dim=-1).clamp_min(1)
    )

    moving_heading = (speed > 2.0) & covered
    heading_cosine = (
        (velocity * centre_tangent).sum(dim=-1).abs()
        / speed.clamp_min(1.0e-6)
    ).clamp(0.0, 1.0 - 1.0e-4)
    heading_cosine = torch.where(
        moving_heading, heading_cosine,
        torch.full_like(heading_cosine, 1.0 - 1.0e-4),
    )
    heading_error = torch.acos(heading_cosine)
    heading_excess = F.relu(heading_error - max_heading_error) / max(
        max_heading_error, 1.0e-4
    )
    heading_penalty = (
        heading_excess.square() * moving_heading.to(heading_excess.dtype)
    ).sum(dim=-1) / moving_heading.sum(dim=-1).clamp_min(1)

    def threshold_mean(value: torch.Tensor, limit: float) -> torch.Tensor:
        excess = F.relu(value - float(limit)) / max(float(limit), 1.0e-4)
        return excess.square().mean(dim=-1)

    reverse_excess = F.relu(-vx - float(reverse_tolerance)) / 5.0
    reverse_penalty = reverse_excess.square().mean(dim=-1)
    accel_penalty = threshold_mean(accel_norm, max_accel)
    lateral_accel_penalty = threshold_mean(lateral_accel, max_lateral_accel)
    jerk_penalty = (
        threshold_mean(jerk_norm, max_jerk)
        if jerk_norm.size(-1) else traj.new_zeros(b, k).float()
    )
    lateral_speed_penalty = threshold_mean(velocity[..., 1].abs(), max_lateral_speed)
    speed_penalty = threshold_mean(speed, max_speed)
    physics_penalty = (
        reverse_penalty + accel_penalty + lateral_accel_penalty
        + jerk_penalty + yaw_penalty + lateral_speed_penalty + speed_penalty
        + collision_penalty
    )
    map_penalty = lane_penalty + heading_penalty
    total_penalty = physics_penalty + map_penalty

    max_reverse_speed = F.relu(-vx).amax(dim=-1)
    max_acceleration = accel_norm.amax(dim=-1)
    max_lateral_acceleration = lateral_accel.amax(dim=-1)
    max_jerk_seen = (
        jerk_norm.amax(dim=-1) if jerk_norm.size(-1) else traj.new_zeros(b, k).float()
    )
    max_speed_seen = speed.amax(dim=-1)
    max_lateral_speed_seen = velocity[..., 1].abs().amax(dim=-1)
    max_heading_seen = torch.where(
        moving_heading, heading_error, torch.zeros_like(heading_error)
    ).amax(dim=-1)
    no_reverse = max_reverse_speed <= reverse_tolerance
    accel_ok = max_acceleration <= max_accel * 1.05
    lateral_accel_ok = max_lateral_acceleration <= max_lateral_accel * 1.05
    jerk_ok = max_jerk_seen <= max_jerk * 1.05
    yaw_ok = max_yaw <= max_yaw_rate * 1.05
    lateral_speed_ok = max_lateral_speed_seen <= max_lateral_speed * 1.05
    speed_ok = max_speed_seen <= max_speed * 1.05
    heading_ok = max_heading_seen <= max_heading_error * 1.05
    lane_ok = lane_violation_rate <= 0.10
    collision_ok = collision_violation_rate <= 0.02
    feasible = (
        no_reverse & accel_ok & lateral_accel_ok & jerk_ok & yaw_ok
        & lateral_speed_ok & speed_ok & collision_ok & lane_ok & heading_ok
    )
    return {
        "reverse": reverse_penalty,
        "accel": accel_penalty,
        "lateral_accel": lateral_accel_penalty,
        "jerk": jerk_penalty,
        "yaw": yaw_penalty,
        "lateral_speed": lateral_speed_penalty,
        "speed": speed_penalty,
        "collision": collision_penalty,
        "lane": lane_penalty,
        "heading": heading_penalty,
        "map": map_penalty,
        "physics": physics_penalty,
        "total": total_penalty,
        "max_reverse_speed": max_reverse_speed,
        "max_acceleration": max_acceleration,
        "max_lateral_acceleration": max_lateral_acceleration,
        "max_jerk": max_jerk_seen,
        "max_yaw_rate": max_yaw,
        "max_lateral_speed": max_lateral_speed_seen,
        "max_heading_error": max_heading_seen,
        "max_speed": max_speed_seen,
        "lane_violation_rate": lane_violation_rate,
        "collision_violation_rate": collision_violation_rate,
        "no_reverse": no_reverse,
        "lane_ok": lane_ok,
        "heading_ok": heading_ok,
        "collision_ok": collision_ok,
        "kinematic_ok": (
            no_reverse & accel_ok & lateral_accel_ok & jerk_ok
            & yaw_ok & lateral_speed_ok & speed_ok & collision_ok
        ),
        "feasible": feasible,
    }


def add_constraint_loss(
    stats: dict,
    traj: torch.Tensor,
    batch: dict,
    dt: float,
    *,
    physics_weight: float = 0.0,
    map_weight: float = 0.0,
    constraint_kwargs: dict | None = None,
) -> dict:
    """Penalize only candidates that exceed physical or map thresholds."""
    if physics_weight <= 0.0 and map_weight <= 0.0:
        return stats
    terms = trajectory_constraint_terms(traj, batch, dt, **(constraint_kwargs or {}))
    physics = terms["physics"].mean()
    map_penalty = terms["map"].mean()
    constraint = float(physics_weight) * physics + float(map_weight) * map_penalty
    result = dict(stats)
    result["loss"] = stats["loss"] + constraint
    result["constraint"] = constraint.detach()
    result["physics"] = physics.detach()
    result["map"] = map_penalty.detach()
    result["lane"] = terms["lane"].mean().detach()
    result["heading"] = terms["heading"].mean().detach()
    result["feasible_rate"] = terms["feasible"].float().mean().detach()
    return result


def safety_rerank(
    out: dict,
    batch: dict,
    dt: float,
    *,
    strength: float = 4.0,
    hard_filter: bool = True,
    constraint_kwargs: dict | None = None,
) -> tuple[dict, dict[str, torch.Tensor]]:
    """Prefer feasible candidates and prune invalid fixed-K slots.

    With a fixed tensor shape, pruning is represented by replacing every
    rejected slot with the best feasible trajectory.  If a scene has no
    feasible proposal, candidates are left intact and the least costly one is
    used as an explicit fallback rather than silently inventing a trajectory.
    """
    terms = trajectory_constraint_terms(
        out["traj"], batch, dt, **(constraint_kwargs or {})
    )
    pi = out["pi"].float() - float(strength) * terms["total"].detach()
    if hard_filter:
        feasible = terms["feasible"]
        has_feasible = feasible.any(dim=-1, keepdim=True)
        reject = has_feasible & ~feasible
        pi = pi.masked_fill(reject, -1.0e4)
    reranked = dict(out)
    reranked["pi_raw"] = out["pi"]
    reranked["pi"] = pi
    reranked["candidate_feasible"] = terms["feasible"]
    if hard_filter:
        feasible_score = pi.masked_fill(~feasible, -1.0e4)
        best = feasible_score.argmax(dim=-1)
        row = torch.arange(best.size(0), device=best.device)
        replacement = out["traj"][row, best].unsqueeze(1)
        reranked["traj"] = torch.where(
            reject.unsqueeze(-1).unsqueeze(-1), replacement, out["traj"]
        )
        if "scale" in out:
            replacement_scale = out["scale"][row, best].unsqueeze(1)
            reranked["scale"] = torch.where(
                reject.unsqueeze(-1).unsqueeze(-1), replacement_scale, out["scale"]
            )
    return reranked, terms


def constraint_batch_metrics(out: dict, batch: dict, dt: float) -> dict[str, float]:
    """Summarise candidate and selected-trajectory rule compliance."""
    terms = trajectory_constraint_terms(out["traj"], batch, dt)
    selected = out["pi"].argmax(dim=-1)
    row = torch.arange(selected.size(0), device=selected.device)
    return {
        "feasibleModeRate": float(terms["feasible"].float().mean()),
        "kinematicViolationModeRate": float((~terms["kinematic_ok"]).float().mean()),
        "noReverseModeRate": float(terms["no_reverse"].float().mean()),
        "laneCompliantModeRate": float(terms["lane_ok"].float().mean()),
        "headingCompliantModeRate": float(terms["heading_ok"].float().mean()),
        "collisionFreeModeRate": float(terms["collision_ok"].float().mean()),
        "selectedFeasibleRate": float(terms["feasible"][row, selected].float().mean()),
        "selectedReverseSpeed": float(terms["max_reverse_speed"][row, selected].mean()),
        "selectedLaneViolationRate": float(terms["lane_violation_rate"][row, selected].mean()),
        "meanConstraintPenalty": float(terms["total"].mean()),
    }
