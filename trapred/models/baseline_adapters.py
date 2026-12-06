"""Input-only adapters from TraPed tensors to published baseline schemas.

No road relation is inferred.  A centerline polyline contributes only its own
ordered segments; predecessor/successor links therefore exist solely inside
that polyline.  Left/right, intersection, traffic-control and turn metadata
remain unavailable instead of being guessed from geometry.
"""
from __future__ import annotations

import torch

from trapred.data.map_tokens import SRC_CENTER
from trapred.data.windows import IDX_VALID


def actor_displacements(agents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return Argoverse-style motion vectors, validity and current centers."""
    xy = agents[..., :2]
    valid = agents[..., IDX_VALID] > 0.5
    delta = torch.zeros_like(xy)
    pair_valid = valid[..., 1:] & valid[..., :-1]
    delta[..., 1:, :] = (xy[..., 1:, :] - xy[..., :-1, :]) * pair_valid.unsqueeze(-1)
    feats = torch.cat([delta, valid.unsqueeze(-1).to(xy.dtype)], dim=-1)
    return feats, valid, xy[..., -1, :]


def centerlines_to_lane_segments(batch: dict) -> dict[str, torch.Tensor]:
    """Convert centerline polylines into ordered segment nodes.

    Output tensors retain the ``[B, polyline, segment]`` axes so LaneGCN can
    apply exact within-polyline predecessor/successor propagation without
    constructing any unavailable cross-lane topology.
    """
    points = batch["map_pts"][..., :2]
    line_valid = (batch["map_valid"] > 0.5) & (batch["map_src"] == SRC_CENTER)
    start, end = points[..., :-1, :], points[..., 1:, :]
    vectors = end - start
    centers = 0.5 * (start + end)
    segment_valid = line_valid.unsqueeze(-1) & (vectors.square().sum(dim=-1) > 1.0e-8)
    return {
        "centers": centers,
        "vectors": vectors,
        "valid": segment_valid,
        # These fields are present in the published schemas but unavailable
        # from the supplied centerline-only map.
        "turn": torch.zeros(*segment_valid.shape, 2, device=points.device, dtype=points.dtype),
        "control": torch.zeros_like(segment_valid, dtype=points.dtype),
        "intersection": torch.zeros_like(segment_valid, dtype=points.dtype),
    }


def last_actor_heading(agents: torch.Tensor) -> torch.Tensor:
    """Relative actor heading used by HiVT's node-centric rotation."""
    return torch.atan2(agents[:, :, -1, 8], agents[:, :, -1, 9])
