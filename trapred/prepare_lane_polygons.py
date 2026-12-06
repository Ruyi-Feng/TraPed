"""Convert Frenet lane-boundary clicks into CitySim-style lane polygons.

The input format is the ``line_pos.npy`` written by ``ref_code/frenet.py``:
each row is ``[x_px, y_px, boundary_id]``.  A polynomial is fitted to every
boundary and evaluated from the left to the right image edge.  Adjacent fitted
boundaries are then joined into closed lane outlines compatible with
``LaneEdgeBasemap.from_npy``.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Sequence

import cv2
import numpy as np

from fig.data.lane_polygon_preview import render_preview, write_preview_image
from trapred.data.basemap import LaneEdgeBasemap


def _read_image(path: str | Path) -> np.ndarray:
    """Read an image even when its Windows path contains non-ASCII text."""
    path = Path(path)
    image = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"unable to read background image: {path}")
    return image


def load_boundary_points(path: str | Path) -> list[np.ndarray]:
    raw = np.load(str(path), allow_pickle=False)
    if raw.ndim != 2 or raw.shape[1] != 3:
        raise ValueError(f"{path}: expected an [N, 3] array, got {raw.shape}")
    if not np.isfinite(raw).all():
        raise ValueError(f"{path}: boundary array contains non-finite values")

    ids = raw[:, 2].astype(np.int64)
    if not np.allclose(raw[:, 2], ids):
        raise ValueError(f"{path}: boundary ids must be integers")
    unique = np.unique(ids)
    if not np.array_equal(unique, np.arange(unique.size)):
        raise ValueError(f"{path}: boundary ids must be contiguous from zero")

    boundaries: list[np.ndarray] = []
    for boundary_id in unique:
        points = raw[ids == boundary_id, :2].astype(np.float64)
        points = points[np.argsort(points[:, 0])]
        if points.shape[0] < 2:
            raise ValueError(f"boundary {boundary_id} has fewer than two points")
        if np.any(np.diff(points[:, 0]) <= 0):
            raise ValueError(f"boundary {boundary_id} has duplicate/reversed x values")
        boundaries.append(points)
    return boundaries


def fit_boundaries(
    points_by_boundary: Sequence[np.ndarray],
    *,
    image_width: int,
    samples: int = 128,
    max_degree: int | None = None,
) -> tuple[list[np.ndarray], list[np.ndarray]]:
    """Fit the Frenet-style polynomials and sample them at the image edges."""
    if image_width < 2:
        raise ValueError("image_width must be at least two pixels")
    if samples < 2:
        raise ValueError("samples must be at least two")
    xs = np.linspace(0.0, float(image_width - 1), samples)
    curves: list[np.ndarray] = []
    coefficients: list[np.ndarray] = []
    for points in points_by_boundary:
        # Frenet.creat_lane uses degree = number of marked points - 1.  Keep
        # that convention by default, with an optional cap for other sites.
        degree = points.shape[0] - 1
        if max_degree is not None:
            degree = min(degree, max_degree)
        coeff = np.polyfit(points[:, 0], points[:, 1], degree)
        ys = np.polyval(coeff, xs)
        curves.append(np.column_stack([xs, ys]))
        coefficients.append(coeff)
    return curves, coefficients


def build_lane_polygons(
    fitted_boundaries: Sequence[np.ndarray],
    *,
    image_height: int,
) -> np.ndarray:
    """Join adjacent upper/lower boundaries into CitySim-style outlines."""
    if len(fitted_boundaries) < 2:
        raise ValueError("at least two boundaries are required")

    polygons = np.empty(len(fitted_boundaries) - 1, dtype=object)
    for lane_id, (upper, lower) in enumerate(
        zip(fitted_boundaries[:-1], fitted_boundaries[1:])
    ):
        if upper.shape != lower.shape or upper.shape[1] != 2:
            raise ValueError("all fitted boundaries must have matching [N, 2] shapes")
        gap = lower[:, 1] - upper[:, 1]
        if np.any(gap <= 0):
            raise ValueError(f"boundaries {lane_id}/{lane_id + 1} cross")
        if upper[:, 1].min() < 0 or lower[:, 1].max() > image_height - 1:
            raise ValueError(f"lane {lane_id} extrapolates outside the image")

        # CitySim polygons are object-array items shaped [K, 1, 2].  The first
        # and last vertices are not duplicated; consumers close the outline.
        outline = np.concatenate([upper, lower[::-1]], axis=0)
        polygons[lane_id] = np.rint(outline).astype(np.int32)[:, None, :]
    return polygons


def convert(
    line_npy: str | Path,
    background_path: str | Path,
    output_dir: str | Path,
    *,
    samples: int = 128,
    max_degree: int | None = None,
) -> dict:
    background = _read_image(background_path)
    height, width = background.shape[:2]
    clicked = load_boundary_points(line_npy)
    curves, coefficients = fit_boundaries(
        clicked,
        image_width=width,
        samples=samples,
        max_degree=max_degree,
    )
    polygons = build_lane_polygons(curves, image_height=height)

    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    lane_path = output_dir / "RenminluLanes.npy"
    preview_path = output_dir / "renminlu_lane_polygons_preview.jpg"
    report_path = output_dir / "renminlu_lane_polygons_report.json"
    np.save(lane_path, polygons, allow_pickle=True)
    write_preview_image(preview_path, render_preview(background, polygons, curves, clicked))

    # Load the saved file through the production adapter, rather than merely
    # trusting the in-memory representation.
    loaded = LaneEdgeBasemap.from_npy(lane_path, pixel_per_meter=1.0)
    centers = loaded.as_lane_centerline_polylines(n_samples=20)
    gaps = [
        fitted_boundaries[1][:, 1] - fitted_boundaries[0][:, 1]
        for fitted_boundaries in zip(curves[:-1], curves[1:])
    ]
    report = {
        "source_line_npy": str(Path(line_npy)),
        "source_background": str(Path(background_path)),
        "image_width": width,
        "image_height": height,
        "boundary_count": len(curves),
        "lane_polygon_count": loaded.n_lanes(),
        "derived_centerline_count": len(centers),
        "samples_per_boundary": samples,
        "fit_degrees": [len(c) - 1 for c in coefficients],
        "boundary_y_at_left": [round(float(c[0, 1]), 3) for c in curves],
        "boundary_y_at_right": [round(float(c[-1, 1]), 3) for c in curves],
        "lane_gap_px_min": [round(float(g.min()), 3) for g in gaps],
        "lane_gap_px_max": [round(float(g.max()), 3) for g in gaps],
        "compatible_item_shapes": [list(np.asarray(p).shape) for p in polygons],
        "lane_npy": str(lane_path.resolve()),
        "preview": str(preview_path.resolve()),
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main() -> None:
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--line-npy", required=True)
    parser.add_argument("--background", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--samples", type=int, default=128)
    parser.add_argument("--max-degree", type=int, default=None)
    args = parser.parse_args()
    report = convert(
        args.line_npy,
        args.background,
        args.output_dir,
        samples=args.samples,
        max_degree=args.max_degree,
    )
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
