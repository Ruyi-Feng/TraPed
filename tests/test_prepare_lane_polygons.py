import numpy as np
import cv2

from trapred.data.basemap import LaneEdgeBasemap
from trapred.data.lane_marking import extract_from_site
from trapred.prepare_lane_polygons import (
    build_lane_polygons,
    fit_boundaries,
    load_boundary_points,
)


def test_frenet_boundaries_become_citysim_polygons(tmp_path):
    raw = np.array(
        [
            [10, 20, 0],
            [50, 22, 0],
            [90, 20, 0],
            [10, 30, 1],
            [50, 32, 1],
            [90, 30, 1],
            [10, 43, 2],
            [50, 45, 2],
            [90, 43, 2],
        ],
        dtype=np.float64,
    )
    line_path = tmp_path / "line_pos.npy"
    np.save(line_path, raw)

    clicked = load_boundary_points(line_path)
    fitted, _ = fit_boundaries(clicked, image_width=101, samples=16)
    polygons = build_lane_polygons(fitted, image_height=64)

    assert len(polygons) == 2
    assert all(np.asarray(poly).shape == (32, 1, 2) for poly in polygons)
    assert all(np.asarray(poly)[0, 0, 0] == 0 for poly in polygons)
    assert all(np.asarray(poly)[15, 0, 0] == 100 for poly in polygons)

    lane_path = tmp_path / "SyntheticLanes.npy"
    np.save(lane_path, polygons, allow_pickle=True)
    loaded = LaneEdgeBasemap.from_npy(lane_path, pixel_per_meter=1.0)
    assert loaded.n_lanes() == 2
    assert len(loaded.as_lane_centerline_polylines(n_samples=20)) == 2


def test_lane_marking_image_supports_unicode_windows_path(tmp_path):
    site = tmp_path / "人民路"
    site.mkdir()
    polygons = np.empty(1, dtype=object)
    polygons[0] = np.array(
        [[[0, 10]], [[99, 10]], [[99, 30]], [[0, 30]]], dtype=np.int32
    )
    lane_path = site / "RenminluLanes.npy"
    image_path = site / "底图.jpg"
    np.save(lane_path, polygons, allow_pickle=True)
    ok, encoded = cv2.imencode(".jpg", np.zeros((50, 100, 3), np.uint8))
    assert ok
    encoded.tofile(image_path)

    assert extract_from_site(lane_path, image_path) == []
