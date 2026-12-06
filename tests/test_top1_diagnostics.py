import numpy as np
import pytest
import json

from trapred.eval.evaluate_top1_diagnostics import top1_metrics


def test_temporal_extrema_exclude_invalid_points_and_observed_origin():
    gt = np.zeros((1, 4, 2))
    pred = np.array([[[3., 4.], [300., 400.], [0., 2.], [6., 8.]]])
    result = top1_metrics(pred, gt, [[1, 0, 1, 1]], 1., np.zeros((1, 2)))
    np.testing.assert_allclose(result["mlADE"], [17 / 3])
    np.testing.assert_allclose(result["mlFDE"], [10])
    np.testing.assert_allclose(result["top1MinDE"], [2])
    np.testing.assert_allclose(result["top1MaxDE"], [10])
    np.testing.assert_allclose(result["longitudinalMAE"], [3])
    np.testing.assert_allclose(result["lateralMAE"], [14 / 3])
    np.testing.assert_allclose(result["speedMAE"], [(5 + np.sqrt(72)) / 2])
    np.testing.assert_array_equal(result["validSpeedIntervals"], [2])


def test_scalar_speed_differs_from_velocity_vector_and_masks_last_label():
    gt = np.array([[[1., 0.], [2., 0.], [0., 0.]]])
    pred = np.array([[[0., 1.], [0., 2.], [900., 900.]]])
    result = top1_metrics(pred, gt, [[1, 1, 0]], .1, np.zeros((1, 2)))
    np.testing.assert_allclose(result["speedMAE"], [0])
    np.testing.assert_allclose(result["velocityVectorError"], [10 * np.sqrt(2)])
    np.testing.assert_allclose(result["mlFDE"], [2 * np.sqrt(2)])


def test_directional_errors_are_absolute_and_sample_aggregation_is_equal_weight():
    gt = np.zeros((2, 3, 2))
    pred = np.array([[[1., -2.], [-1., 2.], [0., 0.]], [[3., -4.], [0., 0.], [0., 0.]]])
    result = top1_metrics(pred, gt, [[1, 1, 0], [1, 0, 0]], 1., np.zeros((2, 2)))
    assert result["lateralMAE"].mean() == 3
    assert result["longitudinalMAE"].mean() == 2
    with pytest.raises(ValueError):
        top1_metrics(pred, gt, np.zeros((2, 3)), 1., np.zeros((2, 2)))


def test_zero_trajectory_has_zero_metrics_including_first_speed_interval():
    origin = np.array([[4., 7.]])
    gt = np.broadcast_to(origin[:, None], (1, 3, 2)).copy()
    result = top1_metrics(gt, gt, np.ones((1, 3)), .1, origin)
    for key, value in result.items():
        if key not in ("validPoints", "validSpeedIntervals"):
            np.testing.assert_array_equal(value, [0.])


def test_fresh_evaluation_runs_without_deleted_historical_cache(tmp_path, monkeypatch):
    import trapred.eval.evaluate_top1_diagnostics as evaluation

    cache = tmp_path / "cache"
    cache.mkdir()
    arrays = {
        "agents": np.zeros((2, 1, 5, 21), np.float32),
        "future": np.zeros((2, 3, 2), np.float32),
        "future_valid": np.ones((2, 3), np.float32),
        "map_pts": np.zeros((2, 1, 2, 7), np.float32),
        "map_src": np.zeros((2, 1), np.int64),
        "map_mark": np.zeros((2, 1), np.int64),
        "map_valid": np.ones((2, 1), np.float32),
    }
    for name, values in arrays.items():
        np.save(cache / f"{name}.npy", values)
    rows = [{"i": i, "split": "test", "site": "Synthetic", "csv": "recording",
             "ego_id": i, "start_frame": 0, "t_last": 4} for i in range(2)]
    (cache / "meta.json").write_text(json.dumps({"fps": 10, "rows": rows, "configured_sites": ["Synthetic"]}))
    for scenario in ("merge", "congested"):
        for suffix in ("", "_formal_k6"):
            directory = tmp_path / f"{scenario}_only_test{suffix}"
            directory.mkdir()
            (directory / f"{scenario}_cases.csv").write_text(
                "sample_index,site,csv,ego_id,start_frame,t_last\n0,Synthetic,recording,0,0,4\n")
    monkeypatch.setattr(evaluation, "SPECS", (("CV", "", "cv"),))
    output = tmp_path / "results"
    assert evaluation.main(["--root", str(tmp_path), "--output-dir", str(output), "--device", "cpu"]) == 0
    results = json.loads((output / "top1_metrics.json").read_text())
    assert [row["n_samples"] for row in results] == [2, 1, 1]
    assert all(row["speedMAE"] == 0 and row["mlADE"] == 0 for row in results)
    assert "historical_cache_unavailable" in (output / "historical_prediction_checks.csv").read_text(encoding="utf-8-sig")
    assert "passed" in (output / "metric_consistency_checks.csv").read_text(encoding="utf-8-sig")
    assert all((output / f"top1_metrics_{scope}.csv").exists() for scope in ("all", "merge", "congested"))
