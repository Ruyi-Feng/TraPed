import numpy as np
import torch

from trapred.eval.metrics import batch_metrics
from trapred.eval.horizon_errors import METRICS, horizon_metrics


def test_prefix_oracle_keeps_one_mode_and_top1_keeps_score_selection():
    # A pointwise lower envelope would incorrectly give zero ADE at 2 s.
    dist = np.array([[[0., 10.], [10., 0.]]])
    result = horizon_metrics(dist, np.array([[1., 0.]]), np.ones((1, 2)))
    np.testing.assert_allclose(result["minADE"], [0., 5.])
    np.testing.assert_allclose(result["minFDE"], [0., 0.])
    np.testing.assert_allclose(result["mlADE"], [0., 5.])
    np.testing.assert_allclose(result["mlFDE"], [0., 10.])


def test_validity_uses_prefix_for_ade_and_exact_endpoint_for_fde():
    dist = np.array([[[2., 100., 4.]], [[100., 6., 8.]]])
    result = horizon_metrics(dist, np.zeros((2, 1)), np.array([[1, 0, 1], [0, 1, 1]]))
    np.testing.assert_allclose(result["mlADE"], [2., 4., 5.])
    np.testing.assert_allclose(result["mlFDE"], [2., 6., 6.])
    np.testing.assert_equal(result["n_ADE"], [1, 2, 2])
    np.testing.assert_equal(result["n_FDE"], [1, 1, 2])


def test_every_horizon_matches_existing_metrics_on_complete_futures():
    rng = np.random.default_rng(42)
    pred = rng.normal(size=(7, 6, 9, 2)).astype(np.float32)
    gt = rng.normal(size=(7, 9, 2)).astype(np.float32)
    scores = rng.normal(size=(7, 6)).astype(np.float32)
    valid = np.ones((7, 9), dtype=np.float32)
    result = horizon_metrics(np.linalg.norm(pred - gt[:, None], axis=-1), scores, valid)
    for end in range(1, 10):
        expected = batch_metrics(
            {"traj": torch.from_numpy(pred[:, :, :end]), "pi": torch.from_numpy(scores)},
            torch.from_numpy(gt[:, :end]), torch.from_numpy(valid[:, :end]),
        )
        for metric in METRICS:
            np.testing.assert_allclose(result[metric][end - 1], expected[metric], rtol=1e-6)


def test_historical_verification_matches_last_valid_endpoint_with_missing_labels():
    rng = np.random.default_rng(7)
    pred = rng.normal(size=(4, 6, 5, 2)).astype(np.float32)
    gt = rng.normal(size=(4, 5, 2)).astype(np.float32)
    scores = rng.normal(size=(4, 6)).astype(np.float32)
    valid = np.array([[1, 1, 1, 0, 0], [1, 0, 1, 1, 0],
                      [1, 1, 1, 1, 1], [1, 1, 0, 0, 0]], dtype=np.float32)
    result = horizon_metrics(np.linalg.norm(pred - gt[:, None], axis=-1), scores, valid,
                             last_valid_fde=True)
    expected = batch_metrics({"traj": torch.from_numpy(pred), "pi": torch.from_numpy(scores)},
                             torch.from_numpy(gt), torch.from_numpy(valid))
    for metric in METRICS:
        np.testing.assert_allclose(result[metric][-1], expected[metric], rtol=1e-6)
