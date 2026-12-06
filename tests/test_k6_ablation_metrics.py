import numpy as np

from trapred.eval.evaluate_k6_ablation_metrics import sample_metrics


def test_independent_oracle_modes_raw_score_selection_and_missing_endpoint():
    gt = np.zeros((1, 4, 2))
    candidates = np.array([[[[1., 0.], [1., 0.], [4., 0.], [999., 999.]],
                            [[3., 0.], [3., 0.], [1., 0.], [999., 999.]]]])
    scores = np.array([[0., 1.]])
    pred = candidates[:, 1]
    dist = np.linalg.norm(candidates - gt[:, None], axis=-1)
    result = sample_metrics(pred, dist, scores, gt, [[1, 1, 1, 0]], 1., np.zeros((1, 2)))
    np.testing.assert_allclose(result["minADE"], [2.])
    np.testing.assert_allclose(result["minFDE"], [1.])
    np.testing.assert_allclose(result["mlADE"], [7 / 3])
    np.testing.assert_allclose(result["mlFDE"], [1.])
    np.testing.assert_allclose(result["lateralMAE"], [0.])
    np.testing.assert_allclose(result["longitudinalMAE"], [7 / 3])
    np.testing.assert_allclose(result["speedMAE"], [5 / 3])
