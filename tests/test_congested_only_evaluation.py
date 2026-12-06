from __future__ import annotations

import numpy as np
import torch

from trapred.eval.evaluate_congested_only import (
    congestion_diagnostics,
    select_congested_cases,
)


def _sample(ego_speed: float, neighbor_speeds: list[float]) -> dict:
    steps = 40
    actor_count = 1 + len(neighbor_speeds)
    agents = np.zeros((actor_count, steps, 21), dtype=np.float32)
    time = np.arange(steps, dtype=np.float32) * 0.1
    speeds = [ego_speed, *neighbor_speeds]
    for actor, speed in enumerate(speeds):
        agents[actor, :, 0] = speed * (time - time[-1]) + actor * 8.0
        agents[actor, :, 6] = speed
        agents[actor, :, 19] = float(actor == 0)
        agents[actor, :, 20] = 1.0
    return {"agents": torch.from_numpy(agents)}


def test_persistent_local_low_speed_is_congested():
    result = congestion_diagnostics(
        _sample(4.0, [3.0, 5.0, 6.0]), dt=0.1
    )
    assert result is not None
    assert result["neighbor_count"] == 3
    assert result["ego_mean_speed_mps"] < 4.01
    assert result["slow_vehicle_fraction"] == 1.0


def test_fast_ego_is_not_congested():
    assert congestion_diagnostics(
        _sample(15.0, [3.0, 4.0, 5.0]), dt=0.1
    ) is None


def test_one_slow_vehicle_in_fast_traffic_is_not_congested():
    assert congestion_diagnostics(
        _sample(4.0, [15.0, 16.0, 17.0]), dt=0.1
    ) is None


def test_too_few_neighbors_is_not_congested():
    assert congestion_diagnostics(_sample(4.0, [3.0, 5.0]), dt=0.1) is None


class _FakeDataset:
    def __init__(self) -> None:
        self.samples = [
            _sample(4.0, [3.0, 5.0, 6.0]),
            _sample(14.0, [13.0, 15.0, 16.0]),
        ]
        self.index = [10, 11]
        self.rows = {
            10: {"site": "urban", "csv": "r1", "ego_id": 1},
            11: {"site": "urban", "csv": "r1", "ego_id": 2},
        }

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, index: int) -> dict:
        return self.samples[index]


def test_selector_returns_only_congested_samples():
    selected = select_congested_cases(_FakeDataset(), dt=0.1)
    assert len(selected) == 1
    assert selected[0]["sample_index"] == 0
    assert selected[0]["metadata"]["ego_id"] == 1
