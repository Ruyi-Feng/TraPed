from __future__ import annotations

import numpy as np
import pytest

import trapred.eval.evaluate_merge_only as merge_eval


class _FakeDataset:
    def __init__(self) -> None:
        self.index = list(range(5))
        self.rows = {
            0: {"site": "A", "csv": "r1", "ego_id": 7, "t_last": 100},
            1: {"site": "A", "csv": "r1", "ego_id": 7, "t_last": 105},
            2: {"site": "A", "csv": "r1", "ego_id": 7, "t_last": 300},
            3: {"site": "A", "csv": "r1", "ego_id": 8, "t_last": 100},
            4: {"site": "B", "csv": "r2", "ego_id": 9, "t_last": 100},
        }
        self.future = np.zeros((5, 60, 2), dtype=np.float32)

    def __len__(self) -> int:
        return len(self.index)

    def __getitem__(self, index: int) -> dict:
        return {"fake_index": index}


def _geometry(index: int) -> dict | None:
    action = {0: "merge", 1: "merge", 2: "merge", 3: "lane_change", 4: "diverge"}[index]
    if action != "merge":
        return {"action_type": action, "switch_step": 30, "score": 1.0}
    switch = {0: 20, 1: 29, 2: 31}[index]
    return {"action_type": action, "switch_step": switch, "score": float(index)}


def test_event_selection_keeps_only_merge_and_deduplicates(monkeypatch):
    monkeypatch.setattr(
        merge_eval, "lane_action_geometry", lambda item: _geometry(item["fake_index"])
    )
    selected = merge_eval.select_merge_cases(
        _FakeDataset(), selection_unit="event", event_gap_steps=80
    )

    assert [row["sample_index"] for row in selected] == [1, 2]
    assert [row["overlapping_window_count"] for row in selected] == [2, 1]
    assert all(row["action_type"] == "merge" for row in selected)
    assert [row["case_id"] for row in selected] == [1, 2]


def test_window_selection_keeps_every_merge_window(monkeypatch):
    monkeypatch.setattr(
        merge_eval, "lane_action_geometry", lambda item: _geometry(item["fake_index"])
    )
    selected = merge_eval.select_merge_cases(
        _FakeDataset(), selection_unit="window", event_gap_steps=80
    )
    assert [row["sample_index"] for row in selected] == [0, 1, 2]


def test_parse_model_specs_rejects_duplicate_names():
    with pytest.raises(ValueError, match="duplicate model name"):
        merge_eval.parse_model_specs(["ours=a.pt", "ours=b.pt"])


def test_invalid_selection_unit_is_rejected():
    with pytest.raises(ValueError, match="selection_unit"):
        merge_eval.select_merge_cases(_FakeDataset(), selection_unit="vehicle")
