"""Check that QCNet comparisons use aligned scenarios and six error columns."""
import csv
import json

import pytest

from trapred.exp.run_qcnet_baseline import BASELINES, METRICS, RUN, summarize, verify_cases


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_three_scenario_table_reads_current_proposed_and_excludes_old_ours(tmp_path):
    metrics = {key: float(i + 1) for i, key in enumerate(METRICS)}
    run_dir = tmp_path / RUN
    write_json(tmp_path / "top3loss-full-cumulative6/metrics_test_mat_cvae.json", metrics)
    write_json(run_dir / "metrics_test_qcnet.json", metrics)
    for run, arch in BASELINES.values():
        write_json(tmp_path / run / f"metrics_test_{arch}.json", metrics)
    write_json(tmp_path / "metrics_test_cv.json", {
        "minADE": 8.0, "minFDE": 9.0, "mlADE": 8.0, "mlFDE": 9.0,
    })
    for scenario in ("merge", "congested"):
        old_results = {name: {"overall": metrics} for name in (*BASELINES, "CV")}
        old_results["Ours-Top3Loss-K6"] = {"overall": {key: 999.0 for key in METRICS}}
        write_json(tmp_path / f"{scenario}_only_test/{scenario}_only_report.json", {
            "results": old_results,
        })
        write_json(tmp_path / f"{scenario}_only_test_formal_k6/metrics_{scenario}_Ours-Top3Loss-K6.json", {
            "overall": metrics,
        })
        write_json(run_dir / f"{scenario}_only_test/metrics_{scenario}_QCNet.json", {
            "overall": metrics,
        })
    summarize(tmp_path, run_dir)
    with (tmp_path / "qcnet_vs_baselines_three_scenarios.csv").open(encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["scenario", "model", *METRICS]
        rows = list(reader)
    assert len(rows) == 24
    assert sum(row["model"] == "QCNet" for row in rows) == 3
    assert sum(row["model"] == "Proposed" for row in rows) == 3
    assert all(float(row["minADE"]) == metrics["minADE"]
               for row in rows if row["model"] == "Proposed")
    cv = next(row for row in rows if row["scenario"] == "All scenarios" and row["model"] == "CV")
    assert float(cv["top3FDE"]) == 9.0


def test_case_alignment_rejects_different_sample_even_when_counts_match(tmp_path):
    run_dir = tmp_path / RUN
    current = run_dir / "merge_only_test/merge_cases.csv"
    reference = tmp_path / "merge_only_test_formal_k6/merge_cases.csv"
    current.parent.mkdir(parents=True)
    reference.parent.mkdir(parents=True)
    current.write_text("sample_index,ego_id\n10,42\n", encoding="utf-8-sig")
    reference.write_text("sample_index,ego_id\n10,42\n", encoding="utf-8-sig")
    verify_cases(tmp_path, run_dir, "merge")
    current.write_text("sample_index,ego_id\n11,42\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="differs"):
        verify_cases(tmp_path, run_dir, "merge")
