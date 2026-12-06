"""Check that NDPNet comparisons use aligned scenarios and six error columns."""
import csv
import json
from pathlib import Path
import shutil

import pytest

from trapred.exp.run_ndpnet_baseline import BASELINES, METRICS, RUN, summarize, verify_cases


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data), encoding="utf-8")


def test_three_scenario_table_reads_current_proposed_and_excludes_old_ours(tmp_path):
    metrics = {key: float(i + 1) for i, key in enumerate(METRICS)}
    run_dir = tmp_path / RUN
    write_json(tmp_path / "top3loss-full-cumulative6/metrics_test_mat_cvae.json", metrics)
    write_json(run_dir / "metrics_test_ndpnet.json", metrics)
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
        write_json(run_dir / f"{scenario}_only_test/metrics_{scenario}_NDPNet.json", {
            "overall": metrics,
        })
    summarize(tmp_path, run_dir)
    with (tmp_path / "ndpnet_vs_baselines_three_scenarios.csv").open(encoding="utf-8-sig") as handle:
        reader = csv.DictReader(handle)
        assert reader.fieldnames == ["scenario", "model", *METRICS]
        rows = list(reader)
    assert len(rows) == 24
    assert sum(row["model"] == "NDPNet" for row in rows) == 3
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


@pytest.mark.parametrize("variant", ["full", "mini"])
def test_launch_train_evaluate_resume_and_signature_isolation(tmp_path, monkeypatch, variant):
    """Exercise orchestration with fake training/evaluation, never touch real runs."""
    import torch
    import trapred.exp.run_ndpnet_baseline as runner
    source = Path(runner.__file__).resolve().parents[2]
    repo = tmp_path / "repo"
    for relative in ("configs/ndpnet_baseline.yaml", "configs/ndpnet_mini.yaml", "trapred/models/ndpnet.py"):
        destination = repo / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source / relative, destination)
    shutil.copytree(source / "trapred/models/ndpnet_impl", repo / "trapred/models/ndpnet_impl")
    monkeypatch.setattr(runner, "__file__", str(repo / "trapred/exp/run_ndpnet_baseline.py"))
    monkeypatch.chdir(repo)
    root = repo / "outputs/MultiSiteRenminluV4"
    mini = variant == "mini"
    run_name = runner.MINI_RUN if mini else RUN
    run_dir = root / run_name
    label = "NDPNet-mini" if mini else "NDPNet"
    prefix = "ndpnet_mini" if mini else "ndpnet"
    other_dir = root / (RUN if mini else runner.MINI_RUN)
    other_dir.mkdir(parents=True)
    sentinel = other_dir / "best_ndpnet.pt"
    sentinel.write_bytes(b"other experiment must stay unchanged")
    write_json(root / "cache/meta.json", {"t_in": 80, "t_out": 60,
               "configured_sites": ["ExpresswayA", "FreewayD", "FreewayC", "Renminlu"]})
    metrics = {key: float(i + 1) for i, key in enumerate(METRICS)}
    write_json(root / "top3loss-full-cumulative6/metrics_test_mat_cvae.json", metrics)
    write_json(root / "metrics_test_cv.json", metrics)
    for run, arch in BASELINES.values():
        write_json(root / run / f"metrics_test_{arch}.json", metrics)
    for scenario in ("merge", "congested"):
        directory = root / f"{scenario}_only_test_formal_k6"
        write_json(directory / f"metrics_{scenario}_Ours-Top3Loss-K6.json", {"overall": metrics})
        (directory / f"{scenario}_cases.csv").write_text("sample_index,ego_id\n10,42\n", encoding="utf-8-sig")
        write_json(root / f"{scenario}_only_test/{scenario}_only_report.json", {
            "results": {name: {"overall": metrics} for name in (*BASELINES, "CV")}})
    calls = []

    def option(arguments, name):
        return arguments[arguments.index(name) + 1]

    def fake_step(name, arguments, log_dir):
        calls.append((name, arguments))
        assert log_dir == root / f"{prefix}_baseline_logs"
        if name == "10-train-ndpnet":
            assert option(arguments, "--d-model") == ("52" if mini else "128")
            assert option(arguments, "--nhead") == ("4" if mini else "8")
            assert option(arguments, "--run-name") == run_name
            assert option(arguments, "--social-layers") == option(arguments, "--decoder-layers") == "2"
            torch.save({"epoch": 64}, run_dir / "last.pt")
            (run_dir / "best_ndpnet.pt").write_bytes(b"fake checkpoint")
            write_json(run_dir / "history_ndpnet.json", [{**metrics, "train_loss": 1., "checkpoint_score": 1.}])
        elif name.startswith("20-all-"):
            split = option(arguments, "--split")
            assert option(arguments, "--run-name") == run_name
            write_json(run_dir / f"metrics_{split}_ndpnet.json", metrics)
        elif name.startswith("21-"):
            scenario = name.split("-")[1]
            assert option(arguments, "--model") == f"{label}={run_dir / 'best_ndpnet.pt'}"
            directory = Path(option(arguments, "--output-dir"))
            write_json(directory / f"metrics_{scenario}_{label}.json", {"overall": metrics})
            write_json(directory / f"{scenario}_only_report.json", {})
            shutil.copyfile(root / f"{scenario}_only_test_formal_k6/{scenario}_cases.csv",
                            directory / f"{scenario}_cases.csv")

    monkeypatch.setattr(runner, "run_step", fake_step)
    assert runner.main(["--variant", variant]) == 0
    assert (run_dir / ".train_complete").is_file()
    with (root / f"{prefix}_vs_baselines_three_scenarios.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert sum(row["model"] == label for row in rows) == 3
    signature = runner.read_json(run_dir / ".ndpnet_experiment.json")
    assert signature["ndpnet_config"]["head_dim"] == (13 if mini else 16)
    assert signature["ndpnet_config"]["num_freq_bands"] == 64
    if not mini:
        from dataclasses import asdict
        from trapred.config import NDPNetCfg
        assert signature["experiment"] == "ndpnet-upstream-native-v1"
        assert signature["ndpnet_config"] == asdict(NDPNetCfg())
        assert signature["train_settings"] == {
            "dim": 128, "heads": 8, "map_layers": 1, "agent_layers": 2,
            "decoder_layers": 2, "modes": 6, "batch": 8, "accum": 4,
            "lr": 0.0002, "weight_decay": 0.1, "dropout": 0.1,
            "grad_clip": 0.5, "checkpoint_metric": "reliable"}
    calls.clear()
    assert runner.main(["--variant", variant, "--stage", "Train", "--skip-tests"]) == 0
    assert calls == []
    (run_dir / ".train_complete").unlink()
    assert runner.main(["--variant", variant, "--stage", "Train", "--skip-tests"]) == 0
    assert "--resume" in calls[0][1]
    calls.clear()
    assert runner.main(["--variant", variant, "--stage", "Evaluate"]) == 0
    assert {name for name, _ in calls} == {"30-baseline-summary", "31-baseline-table", "32-model-complexity"}
    assert sentinel.read_bytes() == b"other experiment must stay unchanged"
    config = repo / ("configs/ndpnet_mini.yaml" if mini else "configs/ndpnet_baseline.yaml")
    config.write_text(config.read_text(encoding="utf-8") + "\n# changed\n", encoding="utf-8")
    with pytest.raises(ValueError, match="configuration changed"):
        runner.main(["--variant", variant, "--stage", "Train", "--skip-tests"])


@pytest.mark.parametrize("table", ["proposed", "baselines"])
def test_comparison_tables_keep_mini_and_full_separate(tmp_path, table):
    from trapred.eval.summarize_8s6s_baselines import main as baseline_main, MODELS
    from trapred.eval.summarize_proposed_comparison import main as proposed_main
    from trapred.exp.run_ndpnet_baseline import MINI_RUN
    metrics = {key: float(i + 1) for i, key in enumerate(METRICS)}
    metrics["by_site"] = {"ExpresswayA": dict(metrics)}
    for relative, _ in MODELS.values():
        write_json(tmp_path / relative, metrics)
    write_json(tmp_path / "top3loss-full-cumulative6/metrics_test_mat_cvae.json", metrics)
    write_json(tmp_path / RUN / "metrics_test_ndpnet.json", metrics)
    write_json(tmp_path / MINI_RUN / "metrics_test_ndpnet.json", {**metrics, "minADE": 0.5})
    if table == "proposed":
        proposed_main(["--root", str(tmp_path)])
        path = tmp_path / "simplified_main_vs_baselines_test_summary.csv"
    else:
        baseline_main(["--root", str(tmp_path), "--ours-run", "top3loss-full-cumulative6"])
        path = tmp_path / "baseline_8s6s_summary.csv"
    with path.open(encoding="utf-8-sig") as handle:
        rows = {row["model"]: row for row in csv.DictReader(handle)}
    assert float(rows["NDPNet-mini"]["minADE"]) == 0.5
    assert float(rows["NDPNet"]["minADE"]) == metrics["minADE"]


def test_complexity_collection_and_plot_use_mini_checkpoint(tmp_path, monkeypatch):
    import torch
    from trapred.config import load_config
    from trapred.models.factory import build_model, model_kwargs
    import trapred.eval.summarize_model_complexity as complexity
    from trapred.exp.run_ndpnet_baseline import MINI_RUN
    cfg = load_config(Path(__file__).resolve().parents[1] / "configs/ndpnet_mini.yaml").model
    model = build_model("ndpnet", t_out=60, dt=.1, model=cfg)
    run_dir = tmp_path / MINI_RUN
    write_json(run_dir / "metrics_test_ndpnet.json", {key: 1.0 for key in METRICS})
    torch.save({"arch": "ndpnet", "cfg": model_kwargs(cfg, t_out=60, dt=.1),
                "model": model.state_dict()}, run_dir / "best_ndpnet.pt")
    monkeypatch.setattr(complexity, "K6_MODEL_SPEC", ())
    monkeypatch.setattr(complexity, "BASELINE_MODEL_SPECS", ())
    rows = complexity.collect(tmp_path)
    assert len(rows) == 1
    assert rows[0]["model"] == "NDPNet-mini"
    assert rows[0]["total_parameters"] == 2056641
    complexity.plot(rows, tmp_path / "mini.png", tmp_path / "mini.pdf")
    assert (tmp_path / "mini.png").is_file()
