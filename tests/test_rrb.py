"""RRB geometry, uncertainty, causal inputs and isolated workflow checks."""
import copy
import math

import pytest
import torch

from trapred.config import ModelCfg
from trapred.data.map_tokens import SRC_CENTER
from trapred.models.factory import build_model, load_model_from_ckpt, model_kwargs
from trapred.models.rrb import RealisticResidualBlock, correlated_gaussian_nll, knowledge_trajectories
from trapred.exp.run_rrb_baseline import experiment_config, verify_cases


def scene(batch_size=2):
    agents = torch.zeros(batch_size, 4, 80, 21)
    time = torch.arange(-79, 1) * .1
    agents[:, :, :, 0] = time * 10
    agents[:, 1, :, 0] += 15
    agents[:, 2, :, 0] -= 10
    agents[:, 3, :, 0] += 35
    agents[..., 20] = 1
    lines = torch.zeros(batch_size, 2, 20, 4)
    lines[..., 0] = torch.linspace(-100, 300, 20)
    lines[:, 1, :, 1] = 3.6
    future = torch.zeros(batch_size, 60, 2)
    future[..., 0] = torch.arange(1, 61)
    return {"agents": agents, "map_pts": lines,
            "map_src": torch.full((batch_size, 2), SRC_CENTER),
            "map_valid": torch.ones(batch_size, 2), "future": future,
            "future_valid": torch.ones(batch_size, 60),
            "site_index": torch.zeros(batch_size, dtype=torch.long)}


def test_two_constant_speed_centerlines_and_reverse_storage():
    batch = scene()
    out = knowledge_trajectories(batch, 60, .1)
    torch.testing.assert_close(out["traj"][:, 0], batch["future"], atol=5e-5, rtol=1e-5)
    torch.testing.assert_close(out["traj"][:, 1, :, 1], torch.full((2, 60), 3.6))
    batch["map_pts"] = batch["map_pts"].flip(2)
    reversed_out = knowledge_trajectories(batch, 60, .1)
    torch.testing.assert_close(out["traj"], reversed_out["traj"])
    assert out["map_covered"].all()


def test_missing_and_single_centerline_are_finite_without_extra_modes():
    batch = scene()
    batch["map_valid"][:, 1] = 0
    out = knowledge_trajectories(batch, 60, .1)
    torch.testing.assert_close(out["traj"][:, 0], out["traj"][:, 1])
    batch["map_valid"].zero_()
    out = knowledge_trajectories(batch, 60, .1)
    assert not out["map_available"].any()
    torch.testing.assert_close(out["traj"][:, 0], batch["future"], atol=1e-5, rtol=1e-5)


def test_reference_stops_at_map_end_and_reports_coverage():
    batch = scene()
    batch["map_pts"][..., 0] = torch.linspace(-100, 20, 20)
    out = knowledge_trajectories(batch, 60, .1)
    assert (out["traj"][..., 0] <= 20).all()
    assert not out["map_covered"][:, :, -1].any()


def test_forward_no_future_or_rear_agent_dependency_and_bounded_residual():
    torch.manual_seed(4)
    model = RealisticResidualBlock(t_out=60, residual_bounds=[1.6]).eval()
    batch = scene()
    original = model(batch)
    altered = copy.deepcopy(batch)
    altered["future"] += 10000
    # Change only a rear vehicle's history, keeping it behind and valid.
    altered["agents"][:, 2, :, 1] = 100
    modified = model(altered)
    torch.testing.assert_close(original["traj"], modified["traj"])
    assert original["traj"].shape == (2, 2, 60, 2)
    assert original["residual"].abs().max() <= 1.6
    assert (original["traj"] - original["kd_traj"]).abs().max() <= 1.6 + 1e-6
    assert (original["ivw_weight"] >= 0).all() and (original["ivw_weight"] <= 1).all()
    assert (original["scale"] > 0).all()
    assert (original["rho"].abs() < 1).all()
    assert (original["pi"] == 0).all()
    assert torch.linalg.eigvalsh(torch.stack([
        torch.stack([original["scale"][..., 0].square(), original["rho"] * original["scale"].prod(-1)], -1),
        torch.stack([original["rho"] * original["scale"].prod(-1), original["scale"][..., 1].square()], -1)
    ], -2)).min() > 0


def test_gaussian_loss_matches_torch_distribution():
    mean = torch.tensor([[[1., 2.]]])
    std = torch.tensor([[[2., 3.]]])
    rho = torch.tensor([[.3]])
    target = torch.tensor([[[3., -1.]]])
    covariance = torch.tensor([[4., 1.8], [1.8, 9.]])
    expected = -torch.distributions.MultivariateNormal(mean[0, 0], covariance).log_prob(target[0, 0])
    torch.testing.assert_close(correlated_gaussian_nll(mean, std, rho, target)[0, 0], expected)


def test_wta_selects_only_closest_mode_and_masks_invalid_labels():
    model = RealisticResidualBlock(t_out=60)
    batch = scene()
    traj = torch.stack([batch["future"] + 1, batch["future"] + 10], 1).requires_grad_()
    batch["future_valid"][:, -1] = 0
    out = {"traj": traj, "scale": torch.ones_like(traj), "rho": torch.zeros(2, 2, 60)}
    loss = model.training_loss(out, batch)["loss"]
    loss.backward()
    assert traj.grad[:, 0, :-1].abs().sum() > 0
    assert traj.grad[:, 1].abs().sum() == 0
    assert traj.grad[:, :, -1].abs().sum() == 0


def test_fit_train_statistics_and_checkpoint_round_trip(tmp_path):
    batch = scene()
    model_cfg = ModelCfg(n_modes=2)
    model = build_model("rrb", t_out=60, dt=.1, model=model_cfg)
    report = model.fit_knowledge_statistics([batch], torch.device("cpu"))
    assert report["samples"] == 2 and model.statistics_fitted
    assert torch.linalg.eigvalsh(model.kd_covariance).min() > 0
    output = model(batch)
    loss = model.training_loss(output, batch)["loss"]
    loss.backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    model.eval()
    path = tmp_path / "best_rrb.pt"
    torch.save({"arch": "rrb", "model": model.state_dict(),
                "cfg": model_kwargs(model_cfg, t_out=60, dt=.1)}, path)
    restored = load_model_from_ckpt(path, torch.device("cpu"))
    torch.testing.assert_close(model(batch)["traj"], restored(batch)["traj"])
    torch.testing.assert_close(model.kd_covariance, restored.kd_covariance)


def test_native_adam_and_paper_learning_rate_schedule():
    from trapred.config import TrainCfg
    model = RealisticResidualBlock(t_out=60)
    cfg = TrainCfg(lr=.001)
    optimizer, scheduler = model.build_optimizer(model.parameters(), cfg)
    assert type(optimizer) is torch.optim.Adam
    assert optimizer.param_groups[0]["weight_decay"] == 0
    rates = []
    for epoch in range(21):
        rates.append(optimizer.param_groups[0]["lr"])
        optimizer.step()
        scheduler.step()
    assert rates[0] == .001 and rates[9] == .001
    assert rates[10] == .0005 and rates[20] == .00025


def test_production_settings_and_case_identity(tmp_path):
    cfg = experiment_config("configs/multisite_renminlu_v4_joint_prior.yaml", "configs/rrb_road_geometry.json")
    assert (cfg.model.n_modes, cfg.train.epochs, cfg.train.batch_size, cfg.train.grad_accum) == (2, 50, 32, 1)
    assert not cfg.train.amp and not cfg.train.early_stopping_patience
    assert cfg.train.grad_clip == math.inf and cfg.train.loss_physics_weight == 0
    assert cfg.model.rrb.n_obs == 80 and len(cfg.model.rrb.residual_bounds) == 4
    run_dir = tmp_path / "baseline-rrb"
    actual = run_dir / "merge_only_test/merge_cases.csv"
    reference = tmp_path / "merge_only_test_formal_k6/merge_cases.csv"
    for file in (actual, reference):
        file.parent.mkdir(parents=True)
        file.write_text("sample_index,ego_id\n10,42\n", encoding="utf-8-sig")
    assert verify_cases(tmp_path, run_dir, "merge") == 1
    actual.write_text("sample_index,ego_id\n11,42\n", encoding="utf-8-sig")
    with pytest.raises(ValueError, match="differ"):
        verify_cases(tmp_path, run_dir, "merge")


def test_shared_evaluator_and_three_scenario_summary(tmp_path):
    import json
    from trapred.exp.run_rrb_baseline import summarize
    from trapred.train import evaluate_loader
    batch = scene()
    model = RealisticResidualBlock(t_out=60)
    metrics = evaluate_loader(model, [batch], torch.device("cpu"), .1)
    assert all(math.isfinite(value) for value in metrics.values())
    assert metrics["top3ADE"] == metrics["minADE"]
    assert metrics["top3FDE"] == metrics["minFDE"]
    (tmp_path / "metrics_test_rrb.json").write_text(
        json.dumps({**metrics, "by_site": {"Example": metrics}}), encoding="utf-8")
    for scenario in ("merge", "congested"):
        path = tmp_path / f"{scenario}_only_test/metrics_{scenario}_RRB.json"
        path.parent.mkdir()
        path.write_text(json.dumps({"overall": metrics, "by_site": {"Example": metrics}}), encoding="utf-8")
    summarize(tmp_path)
    import csv
    with (tmp_path / "rrb_three_scenarios.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 6
    assert {row["scenario"] for row in rows} == {"Full", "Merge", "Congested"}
    assert {row["modes"] for row in rows} == {"2"}
    assert "geometry-ranked" in (tmp_path / "rrb_three_scenarios.md").read_text(encoding="utf-8")


def test_shared_baseline_summary_discovers_rrb_k2(tmp_path):
    import json
    import csv
    from trapred.eval.summarize_8s6s_baselines import main
    path = tmp_path / "baseline-rrb-8s6s-k2/metrics_test_rrb.json"
    path.parent.mkdir()
    path.write_text(json.dumps({"minADE": 1, "minFDE": 2, "mlADE": 1.5, "mlFDE": 2.5}), encoding="utf-8")
    assert main(["--root", str(tmp_path)]) == 0
    with (tmp_path / "baseline_8s6s_summary.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert rows[0]["model"] == "RRB_M (K=2)" and rows[0]["architecture"] == "rrb"
