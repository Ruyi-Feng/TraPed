"""Adapted RRB capacity, causal references and auxiliary learning checks."""
import copy

import torch

from test_rrb import scene
from trapred.config import ModelCfg
from trapred.models.factory import build_model, load_model_from_ckpt, model_kwargs
from trapred.models.rrb_adapted import AdaptedWideRRB, adapted_knowledge, observed_velocity


def test_wide_model_parameter_budget_and_shapes():
    model = AdaptedWideRRB(t_out=60)
    assert sum(p.numel() for p in model.parameters()) == 783610
    out = model(scene())
    assert out["traj"].shape == (2, 2, 60, 2)
    assert out["pi"].shape == (2, 2)


def test_velocity_is_observation_only_and_robust_to_last_interval_noise():
    batch = scene()
    reference = observed_velocity(batch["agents"], .1)
    torch.testing.assert_close(reference[:, 0], torch.full((2,), 10.))
    altered = copy.deepcopy(batch)
    altered["agents"][:, 0, -2, 0] += .5
    robust = observed_velocity(altered["agents"], .1)
    assert (robust[:, 0] - 10).abs().max() < .3
    previous = adapted_knowledge(batch, 60, .1)["traj"]
    batch["future"] += 10000
    torch.testing.assert_close(previous, adapted_knowledge(batch, 60, .1)["traj"])


def test_references_continue_beyond_map_without_stopping():
    batch = scene()
    batch["map_pts"][..., 0] = torch.linspace(-100, 20, 20)
    result = adapted_knowledge(batch, 60, .1)
    torch.testing.assert_close(result["traj"][:, 0, -1, 0], torch.full((2,), 60.), atol=.001, rtol=1e-5)
    assert not result["map_covered"][:, :, -1].any()


def test_longitudinal_residual_can_correct_more_than_lane_halfwidth():
    model = AdaptedWideRRB(t_out=60)
    with torch.no_grad():
        model.mean_head[-2].weight.zero_()
        model.mean_head[-2].bias.view(2, 60, 2)[..., 0] = 1
    out = model(scene())
    assert out["residual"][:, 0, -1, 0].min() > 10
    assert torch.isfinite(out["traj"]).all()


def test_auxiliaries_train_mean_uncertainty_and_classifier():
    torch.manual_seed(4)
    model = AdaptedWideRRB(t_out=60)
    model.set_training_epoch(5)
    batch = scene()
    batch["future"][..., 0] += torch.linspace(0, 10, 60)
    out = model(batch)
    losses = model.training_loss(out, batch)
    losses["loss"].backward()
    for module in (model.mean_head[-2], model.uncertainty_head[-1], model.score_head):
        assert module.weight.grad.abs().sum() > 0
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())


def test_adapted_checkpoint_preserves_config_and_legacy_rrb(tmp_path):
    cfg = ModelCfg(n_modes=2)
    cfg.rrb_adapted.lateral_bound_scale = 2
    model = build_model("rrb_adapted", t_out=60, dt=.1, model=cfg).eval()
    path = tmp_path / "best_rrb_adapted.pt"
    torch.save({"arch": "rrb_adapted", "model": model.state_dict(),
                "cfg": model_kwargs(cfg, t_out=60, dt=.1)}, path)
    loaded = load_model_from_ckpt(path, torch.device("cpu"))
    assert loaded.lateral_bound_scale == 2
    torch.testing.assert_close(model(scene())["traj"], loaded(scene())["traj"])
    legacy = build_model("rrb", t_out=60, dt=.1, model=cfg)
    assert sum(p.numel() for p in legacy.parameters()) == 236440


def test_main_comparison_discovers_adapted_rrb(tmp_path, monkeypatch):
    import csv
    import json
    from trapred.eval import summarize_proposed_comparison as module
    monkeypatch.setattr(module, "K6_MODEL", ())
    monkeypatch.setattr(module, "BASELINES", ())
    path = tmp_path / "baseline-rrb-adapted-wide-k2/metrics_test_rrb_adapted.json"
    path.parent.mkdir()
    metrics = {"minADE": 1, "minFDE": 2, "mlADE": 1.5, "mlFDE": 3}
    path.write_text(json.dumps({**metrics, "by_site": {"Example": metrics}}), encoding="utf-8")
    assert module.main(["--root", str(tmp_path)]) == 0
    with (tmp_path / "simplified_main_vs_baselines_test_summary.csv").open(encoding="utf-8-sig") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 1 and rows[0]["model"] == "RRB-Adapted"
    assert rows[0]["modes"] == "2"


def test_parameter_summary_loads_adapted_checkpoint(tmp_path, monkeypatch):
    import json
    from trapred.eval import summarize_model_complexity as module
    monkeypatch.setattr(module, "K6_MODEL_SPEC", ())
    monkeypatch.setattr(module, "BASELINE_MODEL_SPECS", ())
    folder = tmp_path / "baseline-rrb-adapted-wide-k2"
    folder.mkdir()
    cfg = ModelCfg(n_modes=2)
    model = build_model("rrb_adapted", t_out=60, dt=.1, model=cfg)
    torch.save({"arch": "rrb_adapted", "model": model.state_dict(),
                "cfg": model_kwargs(cfg, t_out=60, dt=.1)}, folder / "best_rrb_adapted.pt")
    (folder / "metrics_test_rrb_adapted.json").write_text(json.dumps({"minADE": 1, "minFDE": 2}), encoding="utf-8")
    rows = module.collect(tmp_path)
    assert len(rows) == 1 and rows[0]["total_parameters"] == 783610
    assert rows[0]["modes"] == 2


def test_original_signature_ignores_only_unrelated_adapted_config():
    from pathlib import Path
    from trapred.exp.run_rrb_baseline import compatible_signature
    old_wrapper = str(Path("trapred/run_rrb_baseline.py"))
    new_wrapper = str(Path("trapred/exp/run_rrb_baseline.py"))
    before = {"configuration": {"model": {"rrb": {"n_obs": 80}}, "train": {"lr": .001}},
              "sha256": {old_wrapper: "original-wrapper", "model": "unchanged", "cache": "same"}}
    after = copy.deepcopy(before)
    after["configuration"]["model"]["rrb_adapted"] = {"max_long_accel": 3}
    del after["sha256"][old_wrapper]
    after["sha256"][new_wrapper] = "wrapper-with-migration"
    assert compatible_signature(before, after)
    changed_lr = copy.deepcopy(after)
    changed_lr["configuration"]["train"]["lr"] = .002
    assert not compatible_signature(before, changed_lr)
    changed_model = copy.deepcopy(after)
    changed_model["sha256"]["model"] = "changed"
    assert not compatible_signature(before, changed_model)
