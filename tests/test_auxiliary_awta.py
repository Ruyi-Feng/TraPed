"""Check annealing, stopped assignments and the matched experiment controls."""
from types import SimpleNamespace
from pathlib import Path

import pytest
import torch

from trapred.exp.compare_auxiliary_supervision import train_arguments
from trapred.models.losses import awta_regression, awta_temperature, multimodal_loss


def test_awta_gradient_is_detached_responsibility():
    cost = torch.tensor([[1., 2., 4.], [3., 1., 2.]], requires_grad=True)
    expected = torch.softmax(-cost.detach() / 2., dim=-1)
    value = awta_regression(cost, 2.)
    value.backward()
    torch.testing.assert_close(value, (expected * cost.detach()).sum(-1).mean())
    torch.testing.assert_close(cost.grad, expected / 2.)
    assert (cost.grad > 0).all()


def test_awta_temperature_limits():
    cost = torch.tensor([[1., 3., 8.]])
    torch.testing.assert_close(awta_regression(cost, 1e8), cost.mean())
    torch.testing.assert_close(awta_regression(cost, 1e-8), cost.min())


def test_schedule_absolute_epoch_resume_and_floor():
    full = [awta_temperature(e, 8., .834, .001) for e in range(1, 71)]
    resumed = [awta_temperature(e, 8., .834, .001) for e in range(31, 71)]
    assert resumed == full[30:]
    assert full[0] == 8.
    assert full[-1] == .001
    assert all(a >= b for a, b in zip(full, full[1:]))


@pytest.mark.parametrize("values", [(0, 8., .8, .001), (1, 0., .8, .001),
                                   (1, 8., 1., .001), (1, 8., .8, 9.),
                                   (1, float('nan'), .8, .001)])
def test_invalid_schedule(values):
    with pytest.raises(ValueError):
        awta_temperature(*values)


def test_auxiliary_replacement_keeps_other_losses_and_respects_mask():
    traj = torch.tensor([[[[1., 0.], [2., 0.], [999., 0.]],
                          [[2., 0.], [3., 0.], [999., 0.]],
                          [[3., 0.], [4., 0.], [999., 0.]],
                          [[4., 0.], [5., 0.], [999., 0.]]]], requires_grad=True)
    out = dict(traj=traj, scale=torch.ones_like(traj), pi=torch.zeros(1, 4))
    future, valid = torch.zeros(1, 3, 2), torch.tensor([[1., 1., 0.]])
    options = dict(endpoint_weight=2., winner_fde_weight=.5, regression_w=1.)
    base = multimodal_loss(out, future, valid, **options)
    awta = multimodal_loss(out, future, valid, **options, auxiliary_regression="awta",
                          all_mode_regression_weight=.25, all_mode_temperature=2.)
    # Valid time weights are 1 and 1.5; FDE is the second valid point.
    cost = torch.tensor([[2.6, 4.1, 5.6, 7.1]])
    expected = awta_regression(cost, 2.)
    torch.testing.assert_close(awta["loss"] - base["loss"], .25 * expected)
    for key in base:
        if key not in ("loss", "all_mode_regression"):
            torch.testing.assert_close(base[key], awta[key])
    delta = awta["loss"] - base["loss"]
    delta.backward()
    assert (traj.grad[0, :, :2, 0] > 0).all()
    assert (traj.grad[0, :, 2] == 0).all()
    with pytest.raises(ValueError, match="requires"):
        multimodal_loss(out, future, valid, auxiliary_regression="awta", candidate_loss_topk=3)


def test_legacy_default_unchanged():
    torch.manual_seed(42)
    out = dict(traj=torch.randn(2, 6, 5, 2), scale=torch.ones(2, 6, 5, 2),
               pi=torch.randn(2, 6))
    future, valid = torch.randn(2, 5, 2), torch.ones(2, 5)
    options = dict(all_mode_regression_weight=.25, candidate_loss_topk=3,
                   all_mode_uniform_floor=.05)
    default = multimodal_loss(out, future, valid, **options)
    explicit = multimodal_loss(out, future, valid, **options, auxiliary_regression="oracle_topk")
    for key in default:
        torch.testing.assert_close(default[key], explicit[key], rtol=0, atol=0)


def test_experiment_changes_only_auxiliary_settings():
    args = SimpleNamespace(config=Path("config.yaml"), epochs=70, modes=6,
                           aux_weight=.25, temperature=8., decay=.834, min_temperature=.001)
    top3 = train_arguments(args, "top3", 42, "matched")
    awta = train_arguments(args, "awta", 42, "matched")
    cut = top3.index("--auxiliary-regression")
    assert top3[:cut] == awta[:cut]
    assert top3[top3.index("--early-stopping-patience") + 1] == "0"
    assert awta[awta.index("--candidate-loss-topk") + 1] == "0"
    assert awta[awta.index("--all-mode-uniform-floor") + 1] == "0.0"


def test_awta_one_optimizer_step_on_proposed_model():
    from trapred.config import ModelCfg
    from trapred.data.windows import F_A
    from trapred.models.factory import build_model
    from trapred.train import train_one_epoch

    torch.manual_seed(42)
    cfg = ModelCfg(d_model=32, nhead=2, n_temporal_layers=1, n_social_layers=1,
                   n_decoder_layers=1, n_map_layers=1, n_modes=6, dropout=0.,
                   use_latent_prior=False, structured_intent=False,
                   use_enhanced_scorer=True)
    model = build_model("mat_cvae", t_out=6, dt=.1, model=cfg)
    agents = torch.zeros(2, 3, 8, F_A)
    agents[..., -1] = 1.
    agents[:, 0, -1, 2] = 10.
    batch = dict(agents=agents, future=torch.randn(2, 6, 2),
                 future_valid=torch.ones(2, 6), map_pts=torch.randn(2, 4, 5, 4),
                 map_src=torch.zeros(2, 4, dtype=torch.long),
                 map_mark=torch.zeros(2, 4, dtype=torch.long), map_valid=torch.ones(2, 4))
    before = [p.detach().clone() for p in model.step_head.parameters()]
    stats = train_one_epoch(
        model, [batch], torch.optim.Adam(model.parameters(), lr=1e-3), None,
        torch.device("cpu"), False,
        loss_kwargs=dict(auxiliary_regression="awta", all_mode_regression_weight=.25,
                         all_mode_temperature=8., candidate_loss_topk=0,
                         regression_w=1., winner_fde_weight=.5, endpoint_weight=2.),
    )
    assert stats["skipped_steps"] == 0
    assert stats["all_mode_regression"] > 0
    assert torch.isfinite(torch.tensor(stats["loss"]))
    assert any(not torch.equal(old, new) for old, new in zip(before, model.step_head.parameters()))


def test_wta_control_changes_only_auxiliary_weight():
    args = SimpleNamespace(config=Path("config.yaml"), epochs=70, modes=6,
                           aux_weight=.25, temperature=8., decay=.834, min_temperature=.001,
                           attention_backend="auto")
    top3 = train_arguments(args, "top3", 42, "matched")
    wta = train_arguments(args, "wta", 42, "matched")
    index = top3.index("--all-mode-regression-weight") + 1
    assert [(i, a, b) for i, (a, b) in enumerate(zip(top3, wta)) if a != b] == [
        (index, "0.25", "0.0")
    ]
    assert len(top3) == len(wta)


def test_wta_regression_updates_only_winner_without_auxiliary():
    traj = torch.tensor([1., 2., 4.]).view(1, 3, 1, 1).expand(1, 3, 2, 2).clone().requires_grad_()
    out = dict(traj=traj, scale=torch.ones_like(traj), pi=torch.zeros(1, 3))
    stats = multimodal_loss(out, torch.zeros(1, 2, 2), torch.ones(1, 2),
                            regression_w=1., cls_w=0., all_mode_regression_weight=0.,
                            candidate_loss_topk=3, all_mode_uniform_floor=.05)
    stats["loss"].backward()
    assert stats["all_mode_regression"] == 0
    assert (traj.grad[:, 0] > 0).all()
    assert (traj.grad[:, 1:] == 0).all()


def test_wta_defaults_to_stable_attention():
    args = SimpleNamespace(config=Path("config.yaml"), epochs=70, modes=6,
                           aux_weight=.25, temperature=8., decay=.834, min_temperature=.001)
    for method, backend in (("wta", "math"), ("top3", "auto"), ("awta", "auto")):
        command = train_arguments(args, method, 42, "matched")
        assert command[command.index("--attention-backend") + 1] == backend


def test_backend_manifest_fix_only_before_training(tmp_path):
    import json
    from trapred.exp.compare_auxiliary_supervision import check_manifest
    manifest = tmp_path / "auxiliary_experiment.json"
    old = dict(version=1, arguments=["--attention-backend", "auto"], config_sha256="same")
    new = dict(old, arguments=["--attention-backend", "math"])
    manifest.write_text(json.dumps(old))
    check_manifest(manifest, new)
    assert json.loads(manifest.read_text()) == new
    assert json.loads((tmp_path / "auxiliary_experiment.before_backend_fix.json").read_text()) == old
    # Changing a trained run or unrelated settings must still be rejected.
    (tmp_path / "last.pt").touch()
    with pytest.raises(ValueError, match="Settings differ"):
        check_manifest(manifest, old)
    with pytest.raises(ValueError, match="Settings differ"):
        check_manifest(manifest, dict(new, config_sha256="different"))


def test_subprocess_error_keeps_exit_code_and_output(tmp_path):
    from trapred.exp.compare_auxiliary_supervision import invoke
    log = tmp_path / "failure.log"
    with pytest.raises(RuntimeError, match=r"7 \(0x00000007\)"):
        invoke(["-c", "print('diagnostic output', flush=True); raise SystemExit(7)"], log)
    content = log.read_text(encoding="utf-8")
    assert "diagnostic output" in content
    assert "Process exit code: 7 (0x00000007)" in content
    assert "faulthandler" in content
