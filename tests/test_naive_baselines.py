from copy import deepcopy

import pytest
import torch

from trapred.config import ModelCfg, load_config
from trapred.models.factory import build_model, load_model_from_ckpt, model_kwargs
from trapred.train import _training_objective


def make_model(arch, t_out=6):
    cfg = ModelCfg(d_model=16, nhead=2, n_temporal_layers=1,
                   n_social_layers=1, n_decoder_layers=1, n_modes=3, dropout=0.)
    return build_model(arch, t_out=t_out, dt=.1, model=cfg).eval(), cfg


def make_batch(t=8, t_out=6):
    agents = torch.randn(2, 3, t, 21)
    agents[..., 20] = 1
    agents[:, 2, :3, 20] = 0
    return {"agents": agents, "future": torch.randn(2, t_out, 2),
            "future_valid": torch.ones(2, t_out)}


@pytest.mark.parametrize("arch", ["transformer_naive", "lstm_naive"])
def test_direct_coordinates_without_anchor_or_integration(arch):
    model, _ = make_model(arch)
    head = model.traj_head if arch == "transformer_naive" else model.decoder.traj_head
    expected = torch.arange(12, dtype=torch.float32).reshape(6, 2)
    with torch.no_grad():
        head.net[-1].weight.zero_()
        head.net[-1].bias.copy_(expected.flatten())
        batch = make_batch()
        batch["agents"][..., 2:4] = 100
        result = model(batch)
    torch.testing.assert_close(result["traj"], expected.expand(2, 3, 6, 2))
    assert result["pi"].shape == (2, 3)
    assert torch.equal(result["scale"], torch.ones_like(result["traj"]))


@pytest.mark.parametrize("arch", ["transformer_naive", "lstm_naive"])
def test_only_positions_and_validity_affect_predictions(arch):
    model, _ = make_model(arch)
    batch = make_batch()
    changed = deepcopy(batch)
    changed["agents"][..., 2:20] = float("nan")
    changed["future"].fill_(float("nan"))
    changed["map_pts"] = torch.full((2, 3, 4, 7), float("nan"))
    with torch.no_grad():
        first, second = model(batch), model(changed)
    torch.testing.assert_close(first["traj"], second["traj"], rtol=0, atol=0)
    torch.testing.assert_close(first["pi"], second["pi"], rtol=0, atol=0)
    changed["agents"][..., :2] += 10
    with torch.no_grad():
        assert not torch.equal(first["traj"], model(changed)["traj"])


@pytest.mark.parametrize("arch", ["transformer_naive", "lstm_naive"])
def test_native_loss_masks_missing_labels_and_bypasses_proposed_losses(arch):
    model, _ = make_model(arch)
    batch = make_batch()
    batch["future_valid"][:, -1] = 0
    batch["future"][:, -1] = float("nan")
    out = model(batch)
    first = _training_objective(model, out, batch, {})
    second = _training_objective(model, out, batch, {
        "diversity_w": 999, "all_mode_regression_weight": 999,
        "confidence_regret_weight": 999, "pairwise_ranking_weight": 999})
    torch.testing.assert_close(first["loss"], second["loss"])
    assert set(first) == {"loss", "reg", "cls"}
    first["loss"].backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    assert model.agent_in.net[0].weight.grad.abs().sum() > 0


def test_naive_objective_uses_best_ade_and_unweighted_coordinates():
    model, _ = make_model("lstm_naive", t_out=3)
    # ADE winner is mode 0 even though mode 1 has the better endpoint.
    traj = torch.tensor([[[[1., 0.], [1., 0.], [4., 0.]],
                          [[4., 0.], [4., 0.], [0., 0.]]]], requires_grad=True)
    pi = torch.tensor([[.2, -.3]], requires_grad=True)
    batch = {"future": torch.zeros(1, 3, 2), "future_valid": torch.ones(1, 3)}
    stats = model.training_loss({"traj": traj, "pi": pi}, batch)
    regression = torch.nn.functional.smooth_l1_loss(traj[:, 0], batch["future"])
    classification = torch.nn.functional.cross_entropy(pi, torch.tensor([0]))
    torch.testing.assert_close(stats["loss"], regression + classification)
    stats["loss"].backward()
    assert traj.grad[:, 0].abs().sum() > 0
    assert traj.grad[:, 1].abs().sum() == 0


@pytest.mark.parametrize("arch", ["transformer_naive", "lstm_naive"])
def test_checkpoint_roundtrip_and_8s6s_shape(tmp_path, arch):
    model, cfg = make_model(arch, t_out=60)
    batch = make_batch(t=80, t_out=60)
    checkpoint = tmp_path / f"best_{arch}.pt"
    torch.save({"arch": arch, "cfg": model_kwargs(cfg, t_out=60, dt=.1),
                "model": model.state_dict()}, checkpoint)
    loaded = load_model_from_ckpt(checkpoint, torch.device("cpu"))
    with torch.no_grad():
        before, after = model(batch), loaded(batch)
    assert after["traj"].shape == (2, 3, 60, 2)
    torch.testing.assert_close(before["traj"], after["traj"], rtol=0, atol=0)
    torch.testing.assert_close(before["pi"], after["pi"], rtol=0, atol=0)


def test_naive_config_preserves_shared_cache_and_disables_auxiliaries():
    cfg = load_config("configs/naive_baselines_8s6s.yaml")
    reference = load_config("configs/multisite_renminlu_v4_joint_prior.yaml")
    assert cfg.window == reference.window
    assert cfg.split == reference.split
    assert cfg.site_configs == reference.site_configs
    assert not cfg.model.ablation.use_cv_anchor
    assert not cfg.model.ablation.use_cumulative_residual
    assert not cfg.model.ablation.use_map
    assert cfg.train.loss_physics_weight == cfg.train.loss_map_weight == 0
