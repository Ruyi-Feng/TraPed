import torch
import pytest

from trapred.ablations import ABLATION_PROFILES, apply_ablation
from trapred.config import Cfg, ModelCfg, TrainCfg
from trapred.data.windows import F_A
from trapred.models.factory import (
    ARCHES, build_model, load_model_from_ckpt, model_kwargs,
)
from trapred.models.baseline_adapters import centerlines_to_lane_segments
from trapred.models.baselines import ResidualDecoder
from trapred.models.losses import multimodal_loss
from trapred.models.constraints import (
    add_constraint_loss, safety_rerank, trajectory_constraint_terms,
)
from trapred.eval.metrics import batch_metrics
from trapred.train import (
    _build_optimizer_and_scheduler, _recompute_resumed_lambda_lr,
    configure_ranker_only, reset_ranker_modules, train_one_epoch,
)


def _batch(b=2, n=4, t=8, m=6, p=10, t_out=12):
    agents = torch.zeros(b, n, t, F_A)
    agents[..., -1] = 1.0
    agents[:, 0, -1, 2] = 10.0  # vx
    return {
        "agents": agents,
        "future": torch.randn(b, t_out, 2),
        "future_valid": torch.ones(b, t_out),
        "map_pts": torch.randn(b, m, p, 4),
        "map_src": torch.zeros(b, m, dtype=torch.long),
        "map_mark": torch.zeros(b, m, dtype=torch.long),
        "map_valid": torch.ones(b, m),
    }


def test_all_arches_forward_shapes():
    t_out = 12
    cfg = ModelCfg(d_model=32, nhead=2, n_temporal_layers=1, n_social_layers=1,
                   n_decoder_layers=1, n_modes=3, dropout=0.0)
    batch = _batch(t_out=t_out)
    cfg.rrb.n_obs = batch["agents"].size(2)
    cfg.rrb_adapted.n_obs = batch["agents"].size(2)
    cfg.ndpnet.historical_steps = batch["agents"].size(2)
    cfg.ndpnet.proximal_steps = t_out // 2
    cfg.edgevtp.historical_steps = batch["agents"].size(2)
    cfg.tamba.historical_steps = batch["agents"].size(2)
    for arch in ARCHES:
        net = build_model(arch, t_out=t_out, dt=0.1, model=cfg)
        out = net(batch)
        modes = 1 if arch == "edgevtp" else (2 if arch in ("rrb", "rrb_adapted") else 3)
        assert out["traj"].shape == (2, modes, t_out, 2)
        assert out["pi"].shape == (2, modes)
        if arch != "edgevtp":
            assert out["scale"].shape == (2, modes, t_out, 2)


def test_v4_supports_80_step_history_and_60_step_future():
    cfg = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=15, latent_dim=4,
        structured_intent=True, dropout=0.0,
    )
    batch = _batch(b=1, n=2, t=80, m=2, p=4, t_out=60)
    net = build_model("mat_cvae", t_out=60, dt=0.1, model=cfg).eval()
    with torch.no_grad():
        out = net(batch, use_posterior=False, stochastic=False)
    assert net.time_pe.shape[1] >= 80
    assert out["traj"].shape == (1, 15, 60, 2)
    assert out["scale"].shape == (1, 15, 60, 2)


@pytest.mark.parametrize("arch", ["transformer", "lstm", "cvae", "lanegcn", "hivt"])
def test_8s6s_baselines_support_80_history_and_60_future(arch):
    cfg = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=3, latent_dim=4,
        dropout=0.0,
    )
    batch = _batch(b=1, n=3, t=80, m=4, p=6, t_out=60)
    net = build_model(arch, t_out=60, dt=0.1, model=cfg).eval()
    with torch.no_grad():
        out = net(batch)
    assert out["traj"].shape == (1, 3, 60, 2)
    assert out["scale"].shape == (1, 3, 60, 2)
    assert out["pi"].shape == (1, 3)


def test_plain_cvae_uses_posterior_only_for_training():
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_modes=4, latent_dim=6, dropout=0.0,
    )
    batch = _batch(b=2, n=3, t=8, m=2, p=4, t_out=10)
    net = build_model("cvae", t_out=10, dt=0.1, model=cfg)
    posterior = net(batch, use_posterior=True, stochastic=True)
    assert posterior["latent_kl_per_dim"].shape == (2, 6)
    stats = multimodal_loss(
        posterior, batch["future"], batch["future_valid"], kl_weight=0.01
    )
    stats["loss"].backward()
    assert torch.isfinite(stats["loss"])

    inference = {k: v for k, v in batch.items() if not k.startswith("future")}
    net.eval()
    first, second = net(inference), net(inference)
    assert torch.equal(first["traj"], second["traj"])
    assert "latent_kl_per_dim" not in first


def test_disabled_latent_prior_does_not_affect_simple_scorer_predictions():
    cfg = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=3, latent_dim=4,
        use_latent_prior=False, use_enhanced_scorer=False, dropout=0.0,
    )
    batch = _batch(b=1, n=3, t=8, m=3, p=5, t_out=6)
    net = build_model("mat_cvae", t_out=6, dt=0.1, model=cfg).eval()
    with torch.no_grad():
        first = net(batch, use_posterior=False, stochastic=False)
        for parameter in net.prior_head.parameters():
            parameter.add_(100.0)
        for parameter in net.latent_proj.parameters():
            parameter.add_(100.0)
        second = net(batch, use_posterior=False, stochastic=False)
    assert torch.equal(first["traj"], second["traj"])
    assert torch.equal(first["pi"], second["pi"])
    assert first["pi"].shape == (1, 3)


@pytest.mark.parametrize("arch", ["cvae", "lanegcn", "hivt"])
def test_added_baseline_checkpoint_round_trip(tmp_path, arch):
    cfg = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=3, latent_dim=4,
        dropout=0.0,
    )
    net = build_model(arch, t_out=7, dt=0.1, model=cfg).eval()
    checkpoint = tmp_path / f"{arch}.pt"
    torch.save({
        "arch": arch, "model": net.state_dict(),
        "cfg": model_kwargs(cfg, t_out=7, dt=0.1),
    }, checkpoint)
    loaded = load_model_from_ckpt(checkpoint, torch.device("cpu"))
    batch = _batch(b=1, n=3, t=8, m=4, p=6, t_out=7)
    with torch.no_grad():
        assert loaded(batch)["traj"].shape == (1, 3, 7, 2)


def test_published_baseline_adapter_uses_centerlines_only():
    batch = _batch(b=1, n=2, t=8, m=3, p=5, t_out=7)
    batch["map_src"][:] = torch.tensor([[1, 0, 2]])
    batch["map_pts"][0, 0, :, :2] = torch.stack([
        torch.arange(5, dtype=torch.float32), torch.zeros(5)
    ], dim=-1)
    graph = centerlines_to_lane_segments(batch)
    assert graph["valid"].shape == (1, 3, 4)
    assert bool(graph["valid"][0, 0].all())
    assert not bool(graph["valid"][0, 1:].any())
    assert set(graph) == {
        "centers", "vectors", "valid", "turn", "control", "intersection"
    }
    assert not bool(graph["turn"].any())
    assert not bool(graph["control"].any())
    assert not bool(graph["intersection"].any())


@pytest.mark.parametrize("arch", ["lanegcn", "hivt"])
def test_published_baselines_use_native_loss_and_no_cv_decoder(monkeypatch, arch):
    cfg = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=3, dropout=0.0,
    )
    batch = _batch(b=2, n=3, t=8, m=3, p=5, t_out=7)
    batch["map_src"][:] = 1
    batch["map_pts"][:, :, :, 0] = torch.arange(5, dtype=torch.float32)
    net = build_model(arch, t_out=7, dt=0.1, model=cfg)
    assert not any(isinstance(module, ResidualDecoder) for module in net.modules())

    def forbidden_shared_loss(*args, **kwargs):
        raise AssertionError("published baseline must use its native objective")

    monkeypatch.setattr("trapred.train.multimodal_loss", forbidden_shared_loss)
    optimizer = torch.optim.AdamW(net.parameters(), lr=1.0e-3)
    stats = train_one_epoch(
        net, [batch], optimizer,
        torch.cuda.amp.GradScaler(enabled=False), torch.device("cpu"), False,
    )
    assert torch.isfinite(torch.tensor(stats["loss"]))
    assert "reg" in stats and "cls" in stats


def test_generative_map_backbone_backward_with_enhanced_loss():
    t_out = 12
    cfg = ModelCfg(
        d_model=32, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=3, dropout=0.0,
    )
    batch = _batch(t_out=t_out)
    net = build_model("mat_cvae", t_out=t_out, dt=0.1, model=cfg)
    out = net(batch, use_posterior=True)
    stats = multimodal_loss(
        out, batch["future"], batch["future_valid"],
        endpoint_weight=2.0, diversity_w=0.02,
        lateral_diversity_w=0.02, lateral_diversity_margin=1.5,
        soft_cls_temp=2.0, winner_fde_weight=0.5,
    )
    stats["loss"].backward()
    assert torch.isfinite(stats["loss"])


def test_direct_regression_term_cannot_be_hidden_by_large_scale():
    future = torch.zeros(1, 4, 2)
    valid = torch.ones(1, 4)
    base = {
        "traj": torch.ones(1, 2, 4, 2, requires_grad=True),
        "pi": torch.zeros(1, 2),
    }
    small = multimodal_loss(
        {**base, "scale": torch.ones(1, 2, 4, 2)},
        future, valid, cls_w=0.0, regression_w=1.0,
    )
    large = multimodal_loss(
        {**base, "scale": torch.full((1, 2, 4, 2), 100.0)},
        future, valid, cls_w=0.0, regression_w=1.0,
    )
    assert small["regression"] == pytest.approx(2.0)
    assert large["regression"] == pytest.approx(2.0)


def test_all_mode_objective_updates_non_winners_and_candidate_scores():
    future = torch.zeros(1, 4, 2)
    valid = torch.ones(1, 4)
    traj = torch.tensor(
        [[
            [[0.2, 0.1], [0.3, 0.1], [0.4, 0.2], [0.5, 0.2]],
            [[1.0, 0.5], [1.2, 0.6], [1.4, 0.7], [1.6, 0.8]],
            [[2.0, -0.5], [2.2, -0.6], [2.4, -0.7], [2.6, -0.8]],
        ]],
        requires_grad=True,
    )
    pi = torch.tensor([[0.6, 0.1, -0.4]], requires_grad=True)
    stats = multimodal_loss(
        {"traj": traj, "scale": torch.ones_like(traj), "pi": pi},
        future, valid,
        cls_w=0.0, regression_w=0.0, diversity_w=0.0,
        all_mode_regression_weight=0.25,
        all_mode_temperature=1.0,
        all_mode_uniform_floor=0.05,
        selected_mode_regression_weight=0.25,
        selected_mode_temperature=0.75,
        pairwise_ranking_weight=0.1,
        pairwise_ranking_temperature=0.75,
        winner_fde_weight=0.5,
    )
    stats["loss"].backward()

    per_mode_gradient = traj.grad.abs().sum(dim=(2, 3)).squeeze(0)
    assert torch.all(per_mode_gradient > 0.0)
    assert pi.grad is not None and pi.grad.abs().sum() > 0.0
    assert stats["all_mode_regression"] > 0.0
    assert stats["selected_mode_regression"] > 0.0
    assert stats["pairwise_ranking"] > 0.0


def test_all_mode_objective_rejects_invalid_responsibility_floor():
    future = torch.zeros(1, 2, 2)
    valid = torch.ones(1, 2)
    out = {
        "traj": torch.ones(1, 2, 2, 2),
        "scale": torch.ones(1, 2, 2, 2),
        "pi": torch.zeros(1, 2),
    }
    with pytest.raises(ValueError, match="uniform_floor"):
        multimodal_loss(
            out, future, valid,
            all_mode_regression_weight=1.0,
            all_mode_uniform_floor=1.1,
        )


def test_candidate_topk_regression_leaves_other_modes_unsupervised():
    future = torch.zeros(1, 3, 2)
    valid = torch.ones(1, 3)
    values = torch.tensor([0.2, 0.7, 1.5, 2.5])
    traj = values.view(1, 4, 1, 1).expand(-1, -1, 3, 2).clone()
    traj.requires_grad_(True)
    stats = multimodal_loss(
        {
            "traj": traj,
            "scale": torch.ones_like(traj),
            "pi": torch.tensor([[4.0, 3.0, 2.0, 1.0]]),
        },
        future, valid,
        cls_w=0.0, regression_w=0.0,
        all_mode_regression_weight=1.0,
        all_mode_uniform_floor=0.05,
        candidate_loss_topk=2,
    )
    stats["loss"].backward()
    per_mode_gradient = traj.grad.abs().sum(dim=(2, 3)).squeeze(0)
    assert torch.all(per_mode_gradient[:2] > 0.0)
    assert torch.equal(per_mode_gradient[2:], torch.zeros(2))


def test_candidate_topk_rejects_negative_value():
    future = torch.zeros(1, 2, 2)
    valid = torch.ones(1, 2)
    out = {
        "traj": torch.ones(1, 2, 2, 2),
        "scale": torch.ones(1, 2, 2, 2),
        "pi": torch.zeros(1, 2),
    }
    with pytest.raises(ValueError, match="candidate_loss_topk"):
        multimodal_loss(out, future, valid, candidate_loss_topk=-1)


def test_extended_resume_recomputes_zero_cosine_learning_rate():
    parameter = torch.nn.Parameter(torch.tensor(1.0))
    old_cfg = TrainCfg(lr=1.0e-4, epochs=50, warmup_epochs=4)
    old_optimizer, old_scheduler = _build_optimizer_and_scheduler(
        torch.nn.Linear(1, 1), [parameter], old_cfg
    )
    for _ in range(50):
        old_optimizer.step()
        old_scheduler.step()
    assert old_optimizer.param_groups[0]["lr"] == pytest.approx(0.0)

    new_parameter = torch.nn.Parameter(torch.tensor(1.0))
    new_cfg = TrainCfg(lr=1.0e-4, epochs=70, warmup_epochs=4)
    new_optimizer, new_scheduler = _build_optimizer_and_scheduler(
        torch.nn.Linear(1, 1), [new_parameter], new_cfg
    )
    new_optimizer.load_state_dict(old_optimizer.state_dict())
    new_scheduler.load_state_dict(old_scheduler.state_dict())
    rates = _recompute_resumed_lambda_lr(new_scheduler, new_optimizer)

    assert rates is not None and rates[0] > 0.0
    assert new_optimizer.param_groups[0]["lr"] == pytest.approx(rates[0])


@pytest.mark.parametrize("arch", ["transformer", "lstm", "cvae"])
def test_generic_baseline_modes_are_not_exactly_symmetric_at_init(arch):
    cfg = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_modes=3, latent_dim=4, dropout=0.0,
    )
    net = build_model(arch, t_out=6, dt=0.1, model=cfg).eval()
    out = net(_batch(b=1, n=3, t=8, t_out=6))
    assert not torch.equal(out["traj"][:, 0], out["traj"][:, 1])


def test_generative_model_prior_posterior_and_reliability_loss():
    cfg = ModelCfg(
        d_model=32, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=5, latent_dim=8,
        dropout=0.0,
    )
    batch = _batch(b=2, n=3, t=5, m=4, p=6, t_out=7)
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg)

    net.train()
    posterior = net(batch, use_posterior=True)
    assert posterior["traj"].shape == (2, 5, 7, 2)
    assert posterior["latent_kl_per_dim"].shape == (2, 8)
    stats = multimodal_loss(
        posterior, batch["future"], batch["future_valid"],
        kl_weight=0.01, kl_free_bits=0.02,
        diversity_w=0.02, confidence_regret_weight=0.1,
    )
    stats["loss"].backward()
    assert torch.isfinite(stats["loss"])
    assert stats["kl"] >= 0

    # Evaluation uses only the conditional prior and is deterministic.
    inference_batch = {
        key: value for key, value in batch.items()
        if key not in ("future", "future_valid")
    }
    net.eval()
    first = net(inference_batch)
    second = net(inference_batch)
    assert torch.equal(first["traj"], second["traj"])
    assert "latent_kl_per_dim" not in first


def test_ranker_only_freezes_proposals_and_trains_on_prior_candidates():
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=15, latent_dim=6,
        dropout=0.0, structured_intent=True,
    )
    batch = _batch(b=2, n=4, t=5, m=5, p=6, t_out=7)
    batch["map_src"][:] = 1
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg)
    modules = configure_ranker_only(net)
    assert modules == ["pi_head", "goal_head", "style_head"]
    assert all(
        parameter.requires_grad
        for name, parameter in net.named_parameters()
        if name.split(".", 1)[0] in modules
    )
    assert all(
        not parameter.requires_grad
        for name, parameter in net.named_parameters()
        if name.split(".", 1)[0] not in modules
    )

    proposal_before = net.step_head.net[-1].weight.detach().clone()
    ranker_before = net.pi_head.net[-1].weight.detach().clone()
    optimizer = torch.optim.AdamW(
        [p for p in net.parameters() if p.requires_grad], lr=1.0e-2
    )
    scaler = torch.cuda.amp.GradScaler(enabled=False)
    stats = train_one_epoch(
        net, [batch], optimizer, scaler, torch.device("cpu"), False,
        ranker_only=True,
        loss_kwargs={
            "cls_w": 1.0, "soft_cls_temp": 0.5,
            "winner_fde_weight": 0.5, "confidence_regret_weight": 0.25,
            "intent_weight": 0.2, "style_weight": 0.1,
        },
    )
    assert torch.isfinite(torch.tensor(stats["loss"]))
    assert torch.equal(proposal_before, net.step_head.net[-1].weight)
    assert not torch.equal(ranker_before, net.pi_head.net[-1].weight)
    assert not net.training
    assert net.pi_head.training


def test_prior_joint_training_updates_proposals_without_reading_future(monkeypatch):
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=15, latent_dim=6,
        dropout=0.0, structured_intent=True,
    )
    batch = _batch(b=2, n=4, t=5, m=5, p=6, t_out=7)
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg)

    def forbidden_future(*args, **kwargs):
        raise AssertionError("prior training must not encode ground-truth future")

    monkeypatch.setattr(net, "_encode_future", forbidden_future)
    net.train()
    before = net(batch, use_posterior=False, stochastic=False)["traj"].detach()
    changed = dict(batch, future=batch["future"] + 100)
    assert torch.equal(before, net(changed, use_posterior=False, stochastic=False)["traj"])
    proposal = net.step_head.net[-1].weight.detach().clone()
    scorer = net.pi_head.net[-1].weight.detach().clone()
    stats = train_one_epoch(
        net, [batch], torch.optim.AdamW(net.parameters(), lr=1e-3),
        torch.cuda.amp.GradScaler(enabled=False), torch.device("cpu"), False,
        prior_only=True,
    )
    assert torch.isfinite(torch.tensor(stats["loss"]))
    assert not torch.equal(proposal, net.step_head.net[-1].weight)
    assert not torch.equal(scorer, net.pi_head.net[-1].weight)


def test_low_precision_steps_are_integrated_without_spurious_jerk():
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=15, latent_dim=6,
        dropout=0.0, structured_intent=True,
    )
    batch = _batch(b=1, t_out=50)
    net = build_model("mat_cvae", t_out=50, dt=0.1, model=cfg).eval()
    handle = net.step_head.register_forward_hook(
        lambda module, inputs, output: torch.full_like(output, .12, dtype=torch.bfloat16)
    )
    try:
        out = net(batch, use_posterior=False, stochastic=False)
    finally:
        handle.remove()
    expected = torch.full((50,), .12, dtype=torch.bfloat16).float().cumsum(0) * .5
    residual = out["traj"] - out["structured_anchor"]
    assert torch.allclose(residual, expected[None, None, :, None], atol=1e-5)


def test_selector_feature_profiles_only_change_scores():
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=15, latent_dim=6,
        dropout=0.0, structured_intent=True,
    )
    batch = _batch(b=2, n=5, t=5, m=5, p=6, t_out=7)
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg).eval()
    full = net(batch, use_posterior=False, stochastic=False)
    for profile in ("no_interaction", "intent_map", "trajectory_only"):
        net.selector_feature_profile = profile
        out = net(batch, use_posterior=False, stochastic=False)
        assert torch.equal(full["traj"], out["traj"])
        assert not torch.equal(full["pi"], out["pi"])


def test_reset_ranker_does_not_change_proposals():
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=15, latent_dim=6,
        dropout=0.0, structured_intent=True,
    )
    batch = _batch(b=2, n=4, t=5, m=5, p=6, t_out=7)
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg).eval()
    before = net(batch, use_posterior=False, stochastic=False)
    names = configure_ranker_only(net)
    reset_ranker_modules(net, names)
    after = net(batch, use_posterior=False, stochastic=False)
    # Re-running Transformer attention can differ by a few fp32 ulps once the
    # proposal head is non-zero; resetting scorer modules must not materially
    # change the proposals.
    assert torch.allclose(before["traj"], after["traj"], atol=1e-6, rtol=1e-6)
    assert not torch.equal(before["pi"], after["pi"])


def test_constrained_generative_decoder_never_reverses():
    cfg = ModelCfg(
        d_model=32, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=4, latent_dim=8,
        dropout=0.0, constrained_decoder=True,
    )
    batch = _batch(b=2, n=3, t=5, m=4, p=6, t_out=10)
    batch["map_src"][:] = 1
    net = build_model("mat_cvae", t_out=10, dt=0.1, model=cfg)
    out = net(batch, use_posterior=True)
    dx = torch.diff(
        torch.cat([torch.zeros(2, 4, 1), out["traj"][..., 0]], dim=-1), dim=-1
    )
    assert torch.all(dx >= -1.0e-6)
    stats = multimodal_loss(out, batch["future"], batch["future_valid"])
    stats = add_constraint_loss(
        stats, out["traj"], batch, 0.1, physics_weight=0.3, map_weight=0.5
    )
    stats["loss"].backward()
    assert torch.isfinite(stats["loss"])


def test_maneuver_conditioning_and_loss():
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=6, latent_dim=6,
        dropout=0.0, maneuver_conditioning=True,
    )
    batch = _batch(b=2, n=3, t=5, m=4, p=6, t_out=7)
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg)
    out = net(batch, use_posterior=True)
    assert out["maneuver_logits"].shape == (2, 3)
    assert out["mode_maneuver"].tolist() == [0, 1, 2, 0, 1, 2]
    stats = multimodal_loss(
        out, batch["future"], batch["future_valid"],
        smooth_w=0.0, maneuver_weight=0.2,
    )
    stats["loss"].backward()
    assert torch.isfinite(stats["maneuver"])


def test_structured_intent_proposals_and_interaction_ranking(tmp_path):
    cfg = ModelCfg(
        d_model=24, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=15, latent_dim=6,
        dropout=0.0, structured_intent=True,
    )
    batch = _batch(b=2, n=6, t=5, m=5, p=8, t_out=10)
    batch["map_src"][:] = 1
    batch["map_pts"].zero_()
    x = torch.linspace(0.0, 60.0, 8)
    lane_y = torch.tensor([7.2, 3.6, 0.0, -3.6, -7.2])
    batch["map_pts"][:, :, :, 0] = x
    batch["map_pts"][:, :, :, 1] = lane_y[None, :, None]
    batch["agents"][:, 1:, -1, 20] = 1.0
    batch["agents"][:, 1:, -1, 0] = torch.tensor([15.0, -12.0, 25.0, -20.0, 35.0])
    batch["agents"][:, 1:, -1, 1] = torch.tensor([3.6, 3.6, 0.0, -3.6, -7.2])
    batch["agents"][:, 1:, -1, 2] = torch.tensor([8.0, 9.0, 10.0, 12.0, 14.0])

    net = build_model("mat_cvae", t_out=10, dt=0.1, model=cfg)
    out = net(batch, use_posterior=True)
    assert out["traj"].shape == (2, 15, 10, 2)
    assert out["ranking_features"].shape == (2, 15, 12)
    assert out["mode_goal"].tolist() == [i for i in range(5) for _ in range(3)]
    assert out["mode_style"].tolist() == [0, 1, 2] * 5
    assert bool(out["lane_available"].all())
    # At initialization, structured anchors preserve lane and style semantics.
    anchor_end = out["structured_anchor"][0, :, -1]
    assert anchor_end[0, 1] > anchor_end[6, 1] > anchor_end[12, 1]
    assert anchor_end[0, 0] < anchor_end[1, 0] < anchor_end[2, 0]
    stats = multimodal_loss(
        out, batch["future"], batch["future_valid"],
        intent_weight=0.2, style_weight=0.1, hypothesis_weight=0.05,
        structured_diversity_weight=0.08,
    )
    stats["loss"].backward()
    assert torch.isfinite(stats["loss"])
    assert torch.isfinite(stats["structured_diversity"])

    ckpt = tmp_path / "structured_intent.pt"
    torch.save({
        "arch": "mat_cvae",
        "model": net.state_dict(),
        "cfg": model_kwargs(cfg, t_out=10, dt=0.1),
    }, ckpt)
    loaded = load_model_from_ckpt(ckpt, torch.device("cpu"))
    assert loaded.structured_intent
    assert loaded(batch)["ranking_features"].shape == (2, 15, 12)


def test_threshold_physics_does_not_penalize_normal_constant_velocity():
    batch = _batch(b=1, n=3, t=5, m=1, p=6, t_out=6)
    batch["agents"][:, 1:, :, -1] = 0.0
    batch["map_src"][:] = 1
    batch["map_pts"].zero_()
    batch["map_pts"][0, 0, :, 0] = torch.linspace(0, 60, 6)
    x = torch.arange(1, 7, dtype=torch.float32)
    traj = torch.stack([x, torch.zeros_like(x)], dim=-1)[None, None]
    terms = trajectory_constraint_terms(traj, batch, 0.1)
    assert float(terms["physics"].max()) == pytest.approx(0.0, abs=1e-7)
    assert float(terms["map"].max()) == pytest.approx(0.0, abs=1e-7)
    assert bool(terms["feasible"].all())


def test_constraint_diagnostics_and_safety_rerank():
    batch = _batch(b=1, n=3, t=5, m=2, p=6, t_out=4)
    # One centreline along +x.
    batch["map_src"][:] = 1
    batch["map_pts"].zero_()
    batch["map_pts"][0, :, :, 0] = torch.linspace(0, 30, 6)
    good = torch.tensor([[1.0, 0.0], [2.0, 0.0], [3.0, 0.0], [4.0, 0.0]])
    reverse = torch.tensor([[1.0, 0.0], [0.0, 0.0], [-1.0, 0.0], [-2.0, 0.0]])
    traj = torch.stack([good, reverse]).unsqueeze(0)
    out = {"traj": traj, "pi": torch.tensor([[0.0, 5.0]])}
    terms = trajectory_constraint_terms(traj, batch, 0.1)
    assert terms["no_reverse"][0, 0]
    assert not terms["no_reverse"][0, 1]
    reranked, _ = safety_rerank(out, batch, 0.1, strength=4.0, hard_filter=True)
    assert int(reranked["pi"].argmax(dim=-1)) == 0


def test_multimodal_metrics_report_selector_quality():
    future = torch.zeros(1, 3, 2)
    valid = torch.ones(1, 3)
    traj = torch.tensor([[
        [[0.0, 0.0], [0.0, 0.0], [0.0, 0.0]],
        [[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]],
        [[2.0, 0.0], [2.0, 0.0], [2.0, 0.0]],
    ]])
    out = {
        "traj": traj,
        "pi": torch.tensor([[0.0, 1.0, 2.0]]),
    }
    metrics = batch_metrics(out, future, valid)
    assert metrics["minADE"] == pytest.approx(0.0)
    assert metrics["mlADE"] == pytest.approx(2.0)
    assert metrics["top3ADE"] == pytest.approx(0.0)
    assert metrics["selectionGapADE"] == pytest.approx(2.0)
    assert metrics["oracleModeRate"] == pytest.approx(0.0)
    assert metrics["oracleFDEModeRate"] == pytest.approx(0.0)
    assert metrics["selectedFDERank"] == pytest.approx(3.0)


@pytest.mark.parametrize(
    "profile",
    [
        "no_map", "no_social_context", "no_cv_anchor",
        "no_cumulative_residual", "no_residual",
    ],
)
def test_mat_cvae_architecture_ablation_forward(profile):
    cfg = Cfg()
    cfg.model = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=2, dropout=0.0,
    )
    apply_ablation(cfg, profile)
    batch = _batch(b=1, n=3, t=5, m=4, p=6, t_out=7)
    if profile == "no_map":
        # Removing the map must remove the data dependency, not merely zero it.
        batch = {k: v for k, v in batch.items() if not k.startswith("map_")}
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg.model)
    out = net(batch, use_posterior=True)
    assert out["traj"].shape == (1, 2, 7, 2)
    out["traj"].sum().backward()


def test_ablation_checkpoint_round_trip(tmp_path):
    cfg = Cfg()
    cfg.model = ModelCfg(
        d_model=16, nhead=2, n_temporal_layers=1, n_social_layers=1,
        n_decoder_layers=1, n_map_layers=1, n_modes=2, dropout=0.0,
    )
    apply_ablation(cfg, "no_map")
    net = build_model("mat_cvae", t_out=7, dt=0.1, model=cfg.model)
    ckpt = tmp_path / "ablation.pt"
    torch.save({
        "arch": "mat_cvae",
        "model": net.state_dict(),
        "cfg": model_kwargs(cfg.model, t_out=7, dt=0.1),
    }, ckpt)
    loaded = load_model_from_ckpt(ckpt, torch.device("cpu"))
    assert loaded.map_encoder is None
    batch = _batch(b=1, n=3, t=5, m=4, p=6, t_out=7)
    batch = {k: v for k, v in batch.items() if not k.startswith("map_")}
    assert loaded(batch)["traj"].shape == (1, 2, 7, 2)


def test_all_named_profiles_are_applicable():
    for profile in ABLATION_PROFILES:
        cfg = Cfg()
        apply_ablation(cfg, profile)
