"""Regression tests for the centerline-adapted published baselines."""
from __future__ import annotations

import pytest
import torch

from trapred.config import ModelCfg
from trapred.data.windows import F_A
from trapred.models.factory import build_model


def _scene(
    *, batch_size: int = 2, actors: int = 6, history: int = 80,
    map_tokens: int = 12, points: int = 20, future: int = 60,
    centerlines: bool = True,
) -> dict:
    agents = torch.zeros(batch_size, actors, history, F_A)
    time = torch.arange(history, dtype=torch.float32) * 0.1
    for actor in range(actors):
        agents[:, actor, :, 0] = time * (8.0 + actor)
        agents[:, actor, :, 1] = float(actor) * 3.5
        agents[:, actor, :, 2] = 8.0 + actor
        agents[:, actor, :, 8] = 0.0
        agents[:, actor, :, 9] = 1.0
        agents[:, actor, :, 20] = 1.0
    # One neighbor appears part-way through the observation interval.
    if actors > 1:
        agents[:, -1, : history // 3, 20] = 0.0
        agents[:, -1, : history // 3, :6] = 0.0
    # Ego-centric final pose.
    origin = agents[:, :1, -1:, :2].clone()
    agents[..., :2] -= origin

    map_pts = torch.zeros(batch_size, map_tokens, points, 4)
    x = torch.linspace(-50.0, 100.0, points)
    for lane in range(map_tokens):
        map_pts[:, lane, :, 0] = x
        map_pts[:, lane, :, 1] = (lane - map_tokens // 2) * 3.5
        map_pts[:, lane, :, 3] = 1.0
    map_src = torch.zeros(batch_size, map_tokens, dtype=torch.long)
    if centerlines:
        map_src[:, : max(1, map_tokens // 2)] = 1
    future_xy = torch.stack([
        torch.arange(1, future + 1, dtype=torch.float32) * 0.8,
        torch.zeros(future),
    ], dim=-1).expand(batch_size, -1, -1).clone()
    future_valid = torch.ones(batch_size, future)
    future_valid[0, -3:] = 0.0
    return {
        "agents": agents,
        "future": future_xy,
        "future_valid": future_valid,
        "map_pts": map_pts,
        "map_src": map_src,
        "map_mark": torch.zeros(batch_size, map_tokens, dtype=torch.long),
        "map_valid": torch.ones(batch_size, map_tokens),
    }


def _cfg(dim: int = 32) -> ModelCfg:
    return ModelCfg(
        d_model=dim, nhead=4, n_temporal_layers=2, n_social_layers=2,
        n_decoder_layers=1, n_map_layers=2, n_modes=6, dropout=0.0,
    )


@pytest.mark.parametrize("arch", ["lanegcn", "hivt"])
@pytest.mark.parametrize("centerlines", [True, False])
def test_published_baselines_are_finite_with_or_without_centerlines(arch, centerlines):
    batch = _scene(centerlines=centerlines)
    model = build_model(arch, t_out=60, dt=0.1, model=_cfg()).eval()
    with torch.no_grad():
        output = model(batch)
    assert output["traj"].shape == (2, 6, 60, 2)
    assert output["scale"].shape == (2, 6, 60, 2)
    assert output["pi"].shape == (2, 6)
    assert torch.isfinite(output["traj"]).all()
    assert torch.isfinite(output["scale"]).all()
    assert torch.isfinite(output["pi"]).all()
    assert (output["scale"] > 0).all()


@pytest.mark.parametrize("arch", ["lanegcn", "hivt"])
def test_published_native_loss_backward_has_finite_gradients_without_step(arch):
    batch = _scene(batch_size=2, actors=4, map_tokens=6, points=8, future=12)
    model = build_model(arch, t_out=12, dt=0.1, model=_cfg(dim=16))
    output = model(batch)
    stats = model.training_loss(output, batch)
    assert torch.isfinite(stats["loss"])
    stats["loss"].backward()
    gradients = [
        parameter.grad for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)


@pytest.mark.parametrize("arch", ["lanegcn", "hivt"])
def test_published_baselines_support_single_actor_scene(arch):
    batch = _scene(batch_size=1, actors=1, map_tokens=4, points=6, future=10)
    model = build_model(arch, t_out=10, dt=0.1, model=_cfg(dim=16)).eval()
    with torch.no_grad():
        output = model(batch)
    assert output["traj"].shape == (1, 6, 10, 2)
    assert torch.isfinite(output["traj"]).all()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("arch", ["lanegcn", "hivt"])
def test_published_baselines_cuda_amp_forward_is_finite(arch):
    device = torch.device("cuda")
    batch = {key: value.to(device) for key, value in _scene(
        batch_size=4, actors=12, map_tokens=48, points=20
    ).items()}
    cfg = _cfg(dim=128)
    if arch == "hivt":
        cfg.nhead = 8
        cfg.n_temporal_layers = 4
        cfg.n_social_layers = 3
    model = build_model(arch, t_out=60, dt=0.1, model=cfg).to(device).eval()
    torch.cuda.reset_peak_memory_stats(device)
    with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.float16):
        output = model(batch)
    assert torch.isfinite(output["traj"]).all()
    assert torch.isfinite(output["scale"]).all()
    assert torch.isfinite(output["pi"]).all()
    assert torch.cuda.max_memory_allocated(device) < 11 * 1024 ** 3


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
@pytest.mark.parametrize("arch", ["lanegcn", "hivt"])
def test_published_baselines_cuda_amp_native_loss_backward_without_step(arch):
    device = torch.device("cuda")
    batch = {key: value.to(device) for key, value in _scene(
        batch_size=1, actors=6, map_tokens=12, points=20, future=24
    ).items()}
    cfg = _cfg(dim=32)
    model = build_model(arch, t_out=24, dt=0.1, model=cfg).to(device)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast(device_type="cuda", dtype=dtype):
        output = model(batch)
    stats = model.training_loss(output, batch)
    assert torch.isfinite(stats["loss"])
    stats["loss"].backward()
    gradients = [
        parameter.grad for parameter in model.parameters()
        if parameter.grad is not None
    ]
    assert gradients
    assert all(torch.isfinite(gradient).all() for gradient in gradients)
