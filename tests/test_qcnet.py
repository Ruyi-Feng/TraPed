"""QCNet port: graph semantics, native loss, invariances and checkpoint IO."""
from __future__ import annotations

import pytest
import torch

from trapred.config import ModelCfg, TrainCfg
from trapred.data.windows import F_A
from trapred.models.factory import build_model, load_model_from_ckpt, model_kwargs
from trapred.models.qcnet import AttentionLayer, _rotate


def scene(*, batch_size=2, actors=3, history=12, maps=4, points=6, future=12):
    agents = torch.zeros(batch_size, actors, history, F_A)
    time = torch.arange(history) * 0.1
    for i in range(actors):
        agents[:, i, :, 0] = (time - time[-1]) * (6 + i)
        agents[:, i, :, 1] = i * 3.5
        agents[:, i, :, 2] = 6 + i
        agents[:, i, :, 9] = 1
        agents[:, i, :, 20] = 1
    agents[:, -1, :3] = 0
    map_points = torch.zeros(batch_size, maps, points, 4)
    map_points[..., 0] = torch.linspace(-20, 40, points)
    map_points[..., 1] = torch.arange(maps)[None, :, None] * 3.5
    map_points[..., 3] = 1
    return {
        "agents": agents, "map_pts": map_points,
        "map_src": torch.ones(batch_size, maps, dtype=torch.long),
        "map_mark": torch.zeros(batch_size, maps, dtype=torch.long),
        "map_valid": torch.ones(batch_size, maps),
        "future": torch.stack([torch.arange(1, future + 1) * 0.6,
                                torch.zeros(future)], -1)[None].expand(batch_size, -1, -1).clone(),
        "future_valid": torch.ones(batch_size, future),
    }


def config(dim=16):
    cfg = ModelCfg(d_model=dim, nhead=2, n_social_layers=1,
                   n_map_layers=1, n_decoder_layers=1, n_modes=6, dropout=0.0)
    cfg.qcnet.num_freq_bands = 4
    cfg.qcnet.head_dim = 8
    return cfg


@pytest.mark.parametrize("empty", ["none", "map", "neighbors", "all_context"])
def test_forward_and_backward_missing_context(empty):
    batch = scene()
    if empty in ("map", "all_context"):
        batch["map_valid"].zero_()
    if empty in ("neighbors", "all_context"):
        batch["agents"][:, 1:].zero_()
    batch["future_valid"][0, -2:] = 0
    model = build_model("qcnet", t_out=12, dt=0.1, model=config())
    out = model(batch)
    assert out["traj"].shape == (2, 6, 12, 2)
    assert out["pi"].shape == (2, 6)
    assert (out["scale"] > 0).all()
    assert torch.isfinite(out["traj"]).all()
    losses = model.training_loss(out, batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    gradients = [p.grad for p in model.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)


def test_checkpoint_roundtrip_and_optimizer(tmp_path):
    cfg = config()
    cfg.qcnet.num_recurrent_steps = 2
    model = build_model("qcnet", t_out=12, dt=0.1, model=cfg).eval()
    batch = scene()
    with torch.no_grad():
        expected = model(batch)
    path = tmp_path / "best_qcnet.pt"
    torch.save({"arch": "qcnet", "cfg": model_kwargs(cfg, t_out=12, dt=0.1),
                "model": model.state_dict()}, path)
    restored = load_model_from_ckpt(path, torch.device("cpu"))
    with torch.no_grad():
        actual = restored(batch)
    torch.testing.assert_close(actual["traj"], expected["traj"])
    torch.testing.assert_close(actual["pi"], expected["pi"])
    opt, scheduler = model.build_optimizer(model.parameters(), TrainCfg(epochs=70))
    parameters = [id(p) for group in opt.param_groups for p in group["params"]]
    assert len(parameters) == len(set(parameters)) == len(list(model.parameters()))
    assert scheduler.T_max == 70


def test_sparse_attention_matches_dense_reference():
    torch.manual_seed(7)
    layer = AttentionLayer(8, 2, 4, 0.0, bipartite=True).eval()
    source, target = torch.randn(3, 8), torch.randn(2, 8)
    # Every source is connected to both targets.
    edges = torch.tensor([[0, 1, 2, 0, 1, 2], [0, 0, 0, 1, 1, 1]])
    relative = torch.randn(6, 8)
    actual = layer(source, target, edges, relative)
    src, dst = layer.src_norm(source), layer.dst_norm(target)
    r = layer.r_norm(relative).reshape(2, 3, 8)
    q = layer.to_q(dst).reshape(2, 2, 4)
    k = layer.to_k(src)[None] + layer.to_k_r(r)
    v = layer.to_v(src)[None] + layer.to_v_r(r)
    logits = (q[:, None] * k.reshape(2, 3, 2, 4)).sum(-1) / 2
    aggregate = (v.reshape(2, 3, 2, 4) * logits.softmax(1)[..., None]).sum(1).flatten(1)
    gate = torch.sigmoid(layer.to_g(torch.cat([aggregate, dst], -1)))
    aggregate = aggregate + gate * (layer.to_s(dst) - aggregate)
    expected = target + layer.attn_postnorm(layer.to_out(aggregate))
    expected = expected + layer.ff_postnorm(layer.ff_mlp(layer.ff_prenorm(expected)))
    torch.testing.assert_close(actual, expected)


def test_future_invariance_and_batch_isolation():
    batch = scene()
    model = build_model("qcnet", t_out=12, dt=0.1, model=config()).eval()
    with torch.no_grad():
        before = model(batch)
        batch["future"] += 100
        batch["future_valid"].zero_()
        after = model(batch)
        single = model({key: value[:1] for key, value in batch.items()})
    torch.testing.assert_close(before["traj"], after["traj"])
    torch.testing.assert_close(before["pi"], after["pi"])
    torch.testing.assert_close(single["traj"], before["traj"][:1], atol=2e-5, rtol=2e-5)
    assert model.training_loss(after, batch)["loss"] == 0


def test_query_centric_rotation_and_translation():
    batch = scene()
    model = build_model("qcnet", t_out=12, dt=0.1, model=config()).eval()
    angle = torch.tensor(0.7)
    shift = torch.tensor([11.0, -4.0])
    moved = {k: v.clone() for k, v in batch.items()}
    valid = moved["agents"][..., 20] > 0.5
    moved["agents"][..., :2] = _rotate(moved["agents"][..., :2], angle) + shift
    moved["agents"][..., 2:4] = _rotate(moved["agents"][..., 2:4], angle)
    moved["agents"][..., 8] = angle.sin()
    moved["agents"][..., 9] = angle.cos()
    moved["agents"][~valid] = 0
    moved["map_pts"][..., :2] = _rotate(moved["map_pts"][..., :2], angle) + shift
    with torch.no_grad():
        before, after = model(batch), model(moved)
    expected = _rotate(before["traj"], angle) + shift
    torch.testing.assert_close(after["traj"], expected, atol=5e-4, rtol=5e-4)
    torch.testing.assert_close(after["pi"], before["pi"], atol=5e-4, rtol=5e-4)


def test_native_laplace_objective_matches_closed_form():
    model = build_model("qcnet", t_out=12, dt=0.1, model=config())
    shape = (2, 6, 12, 2)
    out = {"loc_propose_pos": torch.zeros(shape), "loc_refine_pos": torch.zeros(shape),
           "scale_propose_pos": torch.ones(shape), "scale_refine_pos": torch.ones(shape),
           "pi": torch.zeros(2, 6), "target_origin": torch.zeros(2, 2),
           "target_heading": torch.zeros(2)}
    batch = {"future": torch.zeros(2, 12, 2), "future_valid": torch.ones(2, 12)}
    loss = model.training_loss(out, batch)["loss"]
    torch.testing.assert_close(loss, 6 * torch.tensor(2.0).log())


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is unavailable")
def test_production_cuda_amp_backward_memory():
    torch.manual_seed(42)
    batch = {k: v.cuda() for k, v in scene(
        batch_size=4, actors=12, history=80, maps=48, points=20, future=60
    ).items()}
    cfg = ModelCfg(d_model=128, nhead=8, n_social_layers=2,
                   n_map_layers=1, n_decoder_layers=2, n_modes=6, dropout=0.1)
    model = build_model("qcnet", t_out=60, dt=0.1, model=cfg).cuda()
    torch.cuda.reset_peak_memory_stats()
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.autocast("cuda", dtype=dtype):
        out = model(batch)
    losses = model.training_loss(out, batch)
    assert torch.isfinite(losses["loss"])
    losses["loss"].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    peak = torch.cuda.max_memory_allocated()
    print(f"QCNet full-size AMP forward/backward peak: {peak / 1024 ** 3:.2f} GiB")
    assert peak < 10 * 1024 ** 3
