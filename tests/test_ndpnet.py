"""NDPNet protocol, graph isolation, motion consistency and checkpoint regression tests."""
from dataclasses import asdict
import math

import pytest
import torch

from test_qcnet import scene, config
from trapred.models.factory import build_model, model_kwargs, load_model_from_ckpt
from trapred.models.ndpnet import adapt_ndpnet_scene, motion_coherence_loss
from trapred.models.ndpnet_impl.native import radius, radius_graph
from trapred.models.qcnet import _rotate


@pytest.fixture(autouse=True)
def small_cpu_thread_pool():
    previous = torch.get_num_threads()
    torch.set_num_threads(2)
    yield
    torch.set_num_threads(previous)


def ndp_config():
    cfg = config()
    cfg.ndpnet.historical_steps = 12
    cfg.ndpnet.proximal_steps = 6
    cfg.ndpnet.num_freq_bands = 4
    cfg.ndpnet.head_dim = 8
    cfg.ndpnet.activation_checkpointing = True
    return cfg


def test_grouped_radius_matches_brute_force_and_never_crosses_scenes():
    torch.manual_seed(1)
    x, y = torch.randn(7, 2), torch.randn(5, 2)
    bx, by = torch.tensor([0, 0, 2, 2, 2, 3, 3]), torch.tensor([0, 1, 2, 3, 3])
    actual = radius(x, y, 1.5, bx, by)
    expected = (((y[:, None] - x[None]).square().sum(-1) < 1.5**2) & (by[:, None] == bx[None])).nonzero().t()
    assert sorted(map(tuple, actual.t().tolist())) == sorted(map(tuple, expected.t().tolist()))
    edges = radius_graph(x, 3, bx)
    assert (bx[edges[0]] == bx[edges[1]]).all()
    assert (edges[0] != edges[1]).all()


@pytest.mark.parametrize('empty', ['none', 'map', 'neighbors', 'all_context'])
def test_full_network_missing_context_backward_and_checkpointing(empty):
    batch = scene()
    if empty in ('map', 'all_context'):
        batch['map_valid'].zero_()
    if empty in ('neighbors', 'all_context'):
        batch['agents'][:, 1:].zero_()
    batch['future_valid'][0, -2:] = 0
    net = build_model('ndpnet', t_out=12, dt=0.1, model=ndp_config())
    out = net(batch)
    assert out['traj'].shape == (2, 6, 12, 2)
    assert out['loc_refine_head'].shape == (2, 6, 12, 1)
    assert (out['scale'] > 0).all()
    loss = net.training_loss(out, batch)
    assert all(torch.isfinite(value) for value in loss.values())
    loss['loss'].backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_future_label_invariance_scene_isolation_and_checkpoint_roundtrip(tmp_path):
    cfg = ndp_config()
    model = build_model('ndpnet', t_out=12, dt=0.1, model=cfg).eval()
    batch = scene()
    with torch.no_grad():
        before = model(batch)
        single = model({k: v[:1] for k, v in batch.items()})
        batch['future'] += 1000
        batch['future_valid'].zero_()
        after = model(batch)
    torch.testing.assert_close(before['traj'], after['traj'])
    torch.testing.assert_close(before['pi'], after['pi'])
    torch.testing.assert_close(before['traj'][:1], single['traj'], atol=5e-5, rtol=5e-5)
    assert model.training_loss(after, batch)['loss'] == 0
    path = tmp_path / 'best_ndpnet.pt'
    torch.save({'arch': 'ndpnet', 'cfg': model_kwargs(cfg, t_out=12, dt=0.1), 'model': model.state_dict()}, path)
    restored = load_model_from_ckpt(path, 'cpu')
    assert asdict(restored.cfg) == asdict(cfg.ndpnet)
    with torch.no_grad():
        torch.testing.assert_close(restored(batch)['traj'], before['traj'])


def test_rigid_transform_equivariance():
    batch = scene()
    moved = {k: v.clone() for k, v in batch.items()}
    angle, shift = torch.tensor(0.7), torch.tensor([11., -4.])
    observed = moved['agents'][..., 20] > 0.5
    moved['agents'][..., :2] = _rotate(moved['agents'][..., :2], angle) + shift
    moved['agents'][..., 2:4] = _rotate(moved['agents'][..., 2:4], angle)
    moved['agents'][..., 8], moved['agents'][..., 9] = angle.sin(), angle.cos()
    moved['agents'][~observed] = 0
    moved['map_pts'][..., :2] = _rotate(moved['map_pts'][..., :2], angle) + shift
    model = build_model('ndpnet', t_out=12, dt=0.1, model=ndp_config()).eval()
    with torch.no_grad():
        before, after = model(batch), model(moved)
    torch.testing.assert_close(after['traj'], _rotate(before['traj'], angle) + shift, atol=2e-3, rtol=2e-3)
    torch.testing.assert_close(after['pi'], before['pi'], atol=2e-3, rtol=2e-3)


def test_turning_consistency_uses_forward_wrapped_heading_delta():
    heading = torch.tensor([[0.1, 0.2, 0.3, 0.4]])
    velocity = torch.stack([heading.cos(), heading.sin()], -1) * 5
    position = (velocity * 0.1).cumsum(1)
    mask = torch.ones(1, 4, dtype=torch.bool)
    pose, head = motion_coherence_loss(position, heading, velocity, heading, mask, mask, .1)
    assert pose < 1e-6 and head < 1e-6
    wrong = motion_coherence_loss(position, -heading, velocity, heading, mask, mask, .1)[1]
    assert wrong > .1
    # A branch crossing is a small angular change, not a near-2pi error.
    wrapped = torch.tensor([[3.1, -3.1, -3.0, -2.9]])
    assert motion_coherence_loss(position, wrapped, velocity, wrapped, mask, mask, .1)[1] < 1e-6


def test_checkpointing_has_same_outputs_and_gradients():
    cfg = ndp_config()
    first = build_model('ndpnet', t_out=12, dt=.1, model=cfg).train()
    cfg.ndpnet.activation_checkpointing = False
    second = build_model('ndpnet', t_out=12, dt=.1, model=cfg).train()
    second.load_state_dict(first.state_dict())
    batch = scene()
    a, b = first(batch), second(batch)
    torch.testing.assert_close(a['traj'], b['traj'])
    first.training_loss(a, batch)['loss'].backward()
    second.training_loss(b, batch)['loss'].backward()
    for x, y in zip(first.parameters(), second.parameters()):
        if x.grad is not None:
            torch.testing.assert_close(x.grad, y.grad)


def test_mini_production_horizon_backward_and_checkpoint_roundtrip(tmp_path):
    from pathlib import Path
    from trapred.config import load_config
    cfg = load_config(Path(__file__).resolve().parents[1] / 'configs/ndpnet_mini.yaml').model
    model = build_model('ndpnet', t_out=60, dt=.1, model=cfg).train()
    assert sum(p.numel() for p in model.parameters()) == 2056641
    batch = scene(batch_size=1, actors=3, history=80, maps=4, points=6, future=60)
    out = model(batch)
    assert out['traj'].shape == (1, 6, 60, 2)
    losses = model.training_loss(out, batch)
    assert all(torch.isfinite(value).all() for value in losses.values())
    losses['loss'].backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    path = tmp_path / 'best_ndpnet.pt'
    torch.save({'arch': 'ndpnet', 'cfg': model_kwargs(cfg, t_out=60, dt=.1), 'model': model.state_dict()}, path)
    restored = load_model_from_ckpt(path, 'cpu')
    assert restored.cfg.head_dim == 13
    model.eval()
    with torch.no_grad():
        torch.testing.assert_close(restored(batch)['traj'], model(batch)['traj'])


@pytest.mark.skipif(not torch.cuda.is_available(), reason='CUDA is unavailable')
def test_dense_production_cuda_amp_memory_and_gradients():
    from trapred.config import load_config
    torch.manual_seed(42)
    cfg = load_config('configs/ndpnet_baseline.yaml')
    batch = scene(batch_size=8, actors=12, history=80, maps=48, points=20, future=60)
    # A dense worst case: every map token and actor is within the spatial radius.
    batch['agents'][..., 1] *= .1
    batch['map_pts'][..., 1] *= .02
    batch = {k: v.cuda() for k, v in batch.items()}
    model = build_model('ndpnet', t_out=60, dt=.1, model=cfg.model).cuda().train()
    optimizer, _ = model.build_optimizer(model.parameters(), cfg.train)
    torch.cuda.reset_peak_memory_stats()
    with torch.autocast('cuda', dtype=torch.bfloat16):
        out = model(batch)
    loss = model.training_loss(out, batch)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)
    optimizer.step()
    peak = torch.cuda.max_memory_allocated() / 1024**3
    print(f'NDPNet dense batch8 AMP+AdamW peak: {peak:.2f} GiB')
    assert peak < 10
