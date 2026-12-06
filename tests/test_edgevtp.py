"""EdgeVTP graph semantics, labels, independent scenes and checkpoint protocol."""
from copy import deepcopy

import pytest
import torch

from trapred.config import ModelCfg, TrainCfg, load_config
from trapred.eval.metrics import batch_metrics
from trapred.models.edgevtp import adapt_edgevtp_scene
from trapred.models.edgevtp_impl.gin_conv2 import GINConv
from trapred.models.factory import build_model, load_model_from_ckpt, model_kwargs
from trapred.train import _training_objective


def scene(batch_size=2, actors=3, history=12, future=10):
    a = torch.zeros(batch_size, actors, history, 21)
    a[..., 0] = (torch.arange(history) - history + 1) * .6
    a[..., 1] = torch.arange(actors)[None, :, None] * 3.5
    a[..., 2] = 6.
    a[..., 9] = a[..., 20] = 1.
    return {'agents': a, 'future': torch.stack([torch.arange(1, future+1)*.6,
             torch.zeros(future)], -1)[None].expand(batch_size, -1, -1).clone(),
            'future_valid': torch.ones(batch_size, future)}


def config():
    cfg = ModelCfg()
    cfg.edgevtp.historical_steps = 12
    cfg.edgevtp.dropout = 0.
    return cfg


def test_radius_graph_is_per_scene_and_omits_incomplete_neighbors():
    batch = scene()
    batch['agents'][0, 2, 0, 20] = 0
    batch['agents'][1, 2, :, 1] = 40.
    pos, delta, edges, focal = adapt_edgevtp_scene(batch, 12, 30.)
    assert pos.shape == (5, 12, 2)
    assert focal.tolist() == [0, 2]
    assert set(map(tuple, edges.t().tolist())) == {(0, 1), (1, 0), (2, 3), (3, 2)}
    assert (delta[:, 0] == 0).all()
    torch.testing.assert_close(delta[:, 1:], pos[:, 1:] - pos[:, :-1])
    batch['agents'][0, 0, 0, 20] = 0
    with pytest.raises(ValueError, match='complete focal'):
        adapt_edgevtp_scene(batch, 12, 30.)


def test_gin_matches_explicit_weighted_additive_messages_and_gradients():
    first, second = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
    conv = GINConv(first, second, train_eps=True)
    x = torch.randn(4, 3, requires_grad=True)
    edges = torch.tensor([[0, 0, 1, 2, 3], [0, 1, 1, 1, 2]])
    weights = torch.tensor([9., .5, 7., .2, .8])
    total = torch.stack([torch.zeros(3), x[0]*.5 + x[2]*.2, x[3]*.8, torch.zeros(3)])
    expected = first((1+conv.eps)*x) + second(total)
    observed = conv(x, edges, weights)
    torch.testing.assert_close(observed, expected)
    a = torch.autograd.grad(observed.sum(), x, retain_graph=True)[0]
    b = torch.autograd.grad(expected.sum(), x)[0]
    torch.testing.assert_close(a, b)


@pytest.mark.parametrize('batch_size,actors', [(2, 3), (1, 1)])
def test_forward_native_objective_and_backward(batch_size, actors):
    batch = scene(batch_size, actors)
    net = build_model('edgevtp', t_out=10, dt=.1, model=config()).train()
    out = net(batch)
    assert out['traj'].shape == (batch_size, 1, 10, 2)
    assert out['pi'].shape == (batch_size, 1)
    loss = _training_objective(net, out, batch, {})['loss']
    expected = ((out['traj'][:, 0] - batch['future'])**2).sum() / batch['future_valid'].sum()
    torch.testing.assert_close(loss, expected)
    loss.backward()
    gradients = [p.grad for p in net.parameters() if p.grad is not None]
    assert gradients and all(torch.isfinite(g).all() for g in gradients)
    assert net.network.output_layer.weight.grad.abs().sum() > 0
    assert net.network.conv_cx.eps.grad is not None
    metrics = batch_metrics(out, batch['future'], batch['future_valid'])
    assert metrics['minADE'] == metrics['top3ADE'] == metrics['mlADE']
    assert metrics['minFDE'] == metrics['top3FDE'] == metrics['mlFDE']


def test_inference_ignores_futures_padding_maps_and_other_scenes():
    net = build_model('edgevtp', t_out=10, dt=.1, model=config()).eval()
    batch = scene()
    batch['agents'][:, 2, 0, 20] = 0
    with torch.no_grad():
        reference = net(batch)['traj']
        altered = deepcopy(batch)
        altered['future'].fill_(float('nan'))
        altered['future_valid'].zero_()
        altered['map_pts'] = torch.full((2, 1, 2, 4), float('nan'))
        altered['agents'][:, 2, :, :20] = 99999.
        torch.testing.assert_close(net(altered)['traj'], reference)
        alone = {k: v[:1] for k, v in batch.items()}
        torch.testing.assert_close(net(alone)['traj'], reference[:1], atol=1e-5, rtol=1e-5)
        altered['agents'][1, :, :, :2] *= 100
        torch.testing.assert_close(net(altered)['traj'][:1], reference[:1], atol=1e-5, rtol=1e-5)


def test_masked_future_nan_does_not_corrupt_loss():
    batch = scene()
    net = build_model('edgevtp', t_out=10, dt=.1, model=config())
    out = net(batch)
    batch['future_valid'][:, -2:] = 0
    batch['future'][:, -2:] = float('nan')
    assert torch.isfinite(net.training_loss(out, batch)['loss'])
    batch['future_valid'].zero_()
    loss = net.training_loss(out, batch)['loss']
    assert loss == 0
    loss.backward()


def test_checkpoint_roundtrip_and_native_optimizer(tmp_path):
    cfg = config()
    net = build_model('edgevtp', t_out=10, dt=.1, model=cfg).eval()
    path = tmp_path / 'best_edgevtp.pt'
    torch.save({'arch': 'edgevtp', 'cfg': model_kwargs(cfg, t_out=10, dt=.1),
                'model': net.state_dict()}, path)
    loaded = load_model_from_ckpt(path, torch.device('cpu'))
    torch.testing.assert_close(net(scene())['traj'], loaded(scene())['traj'])
    assert loaded.n_modes == 1
    optimizer, scheduler = loaded.build_optimizer(loaded.parameters(), TrainCfg())
    assert isinstance(optimizer, torch.optim.Adam)
    assert isinstance(scheduler, torch.optim.lr_scheduler.MultiStepLR)
    assert list(scheduler.milestones) == [40, 60, 70]


def test_production_config_reuses_shared_window_and_native_head():
    cfg = load_config('configs/edgevtp_baseline.yaml')
    assert cfg.window.t_input_s == 8 and cfg.window.t_horizon_s == 6
    net = build_model('edgevtp', t_out=60, dt=.1, model=cfg.model).eval()
    with torch.no_grad():
        out = net(scene(history=80, future=60))
    assert out['traj'].shape == (2, 1, 60, 2)
    assert torch.isfinite(out['traj']).all()
