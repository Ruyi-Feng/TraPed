"""CPU checks for recurrence, scene isolation, label masking and checkpoint identity."""
from copy import deepcopy

import pytest
import torch

from trapred.config import ModelCfg, load_config
from trapred.models.factory import build_model, model_kwargs, load_model_from_ckpt
from trapred.models.tamba import affine_scan


def scene(batch_size=2, actors=3, history=12, future=6):
    a = torch.zeros(batch_size, actors, history, 21)
    a[..., 0] = (torch.arange(history) - history + 1) * .6
    a[..., 1] = torch.arange(actors)[None, :, None] * 3.5
    a[..., 2] = 6
    a[..., 9] = a[..., 20] = 1
    maps = torch.zeros(batch_size, 3, 5, 4)
    maps[..., 0] = torch.linspace(-10, 50, 5)
    maps[..., 1] = torch.tensor([0., 3.5, 7.])[None, :, None]
    maps[..., 3] = 1
    return {'agents': a, 'map_pts': maps, 'map_src': torch.tensor([0, 1, 2])[None].expand(batch_size, -1),
            'map_valid': torch.ones(batch_size, 3),
            'future': torch.stack([torch.arange(1, future + 1) * .6, torch.zeros(future)], -1)[None].expand(batch_size, -1, -1).clone(),
            'future_valid': torch.ones(batch_size, future)}


def config():
    cfg = ModelCfg(d_model=16, n_modes=3, dropout=0.)
    cfg.tamba.historical_steps = 12
    cfg.tamba.state_dim = 4
    cfg.tamba.temporal_layers = cfg.tamba.interaction_layers = cfg.tamba.decoder_layers = 1
    return cfg


def model():
    return build_model('tamba_adapted', t_out=6, dt=.1, model=config())


def test_parallel_scan_matches_serial_states_and_gradients_with_masked_steps():
    torch.manual_seed(1)
    a = torch.rand(2, 13, 3, 4, dtype=torch.double, requires_grad=True)
    b = torch.randn(2, 13, 3, 4, dtype=torch.double, requires_grad=True)
    states, hidden = [], torch.zeros_like(b[:, 0])
    for t in range(a.size(1)):
        hidden = a[:, t] * hidden + b[:, t]
        states.append(hidden)
    expected = torch.stack(states, 1)
    observed = affine_scan(a, b)
    torch.testing.assert_close(observed, expected)
    first = torch.autograd.grad(observed.square().sum(), (a, b), retain_graph=True)
    second = torch.autograd.grad(expected.square().sum(), (a, b))
    for x, y in zip(first, second):
        torch.testing.assert_close(x, y)
    masked_a, masked_b = a.detach().clone(), b.detach().clone()
    masked_a[:, 4:6] = 1
    masked_b[:, 4:6] = 0
    masked = affine_scan(masked_a, masked_b)
    torch.testing.assert_close(masked[:, 4], masked[:, 3])
    torch.testing.assert_close(masked[:, 5], masked[:, 3])


def test_forward_objective_and_cpu_gradients_are_finite_without_optimizer_step():
    net, batch = model(), scene()
    out = net(batch)
    assert out['traj'].shape == out['scale'].shape == (2, 3, 6, 2)
    assert out['pi'].shape == (2, 3)
    assert (out['scale'] >= .1).all()
    losses = net.training_loss(out, batch)
    assert all(torch.isfinite(v) for v in losses.values())
    losses['loss'].backward()
    for name, parameter in net.named_parameters():
        assert parameter.grad is not None, f'Unused trainable parameter: {name}'
        assert torch.isfinite(parameter.grad).all(), name
    assert net.agent_embed[0].weight.grad.abs().sum() > 0
    assert net.temporal[0].ssm.A_log.grad.abs().sum() > 0
    assert net.score_head[-1].weight.grad.abs().sum() > 0


def test_inference_is_independent_of_labels_other_scenes_and_padded_values():
    net, batch = model().eval(), scene()
    batch['agents'][:, 2, :, 20] = 0
    batch['map_valid'][:, 2] = 0
    batch['agents'][:, 1, :3, 20] = 0
    with torch.no_grad():
        expected = net(batch)
        changed = deepcopy(batch)
        changed['future'].fill_(float('nan'))
        changed['future_valid'].zero_()
        changed['agents'][:, 2, :, :20] = float('nan')
        changed['agents'][:, 1, :3, :20] = float('nan')
        changed['map_pts'][:, 2] = float('nan')
        changed['agents'][1, :, :, :2] += 1000
        observed = net(changed)
        single = net({key: value[:1] for key, value in batch.items()})
    for key in ('traj', 'scale', 'pi', 'proposal'):
        torch.testing.assert_close(observed[key][:1], expected[key][:1])
        torch.testing.assert_close(single[key], expected[key][:1], atol=2e-5, rtol=2e-5)


def test_missing_maps_neighbors_and_observation_gaps_stay_finite():
    net, batch = model(), scene(1, 1)
    batch['map_valid'].zero_()
    batch['map_pts'].fill_(float('nan'))
    batch['agents'][:, :, 4:7, 20] = 0
    batch['agents'][:, :, 4:7, :20] = float('nan')
    out = net(batch)
    assert all(torch.isfinite(v).all() for v in out.values())
    assert torch.isfinite(net.training_loss(out, batch)['loss'])


def test_actor_and_map_permutations_preserve_predictions_when_distances_are_distinct():
    net, batch = model().eval(), scene()
    with torch.no_grad():
        expected = net(batch)
        changed = deepcopy(batch)
        changed['agents'] = changed['agents'][:, [0, 2, 1]]
        for key in ('map_pts', 'map_src', 'map_valid'):
            changed[key] = changed[key][:, [2, 0, 1]]
        observed = net(changed)
    for key in expected:
        torch.testing.assert_close(expected[key], observed[key], atol=1e-5, rtol=1e-5)


def test_masked_nan_targets_and_empty_targets_do_not_corrupt_objective():
    net, batch = model(), scene()
    batch['future_valid'][:, -2:] = 0
    out = net(batch)
    expected = net.training_loss(out, batch)
    batch['future'][:, -2:] = float('nan')
    observed = net.training_loss(out, batch)
    for key in expected:
        torch.testing.assert_close(expected[key], observed[key])
    batch['future_valid'].zero_()
    batch['future'].fill_(float('nan'))
    loss = net.training_loss(out, batch)['loss']
    assert loss == 0 and loss.requires_grad


def test_refinement_and_classification_respect_detached_coordinates():
    net, batch = model(), scene()
    out = net(batch)
    losses = net.training_loss(out, batch)
    assert torch.autograd.grad(out['traj'].sum(), out['proposal'], retain_graph=True, allow_unused=True)[0] is None
    gradients = torch.autograd.grad(losses['cls'], (out['traj'], out['scale'], out['pi']), allow_unused=True)
    assert gradients[0] is None and gradients[1] is None
    assert gradients[2] is not None and gradients[2].abs().sum() > 0


def test_checkpoint_roundtrip_retains_architecture_and_predictions(tmp_path):
    cfg, batch = config(), scene()
    net = build_model('tamba_adapted', t_out=6, dt=.1, model=cfg).eval()
    path = tmp_path / 'best_tamba_adapted.pt'
    torch.save({'arch': 'tamba_adapted', 'cfg': model_kwargs(cfg, t_out=6, dt=.1), 'model': net.state_dict()}, path)
    restored = load_model_from_ckpt(path, torch.device('cpu'))
    assert restored.config == net.config
    with torch.no_grad():
        first, second = net(batch), restored(batch)
    for key in first:
        torch.testing.assert_close(first[key], second[key])


def test_actual_configuration_uses_full_shared_cache_dimensions_on_cpu():
    from trapred.data.dataset import SceneDataset
    cfg = load_config('configs/tamba_adapted_baseline.yaml')
    if not (cfg.out_path / 'cache/meta.json').is_file():
        pytest.skip('Shared integration cache is not installed')
    net = build_model('tamba_adapted', t_out=60, dt=.1, model=cfg.model).eval()
    dataset = SceneDataset(cfg.out_path / 'cache', 'train')
    batch = {k: value.unsqueeze(0) for k, value in dataset[len(dataset) // 2].items()}
    with torch.no_grad():
        out = net(batch)
        loss = net.training_loss(out, batch)['loss']
    assert out['traj'].shape == (1, 6, 60, 2)
    assert torch.isfinite(loss)
    assert not net.implementation_metadata()['official_reproduction']


def test_cpu_bfloat16_autocast_keeps_recurrence_and_objective_finite():
    net, batch = model(), scene()
    with torch.autocast('cpu', dtype=torch.bfloat16):
        out = net(batch)
    loss = net.training_loss(out, batch)['loss']
    assert out['traj'].dtype == out['scale'].dtype == torch.float32
    assert torch.isfinite(loss)
    loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in net.parameters() if p.grad is not None)


def test_invalid_observation_or_horizon_is_rejected():
    cfg = config()
    with pytest.raises(ValueError, match='divide evenly'):
        build_model('tamba_adapted', t_out=7, dt=.1, model=cfg)
    batch = scene()
    batch['agents'][0, 0, -1, 20] = 0
    with pytest.raises(ValueError, match='final focal'):
        model()(batch)
