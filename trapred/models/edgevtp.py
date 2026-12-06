# EdgeVTP source adaptation, Apache-2.0. See licenses/EdgeVTP-LICENSE.
"""History-only scene adapter for the native single-trajectory EdgeVTP model."""
from __future__ import annotations

import torch
from torch import nn

from trapred.config import EdgeVTPCfg
from trapred.models.edgevtp_impl.network import NetGINConv_ve


def adapt_edgevtp_scene(batch, historical_steps, radius):
    """Pack complete observed tracks and build independent per-scene radius graphs.

    Upstream assumes complete tracks. Incomplete neighbors are omitted rather
    than treating padding as vehicle motion. Focal histories must be complete.
    Neither future labels nor map geometry are used by this map-free model.
    """
    agents = batch['agents'].float()
    b, n, t, _ = agents.shape
    if t != historical_steps:
        raise ValueError('EdgeVTP history length differs from checkpoint configuration')
    valid = agents[..., 20] > 0.5
    complete = valid.all(-1)
    if not complete[:, 0].all():
        raise ValueError('EdgeVTP requires complete focal observation histories')
    scene, actor = complete.nonzero(as_tuple=True)
    positions = agents[scene, actor, :, :2]
    delta = torch.cat([torch.zeros_like(positions[:, :1]),
                       positions[:, 1:] - positions[:, :-1]], dim=1)
    distance = torch.cdist(positions[:, -1], positions[:, -1])
    connected = (scene[:, None] == scene[None]) & (distance <= radius)
    connected.fill_diagonal_(False)
    edges = connected.nonzero(as_tuple=False).t().contiguous()
    focal = (actor == 0).nonzero(as_tuple=True)[0]
    return positions, delta, edges, focal


class EdgeVTPAdapted(nn.Module):
    adapted_baseline = True
    native_loss = 'edgevtp'

    def __init__(self, *, t_out, dt=.1, edgevtp_config=None, **_ignored):
        super().__init__()
        self.cfg = EdgeVTPCfg(**(edgevtp_config or {}))
        cfg = self.cfg
        if (cfg.historical_steps < 2 or t_out < 1 or dt <= 0 or
                cfg.radius <= 0 or cfg.num_heads not in (1, 2, 4) or cfg.num_layers < 1 or
                cfg.feedforward_dim < 1 or not 0 <= cfg.dropout < 1 or
                not 1 <= cfg.reduction_ratio <= cfg.historical_steps * 2):
            raise ValueError('Invalid EdgeVTP dimensions, radius, dropout or attention settings')
        self.t_out, self.dt, self.n_modes = t_out, dt, 1
        config = {
            'input_data': {'observed_steps': cfg.historical_steps,
                           'prtediction_step': t_out, 'reduction_ratio': cfg.reduction_ratio},
            'training': {'use_residual_separation': cfg.residual_separation,
                         'backbone': 'transformer', 'output_type': 'one_shot_bezier',
                         'num_heads': cfg.num_heads, 'num_layers': cfg.num_layers,
                         'ffl': cfg.feedforward_dim, 'dropout': cfg.dropout},
        }
        self.network = NetGINConv_ve(cfg.historical_steps * 2, t_out, config)

    def forward(self, batch):
        pos, delta, edges, focal = adapt_edgevtp_scene(
            batch, self.cfg.historical_steps, self.cfg.radius)
        relative = self.network.infer(
            delta[:, None], torch.cat([pos.flatten(1), delta.flatten(1)], -1), edges,
            seq_len=self.t_out, start_pos=pos[:, -1],
            x_cx=pos.flatten(1), x_delta=delta.flatten(1))
        trajectory = relative.float().cumsum(1) + pos[:, -1:, :]
        trajectory = trajectory[focal, None]
        return {'traj': trajectory, 'pi': trajectory.new_zeros(len(focal), 1)}

    def training_loss(self, out, batch):
        valid = batch['future_valid'] > .5
        target = torch.where(valid[..., None], batch['future'].float(), 0.)
        error = torch.where(valid[..., None], out['traj'][:, 0].float() - target, 0.)
        # Upstream average masked squared position error, focal future only.
        loss = error.square().sum() / valid.sum().clamp_min(1)
        return {'loss': loss, 'reg': loss.detach()}

    @staticmethod
    def build_optimizer(parameters, train_cfg):
        optimizer = torch.optim.Adam(parameters, lr=train_cfg.lr,
                                     weight_decay=train_cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[40, 60, 70], gamma=.1)
        return optimizer, scheduler
