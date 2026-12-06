# Copyright (c) 2026, Hua Hu. All rights reserved.
# TraPed adaptation of HuaHu-yizhou/NDPNet, commit 814544e98171f2bd1e27e63f99aa4ba6794f05ab.
# Licensed under the Apache License, Version 2.0. See licenses/NDPNet-LICENSE.
"""Full NDPNet using the shared scene cache and focal-vehicle supervision.

The upstream map/agent encoders and dual-stage decoder live in ndpnet_impl.
Only schema, graph backend, training protocol and documented loss fixes differ.
"""
from __future__ import annotations

import math
import torch
from torch import nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

from trapred.config import NDPNetCfg
from trapred.models.qcnet import _rotate, QCNetAdapted
from trapred.models.ndpnet_impl.native import Batch, wrap_angle
from trapred.models.ndpnet_impl.map_encoder import NDPNetMapEncoder
from trapred.models.ndpnet_impl.agent_encoder import NDPNetAgentEncoder
from trapred.models.ndpnet_impl.decoder import NDPNetDecoder


@torch.no_grad()
def adapt_ndpnet_scene(batch):
    """Build history-only graph. Future values/masks never enter this function."""
    a = batch['agents'].float()
    b, n, t, _ = a.shape
    device = a.device
    observed = a[..., 20] > 0.5
    valid = torch.zeros_like(observed)
    valid[..., 1:] = observed[..., 1:] & observed[..., :-1]
    pos = torch.where(observed[..., None], a[..., :2], 0.0)
    head = torch.where(observed, torch.atan2(a[..., 8], a[..., 9]), 0.0)
    velocity = torch.where(observed[..., None], a[..., 2:4], 0.0)
    data = Batch(b)
    data['agent'] = {
        'num_nodes': b * n,
        'batch': torch.arange(b, device=device).repeat_interleave(n),
        'position': pos.reshape(b * n, t, 2),
        'heading': head.reshape(b * n, t),
        'velocity': velocity.reshape(b * n, t, 2),
        'valid_mask': valid.reshape(b * n, t),
        'predict_mask': valid[..., -1:].reshape(b * n, 1),
        'length': a[..., 11].reshape(b * n, t),
        'width': a[..., 12].reshape(b * n, t),
        'height': a.new_zeros(b * n, t),
        # Shared cache contains road vehicles, Waymo VEHICLE=1.
        'type': torch.ones(b * n, device=device, dtype=torch.long),
    }
    pts = batch['map_pts'][..., :2].float()
    vectors = pts[..., 1:, :] - pts[..., :-1, :]
    poly_valid = (batch['map_valid'] > 0.5) & (batch['map_src'] == 1)
    point_valid = (vectors.square().sum(-1) > 1e-8) & poly_valid[..., None]
    poly_valid &= point_valid.any(-1)
    group, poly = poly_valid.nonzero(as_tuple=True)
    chosen = pts[group, poly]
    vec = vectors[group, poly]
    pv = point_valid[group, poly]
    m = len(group)
    edge_point, point = pv.nonzero(as_tuple=True)
    map_pos = chosen[:, 0]
    # First valid segment defines each centerline's frame.
    first = pv.long().argmax(-1)
    direction = vec[torch.arange(m, device=device), first]
    data['map_polygon'] = {
        'num_nodes': m, 'batch': group, 'position': map_pos,
        'orientation': torch.atan2(direction[:, 1], direction[:, 0]),
        'type': torch.zeros(m, device=device, dtype=torch.long),  # UNDEFINED road class
        'speed_limit': a.new_zeros(m),  # unavailable, not inferred from observed speed
        'stop_sign_mask': torch.zeros(m, device=device, dtype=torch.bool),
        'stop_sign_position': a.new_zeros(m, 2),
        'trafic_signal_mask': torch.zeros(m, t, device=device, dtype=torch.bool),
        'traffic_signal_state': torch.full((m, t), 9, device=device, dtype=torch.long),
        'stop_point': a.new_zeros(m, t, 2),
    }
    segment = vec[edge_point, point]
    data['map_point'] = {
        'num_nodes': len(point), 'position': chosen[edge_point, point],
        'orientation': torch.atan2(segment[:, 1], segment[:, 0]),
        'magnitude': torch.linalg.vector_norm(segment, dim=-1),
        'type': torch.full_like(point, 12),  # CENTERLINE
        'side': torch.full_like(point, 2),
    }
    data['map_point', 'to', 'map_polygon'] = {
        'edge_index': torch.stack([torch.arange(len(point), device=device), edge_point]),
    }
    data['map_polygon', 'to', 'map_polygon'] = {
        'edge_index': torch.empty(2, 0, device=device, dtype=torch.long),
        'type': torch.empty(0, device=device, dtype=torch.long),
    }
    return data


@torch.no_grad()
def future_targets(batch, origin, heading, dt, min_speed):
    """Derive training-only heading/velocity labels from valid focal positions."""
    target = _rotate(batch['future'].float() - origin[:, None], -heading[:, None])
    valid = batch['future_valid'] > 0.5
    previous = torch.cat([target.new_zeros(len(target), 1, 2), target[:, :-1]], 1)
    pair_valid = valid & torch.cat([valid.new_ones(len(valid), 1), valid[:, :-1]], 1)
    velocity = (target - previous) / dt
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    reliable = pair_valid & (speed >= min_speed)
    direction = torch.atan2(velocity[..., 1], velocity[..., 0])
    # Carry last reliable direction across standstill; do not supervise its heading.
    times = torch.arange(1, target.size(1) + 1, device=target.device)[None]
    last = torch.where(reliable, times, 0).cummax(-1).values
    bank = torch.cat([direction.new_zeros(len(target), 1), direction], -1)
    direction = bank.gather(1, last)
    return target, valid, pair_valid, velocity, speed, direction, reliable


def motion_coherence_loss(position, heading, target_velocity, target_heading,
                          pair_valid, heading_valid, dt):
    """Euler consistency with valid transitions and wrapped forward heading increments.

    Unlike released compute_head_dynamic_loss, delta is theta[t]-theta[t-1].
    The direct heading output is supervised, never the Laplace position scale.
    """
    previous_pos = torch.cat([position.new_zeros(len(position), 1, 2), position[:, :-1]], 1)
    previous_head = torch.cat([heading.new_zeros(len(heading), 1), heading[:, :-1]], 1)
    gt_previous_head = torch.cat([target_heading.new_zeros(len(heading), 1), target_heading[:, :-1]], 1)
    # Displacement-derived interval velocity lives between t-1 and t.
    # Its speed/direction reconstructs the GT displacement on that interval.
    dynamic_pos = previous_pos + target_velocity * dt
    pose_error = torch.linalg.vector_norm(position - dynamic_pos, dim=-1)
    gt_increment = wrap_angle(target_heading - gt_previous_head)
    head_error = wrap_angle(heading - previous_head - gt_increment).abs()
    transition_heading_valid = heading_valid & torch.cat(
        [heading_valid.new_ones(len(heading_valid), 1), heading_valid[:, :-1]], 1)

    def reduce(error, mask):
        return ((error * mask).sum(0) / mask.sum(0).clamp_min(1)).mean()
    return reduce(pose_error, pair_valid), reduce(head_error, transition_heading_valid)


class NDPNetAdapted(nn.Module):
    adapted_baseline = True
    native_loss = 'ndpnet'
    build_optimizer = QCNetAdapted.build_optimizer

    def __init__(self, *, t_out, d_model=128, nhead=8, n_modes=6,
                 n_social_layers=2, n_map_layers=1, n_decoder_layers=2,
                 dropout=0.1, dt=0.1, ndpnet_config=None, **_ignored):
        super().__init__()
        cfg = NDPNetCfg(**(ndpnet_config or {}))
        if not 0 < cfg.proximal_steps < t_out:
            raise ValueError('NDPNet proximal_steps must be inside the future horizon')
        if (cfg.recurrent_proximal < 1 or cfg.recurrent_distant < 1 or
            cfg.proximal_steps % cfg.recurrent_proximal or
            (t_out - cfg.proximal_steps) % cfg.recurrent_distant):
            raise ValueError('NDPNet near/distant steps must be divisible by their recurrent counts')
        self.cfg, self.t_out, self.dt, self.n_modes = cfg, t_out, dt, n_modes
        common = dict(input_dim=2, hidden_dim=d_model, num_historical_steps=cfg.historical_steps,
                      num_freq_bands=cfg.num_freq_bands, num_heads=nhead,
                      head_dim=cfg.head_dim, dropout=dropout)
        self.map_encoder = NDPNetMapEncoder(**common, pl2pl_radius=cfg.pl2pl_radius, num_layers=n_map_layers)
        self.agent_encoder = NDPNetAgentEncoder(**common, time_span=cfg.time_span,
            pl2a_radius=cfg.pl2a_radius, a2a_radius=cfg.a2a_radius, num_layers=n_social_layers)
        self.decoder = NDPNetDecoder(**common, output_dim=2, output_head=True,
            num_future_steps=t_out, num_modes=n_modes, num_recurrent_steps_lat=cfg.recurrent_distant,
            num_recurrent_steps_prox=cfg.recurrent_proximal, num_proximal_steps=cfg.proximal_steps,
            num_t2m_steps=cfg.historical_steps, pl2m_radius=cfg.pl2m_radius,
            a2m_radius=cfg.a2m_radius, num_layers=n_decoder_layers)

    def forward(self, batch):
        if batch['agents'].size(2) != self.cfg.historical_steps:
            raise ValueError('NDPNet history length differs from checkpoint configuration')
        data = adapt_ndpnet_scene(batch)
        use_checkpoint = self.training and self.cfg.activation_checkpointing and torch.is_grad_enabled()
        run = (lambda fn, *args: checkpoint(fn, *args, use_reentrant=False)) if use_checkpoint else (lambda fn, *args: fn(*args))
        map_enc = run(self.map_encoder, data)
        enc = run(self.agent_encoder, data, map_enc)
        out = run(self.decoder, data, {**map_enc, **enc})
        b, n = batch['agents'].shape[:2]
        # Cache only contains focal futures. Retain all actors in native encoding/decoding.
        focal = torch.arange(b, device=batch['agents'].device) * n
        out = {key: value[focal] for key, value in out.items()}
        origin = data['agent']['position'][focal, -1]
        head = data['agent']['heading'][focal, -1]
        out['traj'] = _rotate(out['loc_refine_pos'], head[:, None, None]) + origin[:, None, None]
        out['scale'] = out['scale_refine_pos']
        out['target_origin'], out['target_heading'] = origin, head
        return out

    def training_loss(self, out, batch):
        target, valid, pair_valid, velocity, speed, head, head_valid = future_targets(
            batch, out['target_origin'], out['target_heading'], self.dt, self.cfg.heading_min_speed)
        proposal, refined = out['loc_propose_pos_all'].float(), out['loc_refine_pos'].float()
        winner = (torch.linalg.vector_norm(refined - target[:, None], dim=-1) * valid[:, None]).sum(-1).argmin(-1)
        rows = torch.arange(len(target), device=target.device)

        def regression(loc, scale, angle, concentration):
            loc, scale = loc[rows, winner].float(), scale[rows, winner].float().clamp_min(1e-6)
            error = ((2 * scale).log() + (loc - target).abs() / scale).sum(-1)
            theta = angle[rows, winner, :, 0].float()
            kappa = concentration[rows, winner, :, 0].float().clamp_min(1e-6)
            # Stable log I0, mathematically the same von-Mises NLL as upstream.
            circular = -kappa * (head - theta).cos() + math.log(2 * math.pi)
            circular += torch.special.i0e(kappa).log() + kappa
            pos_loss = ((error * valid).sum(0) / valid.sum(0).clamp_min(1)).mean()
            head_loss = ((circular * head_valid).sum(0) / head_valid.sum(0).clamp_min(1)).mean()
            return pos_loss + head_loss

        propose_loss = regression(proposal, out['scale_propose_pos_all'], out['loc_propose_head_all'], out['conc_propose_head_all'])
        refine_loss = regression(refined, out['scale_refine_pos'], out['loc_refine_head'], out['conc_refine_head'])
        pose_loss, heading_loss = motion_coherence_loss(
            refined[rows, winner], out['loc_refine_head'][rows, winner, :, 0].float(),
            velocity, head, pair_valid, head_valid, self.dt)
        # Retain focal binary classification and ignore additional matching modes.
        # Match horizon adapts to 6 s rather than hard-coded WOMD 3/5/8 s indices.
        inds = torch.tensor([self.t_out * 3 // 8 - 1, self.t_out * 5 // 8 - 1, self.t_out - 1], device=target.device)
        error = refined[:, :, inds] - target[:, None, inds]
        local_error = _rotate(error, -head[:, None, inds])
        observed_speed = torch.linalg.vector_norm(batch['agents'][:, 0, -1, 2:4].float(), dim=-1)
        factor = ((observed_speed - 1.4) * 0.5 / 9.6 + 0.5).clamp(0.5, 1.0)
        thresholds = target.new_tensor([[2., 1.], [3.6, 1.8], [6., 3.]])
        match = (local_error.abs() < thresholds[None, None] * factor[:, None, None, None]).all(-1).any(-1)
        match[rows, winner] = False
        cls_valid = valid[:, inds].all(-1, keepdim=True) & ~match
        label = F.one_hot(winner, self.n_modes).float()
        logits = out['pi'].float()
        probability = logits.sigmoid()
        pt = probability * label + (1 - probability) * (1 - label)
        alpha = 0.25 * label + 0.75 * (1 - label)
        focal = F.binary_cross_entropy_with_logits(logits, label, reduction='none') * (1 - pt).square() * alpha
        cls_loss = 10 * (focal * cls_valid).sum() / cls_valid.sum().clamp_min(1)
        pose_loss = self.cfg.pose_weight * pose_loss
        heading_loss = self.cfg.heading_weight * heading_loss
        return {'loss': propose_loss + refine_loss + cls_loss + pose_loss + heading_loss,
                'reg_propose': propose_loss.detach(), 'reg_refine': refine_loss.detach(),
                'cls': cls_loss.detach(), 'motion_pose': pose_loss.detach(),
                'motion_heading': heading_loss.detach()}
