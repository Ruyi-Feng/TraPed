"""Independent Tamba-inspired vehicle/map baseline; not an official reproduction.

Source paper: Huang et al., CVPR 2025, arXiv:2503.10898.
The official repository contains no model implementation. All choices absent
from the paper, native scan complexity, and data limitations are documented
in docs/TAMBA_ADAPTED_BASELINE.md. No Proposed modules or losses are used.
"""
from __future__ import annotations

from dataclasses import asdict
import math

import torch
from torch import nn
import torch.nn.functional as F

from trapred.config import TambaCfg


def affine_scan(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """Solve h[t]=a[t]*h[t-1]+b[t], h[-1]=0, with a stable parallel prefix.

    Shape [batch, time, channel, state]. O(log T) parallel rounds, O(T log T)
    work in this portable backend. No division by cumulative products.
    """
    offset = 1
    while offset < a.size(1):
        b = torch.cat([b[:, :offset], b[:, offset:] + a[:, offset:] * b[:, :-offset]], dim=1)
        a = torch.cat([a[:, :offset], a[:, offset:] * a[:, :-offset]], dim=1)
        offset *= 2
    return b


class SelectiveSSM(nn.Module):
    """Input-dependent diagonal SSM with causal depthwise convolution and gating."""

    def __init__(self, dim, state, expand, kernel):
        super().__init__()
        self.inner, self.state, self.kernel = dim * expand, state, kernel
        rank = max(1, math.ceil(dim / 16))
        self.in_proj = nn.Linear(dim, 2 * self.inner)
        self.conv = nn.Conv1d(self.inner, self.inner, kernel, groups=self.inner)
        self.x_proj = nn.Linear(self.inner, rank + 2 * state, bias=False)
        self.dt_proj = nn.Linear(rank, self.inner)
        self.A_log = nn.Parameter(torch.arange(1, state + 1).float().log().repeat(self.inner, 1))
        self.D = nn.Parameter(torch.ones(self.inner))
        self.out_proj = nn.Linear(self.inner, dim)
        self.rank = rank
        nn.init.constant_(self.dt_proj.bias, -3.9)

    def forward(self, x, valid, *, return_state=False):
        x = torch.where(valid[..., None], x, torch.zeros_like(x))
        u, gate = self.in_proj(x).chunk(2, dim=-1)
        u = torch.where(valid[..., None], u, torch.zeros_like(u))
        u = F.silu(self.conv(F.pad(u.transpose(1, 2), (self.kernel - 1, 0))).transpose(1, 2))
        raw_dt, B, C = torch.split(self.x_proj(u), [self.rank, self.state, self.state], dim=-1)
        dt = F.softplus(self.dt_proj(raw_dt).float())
        # Always integrate in float32 under BF16/FP16 autocast.
        decay = torch.exp(-dt[..., None] * self.A_log.float().exp())
        drive = dt[..., None] * B.float().unsqueeze(-2) * u.float().unsqueeze(-1)
        keep = valid[..., None, None]
        decay = torch.where(keep, decay, torch.ones_like(decay))
        drive = torch.where(keep, drive, torch.zeros_like(drive))
        states = affine_scan(decay, drive)
        y = (states * C.float().unsqueeze(-2)).sum(-1) + self.D.float() * u.float()
        y = self.out_proj(y * F.silu(gate.float()))
        y = torch.where(valid[..., None], y, torch.zeros_like(y))
        return (y, states[:, -1]) if return_state else y


class SSMBlock(nn.Module):
    def __init__(self, dim, cfg, dropout):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.ssm = SelectiveSSM(dim, cfg.state_dim, cfg.expand, cfg.conv_kernel)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def forward(self, x, valid):
        x = x + self.drop(self.ssm(self.norm(x), valid))
        x = x + self.drop(self.ff(self.ff_norm(x)))
        return torch.where(valid[..., None], x, torch.zeros_like(x))


class CrossSSM(nn.Module):
    """Query-conditioned read/update of a shared encoded scene SSM state.

    This is an explicit independent interpretation of Cross-Tamba. The paper
    does not specify an executable Q/K/V-to-selective-scan algorithm.
    """

    def __init__(self, dim, cfg, dropout):
        super().__init__()
        self.memory_norm = nn.LayerNorm(dim)
        self.memory_ssm = SelectiveSSM(dim, cfg.state_dim, cfg.expand, cfg.conv_kernel)
        inner = dim * cfg.expand
        self.state_dim = cfg.state_dim
        self.inner = inner
        self.query_norm = nn.LayerNorm(dim)
        self.query_proj = nn.Linear(dim, 3 * inner + 2 * cfg.state_dim)
        self.out_proj = nn.Linear(inner, dim)
        self.ff_norm = nn.LayerNorm(dim)
        self.ff = nn.Sequential(nn.Linear(dim, 4 * dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim))
        self.drop = nn.Dropout(dropout)

    def summarize(self, memory, valid):
        encoded, state = self.memory_ssm(self.memory_norm(memory), valid, return_state=True)
        pooled = (encoded * valid[..., None]).sum(1) / valid.sum(1, keepdim=True).clamp_min(1)
        return state, pooled

    def forward(self, query, state):
        state, pooled = state
        query = query + pooled[:, None]
        u, gate, dt, B, C = torch.split(
            self.query_proj(self.query_norm(query)),
            [self.inner, self.inner, self.inner, self.state_dim, self.state_dim], dim=-1,
        )
        dt = F.softplus(dt.float() - 3.9)
        updated = (torch.exp(-dt[..., None] * self.memory_ssm.A_log.float().exp()) * state[:, None]
                   + dt[..., None] * B.float().unsqueeze(-2) * F.silu(u.float()).unsqueeze(-1))
        readout = (updated * C.float().unsqueeze(-2)).sum(-1) + self.memory_ssm.D.float() * u.float()
        x = query + self.drop(self.out_proj(readout * F.silu(gate.float())))
        return x + self.drop(self.ff(self.ff_norm(x)))


def _ordered(x, valid, key):
    """Canonical near-to-far order for set tokens; masked tokens are last."""
    order = torch.where(valid, key, torch.full_like(key, float('inf'))).argsort(dim=1, stable=True)
    return x.gather(1, order[..., None].expand(-1, -1, x.size(-1))), valid.gather(1, order)


class TambaAdapted(nn.Module):
    def __init__(self, *, t_out=60, dt=.1, d_model=128, n_modes=6, dropout=.1,
                 tamba_config=None, **_):
        super().__init__()
        cfg = TambaCfg()
        for name, value in (tamba_config or {}).items():
            if not hasattr(cfg, name):
                raise ValueError(f'Unknown Tamba setting: {name}')
            setattr(cfg, name, value)
        if min(d_model, n_modes, t_out, cfg.historical_steps, cfg.state_dim, cfg.expand,
               cfg.conv_kernel, cfg.temporal_layers, cfg.interaction_layers,
               cfg.map_layers, cfg.decoder_layers, cfg.recurrent_steps) < 1:
            raise ValueError('Tamba dimensions/layer counts must be positive')
        if t_out % cfg.recurrent_steps:
            raise ValueError('Tamba future length must divide evenly into recurrent steps')
        if dt <= 0 or not 0 <= dropout < 1 or cfg.classification_weight < 0:
            raise ValueError('Invalid Tamba time step, dropout or classification weight')
        self.config, self.t_out, self.dt, self.n_modes = cfg, t_out, dt, n_modes
        dim = d_model
        self.agent_embed = nn.Sequential(nn.Linear(8, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
        self.polyline_embeds = nn.ModuleList([
            nn.Sequential(nn.Linear(4, dim), nn.LayerNorm(dim), nn.GELU(), nn.Linear(dim, dim))
            for _ in range(3)
        ])
        self.point_encoder = SSMBlock(dim, cfg, dropout)
        self.polyline_pool = nn.Linear(2 * dim, dim)
        self.temporal = nn.ModuleList([SSMBlock(dim, cfg, dropout) for _ in range(cfg.temporal_layers)])
        self.interaction = nn.ModuleList([SSMBlock(dim, cfg, dropout) for _ in range(cfg.interaction_layers)])
        self.map_encoder = nn.ModuleList([SSMBlock(dim, cfg, dropout) for _ in range(cfg.map_layers)])
        self.mode_queries = nn.Parameter(torch.randn(1, n_modes, dim) * .02)
        self.decoder = nn.ModuleList([CrossSSM(dim, cfg, dropout) for _ in range(cfg.decoder_layers)])
        self.proposal_feedback = nn.Sequential(nn.Linear(2, dim), nn.GELU(), nn.Linear(dim, dim))
        self.proposal_head = nn.Sequential(nn.LayerNorm(dim), nn.Linear(dim, dim), nn.GELU(),
                                           nn.Linear(dim, 2 * t_out // cfg.recurrent_steps))
        self.trajectory_embed = nn.Sequential(nn.Linear(3, dim), nn.GELU(), nn.Linear(dim, dim))
        self.refine_temporal = SSMBlock(dim, cfg, dropout)
        self.refine_cross = CrossSSM(dim, cfg, dropout)
        self.refine_head = nn.Linear(dim, 4)
        self.score_rnn = nn.GRU(dim, dim, batch_first=True)
        self.score_head = nn.Sequential(nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1))

    def encode_scene(self, batch):
        a = batch['agents']
        b, n, t, _ = a.shape
        if t != self.config.historical_steps:
            raise ValueError(f'Tamba expects {self.config.historical_steps} observed steps, got {t}')
        valid = a[..., 20] > .5
        if not valid[:, 0, -1].all():
            raise ValueError('Tamba requires a valid final focal observation')
        clean = torch.where(valid[..., None], a, torch.zeros_like(a)).float()
        time = torch.linspace(-1, 0, t, device=a.device)[None, None, :, None].expand(b, n, -1, -1)
        focal = torch.zeros(b, n, t, 1, device=a.device)
        focal[:, 0] = 1
        features = torch.cat([clean[..., :2] / 50., clean[..., 2:4] / 20.,
                              clean[..., 8:10], time, focal], -1)
        x = self.agent_embed(features).reshape(b * n, t, -1)
        tv = valid.reshape(b * n, t)
        x = torch.where(tv[..., None], x, torch.zeros_like(x))
        for layer in self.temporal:
            x = layer(x, tv)
        times = torch.arange(t, device=a.device).expand(b * n, -1)
        last = torch.where(tv, times, -1).max(-1).values.clamp_min(0)
        h = x[torch.arange(b * n, device=a.device), last].reshape(b, n, -1)
        positions = clean.reshape(b * n, t, -1)[torch.arange(b * n, device=a.device), last, :2].reshape(b, n, 2)
        av = valid.any(-1)
        actors, av = _ordered(h, av, ((positions - positions[:, :1]) ** 2).sum(-1))
        for layer in self.interaction:
            actors = layer(actors, av)

        pts, mv = batch['map_pts'], batch['map_valid'] > .5
        pts = torch.where(mv[..., None, None], pts, torch.zeros_like(pts)).float()
        if pts.size(1) == 0 or pts.size(2) == 0:
            raise ValueError('Use at least one masked map token for an empty map')
        src = batch['map_src'].clamp(0, 2).long()
        pf = torch.cat([pts[..., :2] / 50., pts[..., 2:4]], -1)
        p = sum(embed(pf) * (src == i)[..., None, None] for i, embed in enumerate(self.polyline_embeds))
        m, points = pts.shape[1:3]
        pv = mv.reshape(b * m, 1).expand(-1, points)
        p = self.point_encoder(p.reshape(b * m, points, -1), pv)
        maps = self.polyline_pool(torch.cat([p.mean(1), p.max(1).values], -1)).reshape(b, m, -1)
        maps, mv = _ordered(maps, mv, pts[..., :2].square().sum(-1).min(-1).values)
        for layer in self.map_encoder:
            maps = layer(maps, mv)
        focal_history = x.reshape(b, n, t, -1)[:, 0]
        memory = torch.cat([focal_history, actors, maps], 1)
        mask = torch.cat([valid[:, 0], av, mv], 1)
        return memory, mask, h[:, :1]

    def forward(self, batch):
        memory, valid, focal = self.encode_scene(batch)
        b = memory.size(0)
        query = self.mode_queries.expand(b, -1, -1) + focal
        states = [layer.summarize(memory, valid) for layer in self.decoder]
        chunks = []
        endpoint = memory.new_zeros(b, self.n_modes, 2)
        for _ in range(self.config.recurrent_steps):
            query = query + self.proposal_feedback(endpoint / 50.)
            for layer, state in zip(self.decoder, states):
                query = layer(query, state)
            chunk = self.proposal_head(query).reshape(b, self.n_modes, -1, 2).float()
            chunks.append(chunk)
            endpoint = endpoint + chunk.sum(2)
        proposal = torch.cat(chunks, 2).cumsum(2)
        # Refinement cannot backpropagate through the proposal coordinates.
        base = proposal.detach()
        future_time = torch.linspace(1 / self.t_out, 1, self.t_out, device=base.device)
        time = future_time[None, None, :, None].expand(b, self.n_modes, -1, -1)
        feature = self.trajectory_embed(torch.cat([base / 50., time], -1))
        feature = feature + query.detach().unsqueeze(2)
        all_valid = torch.ones(b * self.n_modes, self.t_out, device=base.device, dtype=torch.bool)
        feature = self.refine_temporal(feature.reshape(b * self.n_modes, self.t_out, -1), all_valid)
        feature = feature.reshape(b, self.n_modes * self.t_out, -1)
        feature = self.refine_cross(feature, self.refine_cross.summarize(memory, valid))
        feature = feature.reshape(b, self.n_modes, self.t_out, -1)
        correction = self.refine_head(feature).float()
        traj = base + correction[..., :2]
        scale = F.softplus(correction[..., 2:]) + .1
        _, hidden = self.score_rnn(feature.reshape(b * self.n_modes, self.t_out, -1))
        pi = self.score_head(hidden[-1]).reshape(b, self.n_modes)
        return {'traj': traj, 'scale': scale, 'pi': pi, 'proposal': proposal}

    def training_loss(self, out, batch):
        valid = batch['future_valid'] > .5
        if valid.size(1) != self.t_out:
            raise ValueError('Future label length differs from the Tamba prediction horizon')
        target = torch.where(valid[..., None], batch['future'], torch.zeros_like(batch['future'])).float()
        if not torch.isfinite(target).all():
            raise ValueError('Non-finite valid future target')
        count = valid.sum(-1)
        usable = count > 0
        if not usable.any():
            zero = sum(out[key].sum() for key in ('traj', 'scale', 'pi', 'proposal')) * 0.
            return {'loss': zero, 'proposal': zero, 'refine': zero, 'cls': zero}
        mask = valid[:, None].float()
        proposal = out['proposal'].float()
        cost = (((proposal - target[:, None]).square().sum(-1) + 1e-8).sqrt() * mask).sum(-1)
        winner = cost.detach().argmin(-1)
        row = torch.arange(target.size(0), device=target.device)
        proposal_error = (proposal[row, winner] - target).square().sum(-1)
        proposal_loss = ((proposal_error * valid).sum(-1) / count.clamp_min(1))[usable].mean()
        scale = out['scale'].float()
        nll = ((out['traj'].float() - target[:, None]).abs() / scale + torch.log(2 * scale)).sum(-1)
        refinement = ((nll[row, winner] * valid).sum(-1) / count.clamp_min(1))[usable].mean()
        # Full trajectory mixture, with location and scale detached for scoring.
        log_likelihood = -(nll.detach() * mask).sum(-1)
        classification = -torch.logsumexp(F.log_softmax(out['pi'].float(), -1) + log_likelihood, -1)
        classification = (classification / count.clamp_min(1))[usable].mean()
        loss = proposal_loss + refinement + self.config.classification_weight * classification
        return {'loss': loss, 'proposal': proposal_loss, 'refine': refinement, 'cls': classification}

    def build_optimizer(self, parameters, train_cfg):
        optimizer = torch.optim.Adam(parameters, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=.1, patience=5)
        return optimizer, scheduler

    def implementation_metadata(self):
        return {'name': 'Tamba-Adapted', 'official_reproduction': False,
                'paper_reported_parameters': 4_540_000,
                'actual_parameters': sum(p.numel() for p in self.parameters()),
                'component_parameters': {name: sum(p.numel() for p in module.parameters())
                                         for name, module in self.named_children()},
                'direct_parameters': sum(p.numel() for p in self.parameters(recurse=False)),
                'd_model': self.mode_queries.size(-1), 'modes': self.n_modes,
                'future_steps': self.t_out, 'dt': self.dt,
                'scan_backend': 'native-pytorch-parallel-prefix', 'config': asdict(self.config)}
