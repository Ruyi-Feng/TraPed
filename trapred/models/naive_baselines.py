"""Position-only baselines with direct future-coordinate decoding.

These architectures deliberately have no CV anchor, trajectory integration,
map inputs, learned uncertainty or proposed-model auxiliary objectives.
Legacy Transformer/LSTM checkpoints retain their original implementations.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from trapred.data.windows import IDX_VALID
from trapred.models.baselines import _agent_pad_mask, _last_valid
from trapred.models.mat import MLP


def _position_features(agents: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    valid = agents[..., IDX_VALID] > 0.5
    xy = torch.where(valid.unsqueeze(-1), agents[..., :2], 0.0)
    return torch.cat([xy, valid.unsqueeze(-1).to(xy.dtype)], dim=-1), valid


class _BestOfKObjective:
    native_loss = "naive_best_of_k"

    def training_loss(self, out: dict, batch: dict) -> dict:
        """Unweighted best-ADE Smooth L1 regression plus hard mode CE."""
        traj, pi = out["traj"].float(), out["pi"].float()
        future = batch["future"].float()
        valid = batch["future_valid"] > 0.5
        if (valid.sum(dim=-1) == 0).any():
            raise ValueError("each sample needs at least one valid future point")
        delta = torch.where(valid[:, None, :, None], traj - future[:, None], 0.0)
        ade = delta.norm(dim=-1).sum(dim=-1) / valid.sum(dim=-1, keepdim=True)
        winner = ade.detach().argmin(dim=-1)
        selected = traj[torch.arange(len(traj), device=traj.device), winner]
        # Select valid coordinates before reduction, including for missing NaN labels.
        target = torch.where(valid.unsqueeze(-1), future, 0.0)
        prediction = torch.where(valid.unsqueeze(-1), selected, 0.0)
        point_loss = F.smooth_l1_loss(prediction, target, reduction="none").mean(dim=-1)
        regression = (point_loss.sum(dim=-1) / valid.sum(dim=-1)).mean()
        classification = F.cross_entropy(pi, winner)
        return {"loss": regression + classification,
                "reg": regression.detach(), "cls": classification.detach()}


class DirectTrajectoryDecoder(nn.Module):
    """Map candidate contexts directly to [K,T,2] positions and K scores."""

    def __init__(self, dim: int, t_out: int, n_modes: int, dropout: float):
        super().__init__()
        self.t_out, self.n_modes = t_out, n_modes
        self.mode_q = nn.Parameter(torch.randn(1, n_modes, dim) * 0.02)
        self.traj_head = MLP([dim, dim, t_out * 2], dropout)
        self.pi_head = nn.Linear(dim, 1)

    def forward(self, context: torch.Tensor) -> dict:
        q = context[:, None] + self.mode_q
        traj = self.traj_head(q).view(len(q), self.n_modes, self.t_out, 2)
        # The common evaluator expects scale, but these models do not train uncertainty.
        return {"traj": traj, "pi": self.pi_head(q).squeeze(-1),
                "scale": torch.ones_like(traj)}


class TransformerNaive(_BestOfKObjective, nn.Module):
    display_name = "Transformer-Naive"

    def __init__(self, *, t_out: int, d_model: int = 128, nhead: int = 4,
                 n_temporal_layers: int = 2, n_social_layers: int = 2,
                 n_decoder_layers: int = 1, n_modes: int = 6,
                 dropout: float = 0.1, ffn_mult: int = 4, dt: float = 0.1,
                 max_t: int = 128, **_ignored):
        super().__init__()
        self.t_out, self.n_modes, self.dt = int(t_out), int(n_modes), float(dt)
        self.d_model = d_model
        self.agent_in = MLP([3, d_model, d_model], dropout)
        self.time_pe = nn.Parameter(torch.randn(1, max_t, d_model) * 0.02)
        layer_kwargs = dict(d_model=d_model, nhead=nhead,
                            dim_feedforward=d_model * ffn_mult, dropout=dropout,
                            activation="gelu", batch_first=True, norm_first=True)
        self.temporal = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer_kwargs), n_temporal_layers)
        self.social = nn.TransformerEncoder(nn.TransformerEncoderLayer(**layer_kwargs), n_social_layers)
        self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**layer_kwargs), n_decoder_layers)
        self.mode_q = nn.Parameter(torch.randn(1, n_modes, d_model) * 0.02)
        self.traj_head = MLP([d_model, d_model, t_out * 2], dropout)
        self.pi_head = nn.Linear(d_model, 1)

    def forward(self, batch: dict) -> dict:
        features, valid = _position_features(batch["agents"])
        b, n, t, _ = features.shape
        if t > self.time_pe.size(1):
            raise ValueError("history exceeds learned positional embedding length")
        agent_ok = valid.any(dim=-1)
        time_pad = ~valid.reshape(b * n, t)
        time_pad = time_pad.clone()
        time_pad[time_pad.all(dim=-1)] = False
        x = self.agent_in(features).reshape(b * n, t, self.d_model) + self.time_pe[:, :t]
        x = self.temporal(x, src_key_padding_mask=time_pad)
        h = _last_valid(x, valid.reshape(b * n, t)).reshape(b, n, self.d_model)
        h = h * agent_ok.unsqueeze(-1)
        h = self.social(h, src_key_padding_mask=_agent_pad_mask(agent_ok))
        h = h * agent_ok.unsqueeze(-1)
        q = self.mode_q.expand(b, -1, -1) + h[:, :1]
        q = self.decoder(q, h, memory_key_padding_mask=_agent_pad_mask(agent_ok))
        traj = self.traj_head(q).view(b, self.n_modes, self.t_out, 2)
        return {"traj": traj, "pi": self.pi_head(q).squeeze(-1),
                "scale": torch.ones_like(traj)}


class LSTMNaive(_BestOfKObjective, nn.Module):
    display_name = "LSTM-Naive"

    def __init__(self, *, t_out: int, d_model: int = 128,
                 n_temporal_layers: int = 2, n_modes: int = 6,
                 dropout: float = 0.1, dt: float = 0.1, **_ignored):
        super().__init__()
        self.t_out, self.n_modes, self.dt = int(t_out), int(n_modes), float(dt)
        self.d_model = d_model
        self.agent_in = MLP([3, d_model, d_model], dropout)
        self.encoder = nn.LSTM(d_model, d_model, num_layers=n_temporal_layers,
                               batch_first=True,
                               dropout=dropout if n_temporal_layers > 1 else 0.0)
        self.social = MLP([2 * d_model, d_model, d_model], dropout)
        self.decoder = DirectTrajectoryDecoder(d_model, t_out, n_modes, dropout)

    def forward(self, batch: dict) -> dict:
        features, valid = _position_features(batch["agents"])
        b, n, t, _ = features.shape
        agent_ok = valid.any(dim=-1)
        x = self.agent_in(features).reshape(b * n, t, self.d_model)
        encoded, _ = self.encoder(x)
        h = _last_valid(encoded, valid.reshape(b * n, t)).reshape(b, n, self.d_model)
        h = h * agent_ok.unsqueeze(-1)
        weight = agent_ok[:, 1:].unsqueeze(-1).to(h.dtype)
        neighbors = (h[:, 1:] * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        context = self.social(torch.cat([h[:, 0], neighbors], dim=-1))
        return self.decoder(context)
