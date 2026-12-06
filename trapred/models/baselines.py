"""Architecture baselines: Transformer, LSTM and a plain social CVAE.

Both share the same ego-centric agent tensor, multimodal residual-CV
decoder, and loss as the map-aware model so the comparison isolates
sequence encoder + map channel — not data or training protocol.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trapred.data.windows import F_A, IDX_VALID
from trapred.models.mat import MLP, constant_velocity


def _agent_pad_mask(agent_ok: torch.Tensor) -> torch.Tensor | None:
    a_pad = ~agent_ok
    if a_pad.all():
        return None
    a_fix = a_pad.clone()
    a_fix[a_fix.all(dim=-1)] = False
    return a_fix


def _last_valid(seq: torch.Tensor, valid_t: torch.Tensor) -> torch.Tensor:
    """seq [B*N, T, D], valid_t [B*N, T] → [B*N, D] at last valid step."""
    last = valid_t.long().cumsum(dim=-1).argmax(dim=-1)
    idx = torch.arange(seq.size(0), device=seq.device)
    return seq[idx, last]


class ResidualDecoder(nn.Module):
    def __init__(self, d_model: int, t_out: int, n_modes: int, dropout: float, dt: float) -> None:
        super().__init__()
        self.t_out = t_out
        self.n_modes = n_modes
        self.dt = float(dt)
        self.mode_q = nn.Parameter(torch.randn(1, n_modes, d_model) * 0.02)
        self.traj_head = MLP([d_model, d_model, t_out * 2], dropout)
        self.scale_head = MLP([d_model, d_model, t_out * 2], dropout)
        self.pi_head = nn.Linear(d_model, 1)
        # A tiny non-zero initialization keeps the CV anchor at startup while
        # breaking exact mode symmetry.  With an all-zero output layer,
        # endpoint-diversity losses have zero gradient at identical modes.
        nn.init.normal_(self.traj_head.net[-1].weight, std=1.0e-3)
        nn.init.zeros_(self.traj_head.net[-1].bias)

    def forward(self, fused: torch.Tensor, agents: torch.Tensor) -> dict:
        """Decode ``[B,D]`` scene or ``[B,K,D]`` candidate contexts."""
        b = fused.size(0)
        if fused.ndim == 2:
            fused = fused.unsqueeze(1)
        if fused.shape[1] not in (1, self.n_modes):
            raise ValueError(
                f"candidate context has {fused.shape[1]} modes; expected 1 or "
                f"{self.n_modes}"
            )
        q = self.mode_q.expand(b, -1, -1) + fused
        residual = self.traj_head(q).view(b, self.n_modes, self.t_out, 2)
        cv = constant_velocity(agents, self.t_out, self.dt).unsqueeze(1)
        scale = F.softplus(self.scale_head(q).view(b, self.n_modes, self.t_out, 2)) + 0.1
        return {
            "traj": cv + residual,
            "scale": scale,
            "pi": self.pi_head(q).squeeze(-1),
        }


class AgentLSTM(nn.Module):
    """Per-agent LSTM encoder + neighbor mean-pool (no map)."""

    def __init__(
        self,
        *,
        t_out: int,
        d_model: int = 128,
        n_modes: int = 6,
        dropout: float = 0.1,
        dt: float = 0.1,
        n_lstm_layers: int = 2,
        **_ignored,
    ) -> None:
        super().__init__()
        self.t_out = t_out
        self.d_model = d_model
        self.n_modes = n_modes
        self.dt = float(dt)
        self.agent_in = MLP([F_A, d_model, d_model], dropout)
        self.encoder = nn.LSTM(
            d_model, d_model,
            num_layers=n_lstm_layers,
            batch_first=True,
            dropout=dropout if n_lstm_layers > 1 else 0.0,
        )
        self.social = MLP([d_model * 2, d_model, d_model], dropout)
        self.dec = ResidualDecoder(d_model, t_out, n_modes, dropout, dt)

    def forward(self, batch: dict) -> dict:
        agents = batch["agents"]
        b, n, t, _ = agents.shape
        valid_t = agents[..., IDX_VALID] > 0.5
        agent_ok = valid_t.any(dim=-1)
        x = self.agent_in(agents).reshape(b * n, t, self.d_model)
        packed, _ = self.encoder(x)
        h = _last_valid(packed, valid_t.reshape(b * n, t)).reshape(b, n, self.d_model)
        h = h * agent_ok.unsqueeze(-1).to(h.dtype)
        ego = h[:, 0]
        neigh_w = agent_ok[:, 1:].to(h.dtype).unsqueeze(-1)
        neigh = (h[:, 1:] * neigh_w).sum(dim=1) / neigh_w.sum(dim=1).clamp_min(1.0)
        fused = self.social(torch.cat([ego, neigh], dim=-1))
        return self.dec(fused, agents)


class AgentTransformer(nn.Module):
    """Temporal + social Transformer over agents only (no map tokens)."""

    def __init__(
        self,
        *,
        t_out: int,
        d_model: int = 128,
        nhead: int = 4,
        n_temporal_layers: int = 2,
        n_social_layers: int = 2,
        n_decoder_layers: int = 1,
        n_modes: int = 6,
        dropout: float = 0.1,
        ffn_mult: int = 4,
        max_t: int = 128,
        dt: float = 0.1,
        **_ignored,
    ) -> None:
        super().__init__()
        self.t_out = t_out
        self.d_model = d_model
        self.n_modes = n_modes
        self.dt = float(dt)
        dim_ff = d_model * ffn_mult
        self.agent_in = MLP([F_A, d_model, d_model], dropout)
        self.time_pe = nn.Parameter(torch.zeros(1, max_t, d_model))
        nn.init.normal_(self.time_pe, std=0.02)
        tlayer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_ff, dropout, batch_first=True, activation="gelu",
            norm_first=True,
        )
        self.temporal = nn.TransformerEncoder(tlayer, n_temporal_layers)
        slayer = nn.TransformerEncoderLayer(
            d_model, nhead, dim_ff, dropout, batch_first=True, activation="gelu",
            norm_first=True,
        )
        self.social = nn.TransformerEncoder(slayer, n_social_layers)
        dlayer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_ff, dropout, batch_first=True, activation="gelu",
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(dlayer, n_decoder_layers)
        self.mode_q = nn.Parameter(torch.randn(1, n_modes, d_model) * 0.02)
        self.traj_head = MLP([d_model, d_model, t_out * 2], dropout)
        self.scale_head = MLP([d_model, d_model, t_out * 2], dropout)
        self.pi_head = nn.Linear(d_model, 1)
        nn.init.normal_(self.traj_head.net[-1].weight, std=1.0e-3)
        nn.init.zeros_(self.traj_head.net[-1].bias)

    def forward(self, batch: dict) -> dict:
        agents = batch["agents"]
        b, n, t, _ = agents.shape
        if t > self.time_pe.size(1):
            raise ValueError(
                f"history has {t} steps, model supports at most "
                f"{self.time_pe.size(1)}"
            )
        valid_t = agents[..., IDX_VALID] > 0.5
        agent_ok = valid_t.any(dim=-1)
        x = self.agent_in(agents).reshape(b * n, t, self.d_model)
        x = x + self.time_pe[:, :t]
        t_pad = ~valid_t.reshape(b * n, t)
        all_pad = t_pad.all(dim=-1)
        t_pad = t_pad.clone()
        t_pad[all_pad] = False
        x = self.temporal(x, src_key_padding_mask=t_pad)
        h = _last_valid(x, valid_t.reshape(b * n, t)).reshape(b, n, self.d_model)
        h = h * agent_ok.unsqueeze(-1).to(h.dtype)
        h = self.social(h, src_key_padding_mask=_agent_pad_mask(agent_ok))
        h = h * agent_ok.unsqueeze(-1).to(h.dtype)

        a_pad = ~agent_ok
        empty = a_pad.all(dim=-1)
        a_pad = a_pad.clone()
        a_pad[empty] = False
        q = self.mode_q.expand(b, -1, -1) + h[:, :1, :]
        q = self.decoder(q, h, memory_key_padding_mask=a_pad)
        residual = self.traj_head(q).view(b, self.n_modes, self.t_out, 2)
        cv = constant_velocity(agents, self.t_out, self.dt).unsqueeze(1)
        scale = F.softplus(self.scale_head(q).view(b, self.n_modes, self.t_out, 2)) + 0.1
        return {
            "traj": cv + residual,
            "scale": scale,
            "pi": self.pi_head(q).squeeze(-1),
        }


class AgentCVAE(nn.Module):
    """Plain social CVAE baseline without map or structured intent.

    The posterior reads the ground-truth future only during training.  At
    evaluation it uses deterministic conditional-prior anchors so repeated
    runs produce identical metrics.
    """

    is_generative = True

    def __init__(
        self,
        *,
        t_out: int,
        d_model: int = 128,
        n_modes: int = 6,
        dropout: float = 0.1,
        dt: float = 0.1,
        latent_dim: int = 16,
        n_lstm_layers: int = 2,
        **_ignored,
    ) -> None:
        super().__init__()
        if latent_dim < 2:
            raise ValueError("latent_dim must be at least 2")
        self.t_out = int(t_out)
        self.d_model = int(d_model)
        self.n_modes = int(n_modes)
        self.latent_dim = int(latent_dim)
        self.dt = float(dt)
        self.agent_in = MLP([F_A, d_model, d_model], dropout)
        self.encoder = nn.GRU(
            d_model, d_model, num_layers=n_lstm_layers, batch_first=True,
            dropout=dropout if n_lstm_layers > 1 else 0.0,
        )
        self.social = MLP([2 * d_model, d_model, d_model], dropout)
        self.future_encoder = nn.GRU(3, d_model, batch_first=True)
        self.prior_head = MLP([d_model, d_model, 2 * latent_dim], dropout)
        self.posterior_head = MLP([2 * d_model, d_model, 2 * latent_dim], dropout)
        self.latent_proj = MLP([latent_dim, d_model, d_model], dropout)
        self.decoder = ResidualDecoder(d_model, t_out, n_modes, dropout, dt)
        self.register_buffer(
            "latent_anchors", self._make_anchors(n_modes, latent_dim),
            persistent=False,
        )

    @staticmethod
    def _make_anchors(n_modes: int, latent_dim: int) -> torch.Tensor:
        # Symmetric, deterministic directions; dimensions beyond two receive
        # small phase-shifted values so every latent coordinate can train.
        phase = torch.arange(n_modes, dtype=torch.float32) * (2.0 * torch.pi / n_modes)
        anchors = torch.zeros(n_modes, latent_dim)
        for dim in range(latent_dim):
            angle = phase * (dim // 2 + 1)
            anchors[:, dim] = torch.cos(angle) if dim % 2 == 0 else torch.sin(angle)
        return anchors / anchors.square().mean(dim=-1, keepdim=True).sqrt().clamp_min(1e-6)

    def _encode_scene(self, agents: torch.Tensor) -> torch.Tensor:
        b, n, t, _ = agents.shape
        valid_t = agents[..., IDX_VALID] > 0.5
        agent_ok = valid_t.any(dim=-1)
        x = self.agent_in(agents).reshape(b * n, t, self.d_model)
        x, _ = self.encoder(x)
        h = _last_valid(x, valid_t.reshape(b * n, t)).reshape(b, n, self.d_model)
        h = h * agent_ok.unsqueeze(-1).to(h.dtype)
        ego = h[:, 0]
        weight = agent_ok[:, 1:].to(h.dtype).unsqueeze(-1)
        neigh = (h[:, 1:] * weight).sum(dim=1) / weight.sum(dim=1).clamp_min(1.0)
        return self.social(torch.cat([ego, neigh], dim=-1))

    def _encode_future(self, batch: dict) -> torch.Tensor:
        future = batch["future"]
        valid = batch["future_valid"].unsqueeze(-1)
        _, hidden = self.future_encoder(torch.cat([future, valid], dim=-1))
        return hidden[-1]

    @staticmethod
    def _split_gaussian(params: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = params.chunk(2, dim=-1)
        return mu, logvar.clamp(-8.0, 6.0)

    def forward(
        self, batch: dict, *, use_posterior: bool | None = None,
        stochastic: bool | None = None,
    ) -> dict:
        agents = batch["agents"]
        scene = self._encode_scene(agents)
        prior_mu, prior_logvar = self._split_gaussian(self.prior_head(scene))
        if use_posterior is None:
            use_posterior = self.training and "future" in batch
        if stochastic is None:
            stochastic = bool(self.training and use_posterior)

        posterior_mu = posterior_logvar = None
        if use_posterior:
            if "future" not in batch or "future_valid" not in batch:
                raise ValueError("CVAE posterior requires future and future_valid")
            future_h = self._encode_future(batch)
            posterior_mu, posterior_logvar = self._split_gaussian(
                self.posterior_head(torch.cat([scene, future_h], dim=-1))
            )
            mu, logvar = posterior_mu, posterior_logvar
        else:
            mu, logvar = prior_mu, prior_logvar

        if stochastic:
            eps = torch.randn(
                agents.size(0), self.n_modes, self.latent_dim,
                device=agents.device, dtype=agents.dtype,
            )
        else:
            eps = self.latent_anchors.to(dtype=agents.dtype).unsqueeze(0).expand(
                agents.size(0), -1, -1
            )
        z = mu.unsqueeze(1) + torch.exp(0.5 * logvar).unsqueeze(1) * eps
        candidate_context = scene.unsqueeze(1) + self.latent_proj(z)
        out = self.decoder(candidate_context, agents)
        out.update({"prior_mu": prior_mu, "prior_logvar": prior_logvar})
        if posterior_mu is not None:
            # KL(q(z|x,y) || p(z|x)), retained per dimension for free bits.
            var_ratio = torch.exp(posterior_logvar - prior_logvar)
            mean_term = (posterior_mu - prior_mu).square() * torch.exp(-prior_logvar)
            out["latent_kl_per_dim"] = 0.5 * (
                prior_logvar - posterior_logvar + var_ratio + mean_term - 1.0
            )
            out.update({
                "posterior_mu": posterior_mu,
                "posterior_logvar": posterior_logvar,
            })
        return out
