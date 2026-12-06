# Copyright (c) 2023, Zikang Zhou. All rights reserved.
# Adapted for TraPed from QCNet, commit 55cacb418cbbce3753119c1f157360e66993d0d0.
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy at http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.
"""QCNet map/agent encoder and recurrent propose/refine decoder.

The official graph operations are expressed with PyTorch index/scatter ops.
Only the data adapter and focal-agent supervision differ from the AV2 schema.
No proposed-model encoder, CV anchor, scorer or objective is used here.
See docs/QCNET_BASELINE.md for the exact adaptation and provenance.
"""
from __future__ import annotations

import math

import torch
from torch import nn
import torch.nn.functional as F

from trapred.config import QCNetCfg
from trapred.data.map_tokens import SRC_CENTER
from trapred.data.windows import IDX_VALID


def _init(module: nn.Module) -> None:
    if isinstance(module, nn.Linear):
        nn.init.xavier_uniform_(module.weight)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=0.02)
    elif isinstance(module, nn.LayerNorm):
        nn.init.ones_(module.weight)
        nn.init.zeros_(module.bias)
    elif isinstance(module, nn.GRU):
        for name, parameter in module.named_parameters():
            if "weight_ih" in name:
                for gate in parameter.chunk(3, dim=0):
                    nn.init.xavier_uniform_(gate)
            elif "weight_hh" in name:
                for gate in parameter.chunk(3, dim=0):
                    nn.init.orthogonal_(gate)
            elif "bias" in name:
                nn.init.zeros_(parameter)


def _wrap(angle: torch.Tensor) -> torch.Tensor:
    wrapped = (angle + math.pi) % (2 * math.pi) - math.pi
    # A shared canonical value avoids float-rounding flips between +/-pi after
    # rigid transformations of collinear geometry (not a learnable quantity).
    return torch.where(wrapped.abs() > math.pi - 1e-5, -math.pi, wrapped)


def _bearing(vector: torch.Tensor, heading: torch.Tensor) -> torch.Tensor:
    # Geometry is input-only. Avoid atan2(0, 0) gradients and noisy masked poses.
    angle = _wrap(torch.atan2(vector[..., 1], vector[..., 0]) - heading)
    return torch.where(vector.square().sum(-1) > 1e-12, angle, 0.0)


def _rotate(vector: torch.Tensor, angle: torch.Tensor) -> torch.Tensor:
    c, s = angle.cos(), angle.sin()
    return torch.stack([
        vector[..., 0] * c - vector[..., 1] * s,
        vector[..., 0] * s + vector[..., 1] * c,
    ], dim=-1)


class FourierEmbedding(nn.Module):
    """Official per-scalar learnable Fourier embeddings and additive categories."""

    def __init__(self, input_dim: int, dim: int, bands: int) -> None:
        super().__init__()
        self.freqs = nn.Embedding(input_dim, bands) if input_dim else None
        self.mlps = nn.ModuleList([
            nn.Sequential(nn.Linear(2 * bands + 1, dim), nn.LayerNorm(dim),
                          nn.ReLU(), nn.Linear(dim, dim))
            for _ in range(input_dim)
        ])
        self.to_out = nn.Sequential(nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim))

    def forward(self, inputs=None, categories=()) -> torch.Tensor:
        encoded = None
        if inputs is not None:
            for index, mlp in enumerate(self.mlps):
                raw = inputs[..., index:index + 1].float()
                phase = raw * self.freqs.weight[index].float() * (2 * math.pi)
                value = mlp(torch.cat([phase.cos(), phase.sin(), raw], dim=-1))
                encoded = value if encoded is None else encoded + value
        for category in categories:
            encoded = category if encoded is None else encoded + category
        if encoded is None:
            raise ValueError("FourierEmbedding requires continuous or categorical inputs")
        return self.to_out(encoded)


class AttentionLayer(nn.Module):
    """QCNet's gated relative attention with native PyTorch sparse aggregation."""

    def __init__(self, dim, heads, head_dim, dropout, *, bipartite, positional=True):
        super().__init__()
        self.heads, self.head_dim = heads, head_dim
        width = heads * head_dim
        self.positional = positional
        self.to_q = nn.Linear(dim, width)
        self.to_k = nn.Linear(dim, width, bias=False)
        self.to_v = nn.Linear(dim, width)
        if positional:
            self.to_k_r = nn.Linear(dim, width, bias=False)
            self.to_v_r = nn.Linear(dim, width)
            self.r_norm = nn.LayerNorm(dim)
        self.to_s = nn.Linear(dim, width)
        self.to_g = nn.Linear(width + dim, width)
        self.to_out = nn.Linear(width, dim)
        self.src_norm = nn.LayerNorm(dim)
        self.dst_norm = nn.LayerNorm(dim) if bipartite else self.src_norm
        self.attn_postnorm = nn.LayerNorm(dim)
        self.ff_prenorm = nn.LayerNorm(dim)
        self.ff_postnorm = nn.LayerNorm(dim)
        self.ff_mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(4 * dim, dim)
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, source, target, edges, relative=None):
        src, dst = edges
        x_src, x_dst = self.src_norm(source), self.dst_norm(target)
        q = self.to_q(x_dst).view(-1, self.heads, self.head_dim)
        k = self.to_k(x_src).view(-1, self.heads, self.head_dim)[src]
        v = self.to_v(x_src).view(-1, self.heads, self.head_dim)[src]
        if self.positional:
            if relative is None:
                raise ValueError("positional attention requires relative features")
            r = self.r_norm(relative)
            k = k + self.to_k_r(r).view(-1, self.heads, self.head_dim)
            v = v + self.to_v_r(r).view(-1, self.heads, self.head_dim)
        logits = (q[dst].float() * k.float()).sum(-1) / math.sqrt(self.head_dim)
        index = dst[:, None].expand(-1, self.heads)
        maximum = logits.new_full((len(target), self.heads), -float("inf"))
        maximum.scatter_reduce_(0, index, logits.detach(), reduce="amax", include_self=True)
        weights = (logits - maximum[dst]).exp()
        denom = weights.new_zeros((len(target), self.heads)).scatter_add(0, index, weights)
        weights = self.drop(weights / denom[dst].clamp_min(1e-12))
        message = v.float() * weights[..., None]
        aggregate = message.new_zeros((len(target), self.heads, self.head_dim))
        aggregate = aggregate.index_add(0, dst, message).flatten(1)
        gate = torch.sigmoid(self.to_g(torch.cat([aggregate, x_dst], dim=-1)))
        aggregate = aggregate + gate * (self.to_s(x_dst) - aggregate)
        x = target + self.attn_postnorm(self.to_out(aggregate))
        return x + self.ff_postnorm(self.ff_mlp(self.ff_prenorm(x)))


@torch.no_grad()
def _edges(src_pos, src_head, src_valid, dst_pos, dst_head, dst_valid,
           *, radius=None, allowed=None):
    """Build source->target graph within each batch, never across scenes."""
    relative = src_pos[:, None] - dst_pos[:, :, None]
    mask = dst_valid[:, :, None] & src_valid[:, None]
    if radius is not None:
        mask = mask & (relative.square().sum(-1) < radius ** 2)
    if allowed is not None:
        mask = mask & allowed
    group, target, source = mask.nonzero(as_tuple=True)
    vector = relative[group, target, source]
    features = torch.stack([
        torch.linalg.vector_norm(vector, dim=-1),
        _bearing(vector, dst_head[group, target]),
        _wrap(src_head[group, source] - dst_head[group, target]),
    ], dim=-1)
    edge_index = torch.stack([
        group * src_pos.size(1) + source,
        group * dst_pos.size(1) + target,
    ])
    return edge_index, features


@torch.no_grad()
def adapt_scene(batch: dict, dt: float) -> dict:
    agents = batch["agents"].float()
    b, n, t, _ = agents.shape
    observed = agents[..., IDX_VALID] > 0.5
    # QCNet's released dataset uses vector validity (both t and t-1 observed).
    valid = torch.zeros_like(observed)
    valid[..., 1:] = observed[..., 1:] & observed[..., :-1]
    pos = torch.where(observed[..., None], agents[..., :2], 0.0)
    heading = torch.atan2(agents[..., 8], agents[..., 9])
    heading = torch.where(observed, heading, 0.0)
    motion = torch.zeros_like(pos)
    motion[..., 1:, :] = (pos[..., 1:, :] - pos[..., :-1, :]) * valid[..., 1:, None]
    velocity = torch.where(observed[..., None], agents[..., 2:4], 0.0)
    # Shared cache has no reliable AV2 semantic type. Use official UNKNOWN=9.
    agent_features = torch.stack([
        torch.linalg.vector_norm(motion, dim=-1), _bearing(motion, heading),
        torch.linalg.vector_norm(velocity, dim=-1), _bearing(velocity, heading),
    ], dim=-1)
    points = batch["map_pts"][..., :2].float()
    m, p = points.shape[1:3]
    vectors = points[..., 1:, :] - points[..., :-1, :]
    map_valid = (batch["map_valid"] > 0.5) & (batch["map_src"] == SRC_CENTER)
    point_valid = map_valid[..., None] & (vectors.square().sum(-1) > 1e-8)
    map_valid = map_valid & point_valid.any(-1)
    polygon_pos = points[:, :, 0]
    polygon_head = torch.atan2(vectors[:, :, 0, 1], vectors[:, :, 0, 0])
    return {
        "batch_size": b, "num_agents": n, "history": t, "num_polygons": m,
        "pos": pos, "heading": heading, "valid": valid,
        "agent_features": agent_features,
        "polygon_pos": polygon_pos, "polygon_head": polygon_head,
        "polygon_valid": map_valid, "point_pos": points[..., :-1, :],
        "point_head": torch.atan2(vectors[..., 1], vectors[..., 0]),
        "point_length": torch.linalg.vector_norm(vectors, dim=-1, keepdim=True),
        "point_valid": point_valid,
    }


class QCNetMapEncoder(nn.Module):
    def __init__(self, dim, heads, dropout, layers, cfg):
        super().__init__()
        bands, hd = cfg.num_freq_bands, cfg.head_dim
        self.radius = cfg.pl2pl_radius
        self.type_pt = nn.Embedding(17, dim)
        self.side_pt = nn.Embedding(3, dim)
        self.type_pl = nn.Embedding(4, dim)
        self.intersection = nn.Embedding(3, dim)
        self.edge_type = nn.Embedding(5, dim)
        self.x_pt = FourierEmbedding(1, dim, bands)
        self.x_pl = FourierEmbedding(0, dim, bands)
        self.r_pt = FourierEmbedding(3, dim, bands)
        self.r_pl = FourierEmbedding(3, dim, bands)
        self.pt2pl = nn.ModuleList([
            AttentionLayer(dim, heads, hd, dropout, bipartite=True) for _ in range(layers)
        ])
        self.pl2pl = nn.ModuleList([
            AttentionLayer(dim, heads, hd, dropout, bipartite=False) for _ in range(layers)
        ])

    def forward(self, scene):
        b, m = scene["batch_size"], scene["num_polygons"]
        length = scene["point_length"].reshape(-1, 1)
        pt_ids = torch.full((len(length),), 16, device=length.device, dtype=torch.long)
        x_pt = self.x_pt(length, [self.type_pt(pt_ids), self.side_pt(pt_ids * 0 + 2)])
        pl_ids = pt_ids.new_zeros(b * m)
        x_pl = self.x_pl(categories=[self.type_pl(pl_ids), self.intersection(pl_ids + 2)])
        s = scene["point_pos"].size(2)
        edges_pt, rel_pt = _edges(
            scene["point_pos"].reshape(b * m, s, 2),
            scene["point_head"].reshape(b * m, s),
            scene["point_valid"].reshape(b * m, s),
            scene["polygon_pos"].reshape(b * m, 1, 2),
            scene["polygon_head"].reshape(b * m, 1),
            scene["polygon_valid"].reshape(b * m, 1),
        )
        edges_pl, rel_pl = _edges(
            scene["polygon_pos"], scene["polygon_head"], scene["polygon_valid"],
            scene["polygon_pos"], scene["polygon_head"], scene["polygon_valid"],
            radius=self.radius,
            allowed=~torch.eye(m, device=length.device, dtype=torch.bool),
        )
        r_pt = self.r_pt(rel_pt)
        edge_type = self.edge_type(pl_ids.new_zeros(edges_pl.size(1)))
        r_pl = self.r_pl(rel_pl, [edge_type])
        for pt_layer, pl_layer in zip(self.pt2pl, self.pl2pl):
            x_pl = pt_layer(x_pt, x_pl, edges_pt, r_pt)
            x_pl = pl_layer(x_pl, x_pl, edges_pl, r_pl)
        return x_pl.reshape(b, m, -1)


class QCNetAgentEncoder(nn.Module):
    def __init__(self, dim, heads, dropout, layers, cfg):
        super().__init__()
        self.cfg = cfg
        self.dim = dim
        bands, hd = cfg.num_freq_bands, cfg.head_dim
        self.type_a = nn.Embedding(10, dim)
        self.x_a = FourierEmbedding(4, dim, bands)
        self.r_t = FourierEmbedding(4, dim, bands)
        self.r_pl = FourierEmbedding(3, dim, bands)
        self.r_a = FourierEmbedding(3, dim, bands)
        self.temporal = nn.ModuleList([
            AttentionLayer(dim, heads, hd, dropout, bipartite=False) for _ in range(layers)
        ])
        self.map_attn = nn.ModuleList([
            AttentionLayer(dim, heads, hd, dropout, bipartite=True) for _ in range(layers)
        ])
        self.social = nn.ModuleList([
            AttentionLayer(dim, heads, hd, dropout, bipartite=False) for _ in range(layers)
        ])

    def forward(self, scene, x_pl):
        b, n, t = scene["batch_size"], scene["num_agents"], scene["history"]
        pos, heading, valid = scene["pos"], scene["heading"], scene["valid"]
        features = scene["agent_features"].reshape(-1, 4)
        ids = torch.full((len(features),), 9, dtype=torch.long, device=pos.device)
        x = self.x_a(features, [self.type_a(ids)]).reshape(b, n, t, -1)
        times = torch.arange(t, device=pos.device)
        delta = times[None, :] - times[:, None]  # source time - target time
        causal = (delta < 0) & (delta >= -self.cfg.time_span)
        edges_t, rel_t = _edges(
            pos.reshape(b * n, t, 2), heading.reshape(b * n, t), valid.reshape(b * n, t),
            pos.reshape(b * n, t, 2), heading.reshape(b * n, t), valid.reshape(b * n, t),
            allowed=causal,
        )
        time_delta = (edges_t[0] % t - edges_t[1] % t).float()
        r_t = self.r_t(torch.cat([rel_t, time_delta[:, None]], dim=-1))
        # Spatial nodes are flattened as (scene, time, actor), preserving groups.
        spatial_pos = pos.transpose(1, 2).reshape(b * t, n, 2)
        spatial_head = heading.transpose(1, 2).reshape(b * t, n)
        spatial_valid = valid.transpose(1, 2).reshape(b * t, n)
        pl_pos = scene["polygon_pos"].repeat_interleave(t, dim=0)
        pl_head = scene["polygon_head"].repeat_interleave(t, dim=0)
        pl_valid = scene["polygon_valid"].repeat_interleave(t, dim=0)
        edges_pl, rel_pl = _edges(
            pl_pos, pl_head, pl_valid, spatial_pos, spatial_head, spatial_valid,
            radius=self.cfg.pl2a_radius,
        )
        edges_a, rel_a = _edges(
            spatial_pos, spatial_head, spatial_valid,
            spatial_pos, spatial_head, spatial_valid,
            radius=self.cfg.a2a_radius,
            allowed=~torch.eye(n, device=pos.device, dtype=torch.bool),
        )
        r_pl, r_a = self.r_pl(rel_pl), self.r_a(rel_a)
        map_context = x_pl.repeat_interleave(t, dim=0).reshape(-1, self.dim)
        for temporal, map_attn, social in zip(self.temporal, self.map_attn, self.social):
            x = temporal(x.reshape(-1, self.dim), x.reshape(-1, self.dim), edges_t, r_t)
            x = x.reshape(b, n, t, -1).transpose(1, 2).reshape(-1, self.dim)
            x = map_attn(map_context, x, edges_pl, r_pl)
            x = social(x, x, edges_a, r_a)
            x = x.reshape(b, t, n, -1).transpose(1, 2)
        return x


def _mlp(dim, output):
    return nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, output))


class QCNetDecoder(nn.Module):
    def __init__(self, dim, heads, dropout, layers, modes, future, cfg):
        super().__init__()
        if cfg.num_recurrent_steps < 1 or future % cfg.num_recurrent_steps:
            raise ValueError("QCNet future steps must be divisible by num_recurrent_steps")
        self.dim, self.modes, self.future, self.cfg = dim, modes, future, cfg
        hd, bands = cfg.head_dim, cfg.num_freq_bands
        self.mode_emb = nn.Embedding(modes, dim)
        self.r_t = FourierEmbedding(4, dim, bands)
        self.r_pl = FourierEmbedding(3, dim, bands)
        self.r_a = FourierEmbedding(3, dim, bands)
        self.y_emb = FourierEmbedding(2, dim, bands)
        self.traj_emb = nn.GRU(dim, dim, batch_first=True)
        self.traj_emb_h0 = nn.Parameter(torch.zeros(1, 1, dim))
        self.propose = nn.ModuleList([
            nn.ModuleList([AttentionLayer(dim, heads, hd, dropout, bipartite=True)
                           for _ in range(3)]) for _ in range(layers)
        ])
        self.refine = nn.ModuleList([
            nn.ModuleList([AttentionLayer(dim, heads, hd, dropout, bipartite=True)
                           for _ in range(3)]) for _ in range(layers)
        ])
        self.m2m_propose = AttentionLayer(dim, heads, hd, dropout, bipartite=False, positional=False)
        self.m2m_refine = AttentionLayer(dim, heads, hd, dropout, bipartite=False, positional=False)
        self.propose_loc = _mlp(dim, 2 * future // cfg.num_recurrent_steps)
        self.propose_scale = _mlp(dim, 2 * future // cfg.num_recurrent_steps)
        self.refine_loc = _mlp(dim, 2 * future)
        self.refine_scale = _mlp(dim, 2 * future)
        self.to_pi = _mlp(dim, 1)

    def forward(self, scene, x_a, x_pl):
        b, n, t, dim = x_a.shape
        k = self.modes
        pos, head, valid = scene["pos"], scene["heading"], scene["valid"]
        target_pos = pos[:, :1, -1].expand(-1, k, -1)
        target_head = head[:, :1, -1].expand(-1, k)
        target_valid = torch.ones(b, k, device=pos.device, dtype=torch.bool)
        history_valid = valid[:, 0].clone()
        history_valid[:, :max(0, t - self.cfg.num_t2m_steps)] = False
        edges_t, rel_t = _edges(
            pos[:, 0], head[:, 0], history_valid,
            target_pos, target_head, target_valid,
        )
        delta_t = (edges_t[0] % t - t + 1).float()
        r_t = self.r_t(torch.cat([rel_t, delta_t[:, None]], dim=-1))
        edges_pl, rel_pl = _edges(
            scene["polygon_pos"], scene["polygon_head"], scene["polygon_valid"],
            target_pos, target_head, target_valid, radius=self.cfg.pl2m_radius,
        )
        neighbor_valid = valid[:, :, -1].clone()
        neighbor_valid[:, 0] = False
        edges_a, rel_a = _edges(
            pos[:, :, -1], head[:, :, -1], neighbor_valid,
            target_pos, target_head, target_valid, radius=self.cfg.a2m_radius,
        )
        r_pl, r_a = self.r_pl(rel_pl), self.r_a(rel_a)
        identity_pos = target_pos.new_zeros(b, k, 2)
        edges_m, _ = _edges(
            identity_pos, target_head, target_valid,
            identity_pos, target_head, target_valid,
        )
        contexts = (x_a[:, 0].reshape(-1, dim), x_pl.reshape(-1, dim),
                    x_a[:, :, -1].reshape(-1, dim))
        relations = ((edges_t, r_t), (edges_pl, r_pl), (edges_a, r_a))

        def attend(m, layers):
            for layer in layers:
                for attention, context, (edges, relative) in zip(layer, contexts, relations):
                    m = attention(context, m, edges, relative)
            return m

        m = self.mode_emb.weight[None].expand(b, -1, -1).reshape(b * k, dim)
        locations, scales = [], []
        for _ in range(self.cfg.num_recurrent_steps):
            m = attend(m, self.propose)
            m = self.m2m_propose(m, m, edges_m)
            locations.append(self.propose_loc(m))
            scales.append(self.propose_scale(m))
        proposal = torch.cat(locations, dim=-1).reshape(b, k, self.future, 2).cumsum(-2)
        proposal_scale = (
            F.elu(torch.cat(scales, dim=-1).float()).reshape(b, k, self.future, 2) + 1.0
        ).cumsum(-2) + 0.1
        trajectory_features = self.y_emb(proposal.detach()).reshape(b * k, self.future, dim)
        m = self.traj_emb(
            trajectory_features, self.traj_emb_h0.expand(1, b * k, -1).contiguous()
        )[1][0]
        m = attend(m, self.refine)
        m = self.m2m_refine(m, m, edges_m)
        refined = self.refine_loc(m).reshape(b, k, self.future, 2) + proposal.detach()
        refined_scale = F.elu(self.refine_scale(m).float()).reshape(b, k, self.future, 2) + 1.1
        pi = self.to_pi(m).reshape(b, k)
        return {
            "loc_propose_pos": proposal, "scale_propose_pos": proposal_scale,
            "loc_refine_pos": refined, "scale_refine_pos": refined_scale, "pi": pi,
        }


class QCNetAdapted(nn.Module):
    """Full QCNet with the shared focal-agent/centerline data adapter."""

    adapted_baseline = True
    native_loss = "qcnet"

    def __init__(self, *, t_out, d_model=128, nhead=8, n_modes=6,
                 n_social_layers=2, n_map_layers=1, n_decoder_layers=2,
                 dropout=0.1, dt=0.1, qcnet_config=None, **_ignored):
        super().__init__()
        cfg = QCNetCfg(**(qcnet_config or {}))
        if min(nhead, d_model, n_modes, n_social_layers, n_map_layers, n_decoder_layers) < 1:
            raise ValueError("QCNet dimensions, mode count and layer counts must be positive")
        if min(cfg.time_span, cfg.num_t2m_steps, cfg.num_freq_bands, cfg.head_dim) < 1:
            raise ValueError("QCNet temporal span, frequency bands and head width must be positive")
        self.t_out, self.n_modes, self.dt = t_out, n_modes, dt
        self.map_encoder = QCNetMapEncoder(d_model, nhead, dropout, n_map_layers, cfg)
        self.agent_encoder = QCNetAgentEncoder(d_model, nhead, dropout, n_social_layers, cfg)
        self.decoder = QCNetDecoder(d_model, nhead, dropout, n_decoder_layers, n_modes, t_out, cfg)
        self.apply(_init)

    def forward(self, batch):
        scene = adapt_scene(batch, self.dt)
        map_features = self.map_encoder(scene)
        agent_features = self.agent_encoder(scene, map_features)
        out = self.decoder(scene, agent_features, map_features)
        heading = scene["heading"][:, 0, -1]
        origin = scene["pos"][:, 0, -1]
        out["traj"] = _rotate(out["loc_refine_pos"], heading[:, None, None]) + origin[:, None, None]
        out["scale"] = out["scale_refine_pos"]
        out["target_origin"], out["target_heading"] = origin, heading
        return out

    def training_loss(self, out, batch):
        target = _rotate(
            batch["future"].float() - out["target_origin"][:, None],
            -out["target_heading"][:, None],
        )
        valid = (batch["future_valid"] > 0.5).float()
        proposal, refined = out["loc_propose_pos"].float(), out["loc_refine_pos"].float()
        distance = torch.linalg.vector_norm(proposal - target[:, None], dim=-1)
        winner = (distance * valid[:, None]).sum(-1).argmin(-1)
        rows = torch.arange(len(target), device=target.device)

        def nll(location, scale, truth):
            scale = scale.float().clamp_min(1e-6)
            return ((2 * scale).log() + (location.float() - truth).abs() / scale).sum(-1)

        def regression(location, scale):
            errors = nll(location[rows, winner], scale[rows, winner], target)
            return ((errors * valid).sum(0) / valid.sum(0).clamp_min(1)).mean()

        reg_proposal = regression(proposal, out["scale_propose_pos"])
        reg_refine = regression(refined, out["scale_refine_pos"])
        endpoint_nll = nll(
            refined[:, :, -1].detach(), out["scale_refine_pos"][:, :, -1].detach(),
            target[:, None, -1],
        )
        endpoint_mask = valid[:, -1]
        cls = -torch.logsumexp(F.log_softmax(out["pi"].float(), -1) - endpoint_nll, -1)
        cls = (cls * endpoint_mask).sum() / endpoint_mask.sum().clamp_min(1)
        return {"loss": reg_proposal + reg_refine + cls,
                "reg_propose": reg_proposal.detach(), "reg_refine": reg_refine.detach(),
                "cls": cls.detach()}

    def build_optimizer(self, parameters, train_cfg):
        selected = {id(parameter) for parameter in parameters}
        decay, no_decay = [], []
        for module in self.modules():
            for name, parameter in module.named_parameters(recurse=False):
                if id(parameter) not in selected:
                    continue
                selected.remove(id(parameter))
                if "weight" in name and isinstance(module, (nn.Linear, nn.GRU)):
                    decay.append(parameter)
                else:
                    no_decay.append(parameter)
        if selected:
            raise RuntimeError("QCNet optimizer has unassigned parameters")
        optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": train_cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=train_cfg.lr)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=train_cfg.epochs)
        return optimizer, scheduler
