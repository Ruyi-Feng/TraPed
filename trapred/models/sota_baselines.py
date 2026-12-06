"""LaneGCN and HiVT with input-schema adaptation only.

The network order, interaction blocks and losses follow the published models.
TraPed centerlines are converted at runtime by ``baseline_adapters``; missing
cross-lane topology or semantic attributes are left empty/zero, never inferred.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from trapred.models.baseline_adapters import (
    actor_displacements,
    centerlines_to_lane_segments,
    last_actor_heading,
)


def _apply_norm(norm: nn.GroupNorm, x: torch.Tensor) -> torch.Tensor:
    shape = x.shape
    return norm(x.reshape(-1, shape[-1])).reshape(shape)


class LinearGN(nn.Module):
    def __init__(self, n_in: int, n_out: int, *, act: bool = True) -> None:
        super().__init__()
        self.linear = nn.Linear(n_in, n_out)
        self.norm = nn.GroupNorm(1, n_out)
        self.act = act

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = _apply_norm(self.norm, self.linear(x))
        return F.relu(x) if self.act else x


class LinearRes(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.fc1 = LinearGN(dim, dim)
        self.fc2 = LinearGN(dim, dim, act=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(self.fc2(self.fc1(x)) + x)


class Res1d(nn.Module):
    """Residual 1-D block used by the released LaneGCN ActorNet."""

    def __init__(self, n_in: int, n_out: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(n_in, n_out, 3, stride=stride, padding=1, bias=False)
        self.norm1 = nn.GroupNorm(1, n_out)
        self.conv2 = nn.Conv1d(n_out, n_out, 3, padding=1, bias=False)
        self.norm2 = nn.GroupNorm(1, n_out)
        self.skip = (
            nn.Identity() if n_in == n_out and stride == 1
            else nn.Conv1d(n_in, n_out, 1, stride=stride, bias=False)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = self.skip(x)
        x = F.relu(self.norm1(self.conv1(x)))
        return F.relu(self.norm2(self.conv2(x)) + residual)


class LaneGCNActorNet(nn.Module):
    def __init__(self, d_model: int) -> None:
        super().__init__()
        channels = (32, 64, 128)
        self.groups = nn.ModuleList([
            nn.Sequential(Res1d(3, channels[0]), Res1d(channels[0], channels[0])),
            nn.Sequential(Res1d(channels[0], channels[1], 2), Res1d(channels[1], channels[1])),
            nn.Sequential(Res1d(channels[1], channels[2], 2), Res1d(channels[2], channels[2])),
        ])
        self.lateral = nn.ModuleList([
            nn.Conv1d(channels[0], d_model, 1),
            nn.Conv1d(channels[1], d_model, 1),
            nn.Conv1d(channels[2], d_model, 1),
        ])
        self.output = Res1d(d_model, d_model)

    def forward(self, features: torch.Tensor, actor_valid: torch.Tensor) -> torch.Tensor:
        b, n, _, _ = features.shape
        x = features.reshape(b * n, features.size(2), 3).transpose(1, 2)
        outputs = []
        for group in self.groups:
            x = group(x)
            outputs.append(x)
        x = self.lateral[-1](outputs[-1])
        for index in range(len(outputs) - 2, -1, -1):
            x = F.interpolate(x, size=outputs[index].size(-1), mode="linear", align_corners=False)
            x = x + self.lateral[index](outputs[index])
        x = self.output(x)[:, :, -1].reshape(b, n, -1)
        return x * actor_valid.unsqueeze(-1).to(x.dtype)


def _shift_message(
    feat: torch.Tensor, valid: torch.Tensor, step: int,
    pre: nn.Linear, suc: nn.Linear,
) -> torch.Tensor:
    out = torch.zeros_like(feat)
    if step >= feat.size(2):
        return out
    pre_ok = valid[:, :, step:] & valid[:, :, :-step]
    suc_ok = valid[:, :, :-step] & valid[:, :, step:]
    out[:, :, step:] += pre(feat[:, :, :-step]) * pre_ok.unsqueeze(-1)
    out[:, :, :-step] += suc(feat[:, :, step:]) * suc_ok.unsqueeze(-1)
    return out


class LaneGraphConv(nn.Module):
    """LaneGCN multi-scale predecessor/successor graph convolution."""

    def __init__(self, dim: int, scales: tuple[int, ...]) -> None:
        super().__init__()
        self.scales = scales
        self.center = nn.Linear(dim, dim, bias=False)
        self.pre = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in scales])
        self.suc = nn.ModuleList([nn.Linear(dim, dim, bias=False) for _ in scales])
        # Kept for architectural parity with LaneGCN.  The supplied maps do
        # not define left/right graph edges, so these transforms are dormant.
        self.left = nn.Linear(dim, dim, bias=False)
        self.right = nn.Linear(dim, dim, bias=False)
        self.norm = nn.GroupNorm(1, dim)
        self.out = LinearGN(dim, dim, act=False)

    def forward(self, feat: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        residual = feat
        update = self.center(feat)
        for step, pre, suc in zip(self.scales, self.pre, self.suc):
            update = update + _shift_message(feat, valid, step, pre, suc)
        update = _apply_norm(self.norm, update)
        update = self.out(F.relu(update))
        return F.relu(update + residual) * valid.unsqueeze(-1).to(feat.dtype)


class LaneGCNMapNet(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.center = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), LinearGN(dim, dim, act=False))
        self.segment = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), LinearGN(dim, dim, act=False))
        scales = (1, 2, 4, 8, 16, 32)
        self.layers = nn.ModuleList([
            LaneGraphConv(dim, scales) for _ in range(4)
        ])

    def forward(self, graph: dict[str, torch.Tensor]) -> torch.Tensor:
        feat = F.relu(self.center(graph["centers"]) + self.segment(graph["vectors"]))
        feat = feat * graph["valid"].unsqueeze(-1).to(feat.dtype)
        for layer in self.layers:
            feat = layer(feat, graph["valid"])
        return feat


class LaneGCNAttention(nn.Module):
    """Released LaneGCN distance-gated Att block (sum aggregation, not MHA)."""

    def __init__(self, target_dim: int, context_dim: int) -> None:
        super().__init__()
        self.dist = nn.Sequential(nn.Linear(2, context_dim), nn.ReLU(), LinearGN(context_dim, context_dim))
        self.query = LinearGN(target_dim, context_dim)
        self.context = nn.Sequential(
            LinearGN(3 * context_dim, target_dim),
            nn.Linear(target_dim, target_dim, bias=False),
        )
        self.target = nn.Linear(target_dim, target_dim, bias=False)
        self.norm = nn.GroupNorm(1, target_dim)
        self.out = LinearGN(target_dim, target_dim, act=False)

    def forward(
        self, target: torch.Tensor, target_pos: torch.Tensor, target_valid: torch.Tensor,
        context: torch.Tensor, context_pos: torch.Tensor, context_valid: torch.Tensor,
        radius: float,
    ) -> torch.Tensor:
        residual = target
        relative = target_pos[:, :, None, :] - context_pos[:, None, :, :]
        mask = (
            target_valid[:, :, None] & context_valid[:, None, :]
            & (relative.square().sum(dim=-1) <= radius * radius)
        )
        dist = self.dist(relative)
        query = self.query(target)[:, :, None, :].expand_as(dist)
        ctx = context[:, None, :, :].expand(-1, target.size(1), -1, -1)
        message = self.context(torch.cat([dist, query, ctx], dim=-1))
        message = (message * mask.unsqueeze(-1)).sum(dim=2)
        x = self.target(target) + message
        x = _apply_norm(self.norm, x)
        x = self.out(F.relu(x))
        return F.relu(x + residual) * target_valid.unsqueeze(-1).to(x.dtype)


class LaneGCNPredNet(nn.Module):
    def __init__(self, dim: int, n_modes: int, t_out: int) -> None:
        super().__init__()
        self.n_modes, self.t_out = n_modes, t_out
        self.pred = nn.ModuleList([
            nn.Sequential(LinearRes(dim), nn.Linear(dim, 2 * t_out))
            for _ in range(n_modes)
        ])
        self.dest_dist = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), LinearGN(dim, dim))
        self.dest_actor = LinearGN(2 * dim, dim)
        self.cls = nn.Sequential(LinearRes(dim), nn.Linear(dim, 1))

    def forward(self, actors: torch.Tensor, centers: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        reg = torch.stack([
            head(actors).view(actors.size(0), actors.size(1), self.t_out, 2)
            for head in self.pred
        ], dim=2)
        reg = reg + centers[:, :, None, None, :]
        destination = reg[..., -1, :].detach()
        dist = self.dest_dist(centers[:, :, None, :] - destination)
        actor = actors[:, :, None, :].expand(-1, -1, self.n_modes, -1)
        score_feat = self.dest_actor(torch.cat([dist, actor], dim=-1))
        score = self.cls(score_feat).squeeze(-1)
        return reg, score


class LaneGCNAdapted(nn.Module):
    """LaneGCN with only a centerline-to-lane-graph input adapter."""

    adapted_baseline = True
    native_loss = "lanegcn"

    def __init__(
        self, *, t_out: int, d_model: int = 128, n_modes: int = 6,
        n_map_layers: int = 4, dt: float = 0.1, **_ignored,
    ) -> None:
        super().__init__()
        self.t_out, self.n_modes, self.dt = int(t_out), int(n_modes), float(dt)
        self.actor_net = LaneGCNActorNet(d_model)
        self.map_net = LaneGCNMapNet(d_model)
        self.meta = LinearGN(d_model + 4, d_model)
        self.a2m = nn.ModuleList([LaneGCNAttention(d_model, d_model) for _ in range(2)])
        self.m2m = nn.ModuleList([LaneGraphConv(d_model, (1, 2, 4, 8, 16, 32)) for _ in range(4)])
        self.m2a = nn.ModuleList([LaneGCNAttention(d_model, d_model) for _ in range(2)])
        self.a2a = nn.ModuleList([LaneGCNAttention(d_model, d_model) for _ in range(2)])
        self.pred_net = LaneGCNPredNet(d_model, n_modes, t_out)

    def forward(self, batch: dict) -> dict:
        actor_feats, actor_valid_t, actor_pos = actor_displacements(batch["agents"])
        actor_valid = actor_valid_t.any(dim=-1)
        actors = self.actor_net(actor_feats, actor_valid)
        graph = centerlines_to_lane_segments(batch)
        lanes = self.map_net(graph)
        b, m, s, d = lanes.shape
        lane_valid = graph["valid"].reshape(b, m * s)
        lane_pos = graph["centers"].reshape(b, m * s, 2)
        lanes = lanes.reshape(b, m * s, d)
        meta = torch.cat([
            graph["turn"], graph["control"].unsqueeze(-1),
            graph["intersection"].unsqueeze(-1),
        ], dim=-1).reshape(b, m * s, 4)
        lanes = self.meta(torch.cat([lanes, meta], dim=-1)) * lane_valid.unsqueeze(-1)
        for layer in self.a2m:
            lanes = layer(lanes, lane_pos, lane_valid, actors, actor_pos, actor_valid, 7.0)
        lanes_graph = lanes.reshape(b, m, s, d)
        for layer in self.m2m:
            lanes_graph = layer(lanes_graph, graph["valid"])
        lanes = lanes_graph.reshape(b, m * s, d)
        for layer in self.m2a:
            actors = layer(actors, actor_pos, actor_valid, lanes, lane_pos, lane_valid, 6.0)
        for layer in self.a2a:
            actors = layer(actors, actor_pos, actor_valid, actors, actor_pos, actor_valid, 100.0)
        reg, score = self.pred_net(actors, actor_pos)
        traj = reg[:, 0]
        return {"traj": traj, "pi": score[:, 0], "scale": torch.ones_like(traj)}

    def training_loss(self, out: dict, batch: dict) -> dict:
        traj, score = out["traj"].float(), out["pi"].float()
        future = batch["future"].float()
        valid = batch["future_valid"] > 0.5
        last = (valid.long().cumsum(dim=-1) * valid.long()).argmax(dim=-1)
        rows = torch.arange(traj.size(0), device=traj.device)
        modes = torch.arange(traj.size(1), device=traj.device)
        distance = torch.linalg.vector_norm(traj - future[:, None], dim=-1)
        final = distance[rows[:, None], modes[None], last[:, None]]
        best_dist, winner = final.min(dim=-1)
        best_score = score[rows, winner].unsqueeze(-1)
        margin = best_score - score
        cls_mask = (best_dist < 2.0).unsqueeze(-1) & ((final - best_dist.unsqueeze(-1)) > 0.2)
        cls = F.relu(0.2 - margin)[cls_mask].mean() if cls_mask.any() else score.sum() * 0.0
        selected = traj[rows, winner]
        reg_raw = F.smooth_l1_loss(selected, future, reduction="none").sum(dim=-1)
        reg = (reg_raw * valid).sum() / valid.sum().clamp_min(1)
        loss = cls + reg
        return {"loss": loss, "cls": cls.detach(), "reg": reg.detach()}

    def build_optimizer(self, parameters, train_cfg):
        optimizer = torch.optim.Adam(parameters, lr=train_cfg.lr)
        scheduler = torch.optim.lr_scheduler.MultiStepLR(
            optimizer, milestones=[32], gamma=0.1
        )
        return optimizer, scheduler


class DenseEdgeAttention(nn.Module):
    """Dense equivalent of HiVT's PyG message-passing attention."""

    def __init__(self, dim: int, nhead: int, dropout: float) -> None:
        super().__init__()
        if dim % nhead:
            raise ValueError("embedding dimension must be divisible by heads")
        self.dim, self.nhead, self.head_dim = dim, nhead, dim // nhead
        self.q = nn.Linear(dim, dim)
        self.k_node, self.k_edge = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.v_node, self.v_edge = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.self_proj = nn.Linear(dim, dim)
        self.ih, self.hh = nn.Linear(dim, dim), nn.Linear(dim, dim)
        self.out = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)
        self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
        self.mlp = nn.Sequential(
            nn.Linear(dim, 4 * dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(4 * dim, dim), nn.Dropout(dropout),
        )

    def forward(
        self, target: torch.Tensor, context: torch.Tensor,
        edge: torch.Tensor, mask: torch.Tensor,
    ) -> torch.Tensor:
        x = self.norm1(target)
        b, qn, kn = edge.shape[:3]
        q = self.q(x).view(b, qn, self.nhead, self.head_dim)
        context_node = self.k_node(context)
        context_value = self.v_node(context)
        if context.ndim == 3:
            context_node = context_node[:, None]
            context_value = context_value[:, None]
        k = (context_node + self.k_edge(edge)).view(
            b, qn, kn, self.nhead, self.head_dim
        )
        v = (context_value + self.v_edge(edge)).view(
            b, qn, kn, self.nhead, self.head_dim
        )
        logits = (q[:, :, None] * k).sum(dim=-1) / math.sqrt(self.head_dim)
        logits = logits.masked_fill(~mask.unsqueeze(-1), -1.0e4)
        alpha = torch.softmax(logits, dim=2) * mask.unsqueeze(-1)
        alpha = alpha / alpha.sum(dim=2, keepdim=True).clamp_min(1.0e-8)
        message = (v * self.drop(alpha).unsqueeze(-1)).sum(dim=2).reshape(b, qn, self.dim)
        message = self.out(message)
        gate = torch.sigmoid(self.ih(message) + self.hh(x))
        message = message + gate * (self.self_proj(x) - message)
        target = target + self.drop(message)
        return target + self.mlp(self.norm2(target))


class HiVTLocalEncoder(nn.Module):
    def __init__(
        self, dim: int, nhead: int, dropout: float, n_temporal_layers: int,
        max_t: int = 128, local_radius: float = 50.0,
    ) -> None:
        super().__init__()
        self.dim, self.max_t, self.local_radius = dim, max_t, local_radius
        self.node_embed = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.edge_embed = nn.Sequential(nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.neighbor_motion_embed = nn.Sequential(
            nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        self.neighbor_edge_embed = nn.Sequential(
            nn.Linear(2, dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        self.neighbor_fuse = nn.Sequential(
            nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, dim)
        )
        self.aa = DenseEdgeAttention(dim, nhead, dropout)
        self.bos = nn.Parameter(torch.randn(max_t, dim) * 0.02)
        self.padding = nn.Parameter(torch.randn(max_t, 1, dim) * 0.02)
        self.cls = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.pos = nn.Parameter(torch.randn(max_t + 1, 1, dim) * 0.02)
        temporal_layer = nn.TransformerEncoderLayer(
            dim, nhead, 4 * dim, dropout, activation="relu", norm_first=True,
            batch_first=False,
        )
        self.temporal = nn.TransformerEncoder(
            temporal_layer, max(1, n_temporal_layers), norm=nn.LayerNorm(dim)
        )
        self.lane_embed = nn.Sequential(nn.Linear(4, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.intersection_embed = nn.Embedding(2, dim)
        self.turn_embed = nn.Embedding(3, dim)
        self.control_embed = nn.Embedding(2, dim)
        self.al = DenseEdgeAttention(dim, nhead, dropout)

    def forward(
        self, motion: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor,
        headings: torch.Tensor, lane_graph: dict[str, torch.Tensor],
    ) -> torch.Tensor:
        b, n, t, _ = motion.shape
        if t > self.max_t:
            raise ValueError(f"HiVT history has {t} steps, maximum is {self.max_t}")
        cos, sin = torch.cos(headings), torch.sin(headings)
        rotation = torch.stack([
            torch.stack([cos, -sin], dim=-1),
            torch.stack([sin, cos], dim=-1),
        ], dim=-2)
        motion_time = motion.permute(0, 2, 1, 3)
        center_motion = torch.matmul(
            motion_time.unsqueeze(-2), rotation[:, None]
        ).squeeze(-2)
        x = self.node_embed(center_motion).reshape(b * t, n, self.dim)
        pos_time = positions.permute(0, 2, 1, 3)
        pos = pos_time.reshape(b * t, n, 2)
        ok = valid.permute(0, 2, 1).reshape(b * t, n)
        relative = pos_time[:, :, None, :, :] - pos_time[:, :, :, None, :]
        relative = torch.matmul(
            relative.unsqueeze(-2), rotation[:, None, :, None]
        ).squeeze(-2)
        sender_motion = motion_time[:, :, None].expand(-1, -1, n, -1, -1)
        sender_motion = torch.matmul(
            sender_motion.unsqueeze(-2), rotation[:, None, :, None]
        ).squeeze(-2)
        sender_motion = sender_motion.reshape(b * t, n, n, 2)
        relative = relative.reshape(b * t, n, n, 2)
        context = self.neighbor_fuse(
            self.neighbor_motion_embed(sender_motion)
            + self.neighbor_edge_embed(relative)
        )
        edge = torch.zeros_like(context)
        mask = ok[:, :, None] & ok[:, None, :]
        mask = mask & (relative.square().sum(dim=-1) <= self.local_radius ** 2)
        diagonal = torch.eye(n, dtype=torch.bool, device=x.device).unsqueeze(0)
        mask = mask & ~diagonal
        x = self.aa(x, context, edge, mask)
        x = x.reshape(b, t, n, self.dim).permute(1, 0, 2, 3).reshape(t, b * n, self.dim)
        valid_flat = valid.permute(2, 0, 1).reshape(t, b * n)
        previous = torch.cat([torch.zeros_like(valid_flat[:1]), valid_flat[:-1]], dim=0)
        bos_mask = valid_flat & ~previous
        x = torch.where(bos_mask.unsqueeze(-1), self.bos[:t, None], x)
        x = torch.where(valid_flat.unsqueeze(-1), x, self.padding[:t])
        seq = torch.cat([x, self.cls.expand(-1, b * n, -1)], dim=0) + self.pos[:t + 1]
        causal = torch.triu(torch.full((t + 1, t + 1), float("-inf"), device=x.device), diagonal=1)
        actor = self.temporal(seq, mask=causal)[-1].reshape(b, n, self.dim)

        lane_vec = lane_graph["vectors"].reshape(b, -1, 2)
        lane_pos = lane_graph["centers"].reshape(b, -1, 2)
        lane_ok = lane_graph["valid"].reshape(b, -1)
        actor_pos = positions[:, :, -1]
        relative = lane_pos[:, None, :, :] - actor_pos[:, :, None, :]
        lane_vec = torch.matmul(
            lane_vec[:, None, :, :].unsqueeze(-2), rotation[:, :, None]
        ).squeeze(-2)
        relative = torch.matmul(
            relative.unsqueeze(-2), rotation[:, :, None]
        ).squeeze(-2)
        lane = self.lane_embed(torch.cat([
            lane_vec, relative
        ], dim=-1))
        lane = lane + self.intersection_embed(
            lane_graph["intersection"].long().reshape(b, 1, -1).expand(-1, n, -1)
        )
        lane = lane + self.turn_embed(
            torch.zeros(b, n, lane.size(2), dtype=torch.long, device=lane.device)
        )
        lane = lane + self.control_embed(
            lane_graph["control"].long().reshape(b, 1, -1).expand(-1, n, -1)
        )
        edge = torch.zeros_like(lane)
        mask = valid[:, :, -1, None] & lane_ok[:, None, :]
        mask = mask & (relative.square().sum(dim=-1) <= self.local_radius ** 2)
        return self.al(actor, lane, edge, mask) * valid[:, :, -1, None]


class HiVTGlobalInteractor(nn.Module):
    def __init__(
        self, dim: int, nhead: int, n_modes: int, n_layers: int, dropout: float,
    ) -> None:
        super().__init__()
        self.n_modes, self.dim = n_modes, dim
        self.rel_embed = nn.Sequential(nn.Linear(4, dim), nn.ReLU(), nn.Linear(dim, dim))
        self.layers = nn.ModuleList([
            DenseEdgeAttention(dim, nhead, dropout) for _ in range(max(1, n_layers))
        ])
        self.norm = nn.LayerNorm(dim)
        self.multihead_proj = nn.Linear(dim, n_modes * dim)

    def forward(
        self, local: torch.Tensor, positions: torch.Tensor,
        headings: torch.Tensor, valid: torch.Tensor,
    ) -> torch.Tensor:
        relative = positions[:, None, :, :] - positions[:, :, None, :]
        theta = headings[:, None, :] - headings[:, :, None]
        edge = self.rel_embed(torch.cat([
            relative, torch.cos(theta).unsqueeze(-1), torch.sin(theta).unsqueeze(-1)
        ], dim=-1))
        mask = valid[:, :, None] & valid[:, None, :]
        diagonal = torch.eye(valid.size(1), dtype=torch.bool, device=valid.device)
        mask = mask & ~diagonal.unsqueeze(0)
        x = local
        for layer in self.layers:
            x = layer(x, x, edge, mask)
        x = self.multihead_proj(self.norm(x)).view(
            x.size(0), x.size(1), self.n_modes, self.dim
        )
        return x.permute(0, 2, 1, 3)


class HiVTDecoder(nn.Module):
    """Published HiVT MLPDecoder with Laplace scale and mode score."""

    def __init__(self, dim: int, n_modes: int, t_out: int) -> None:
        super().__init__()
        self.n_modes, self.t_out = n_modes, t_out
        self.aggregate = nn.Sequential(nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.ReLU())
        self.loc = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, 2 * t_out))
        self.scale = nn.Sequential(nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, 2 * t_out))
        self.pi = nn.Sequential(
            nn.Linear(2 * dim, dim), nn.LayerNorm(dim), nn.ReLU(),
            nn.Linear(dim, dim), nn.LayerNorm(dim), nn.ReLU(), nn.Linear(dim, 1),
        )

    def forward(self, local: torch.Tensor, global_embed: torch.Tensor) -> dict:
        local_modes = local[:, None].expand(-1, self.n_modes, -1, -1)
        combined = torch.cat([global_embed, local_modes], dim=-1)
        pi = self.pi(combined).squeeze(-1)
        hidden = self.aggregate(combined)
        loc = self.loc(hidden).view(*hidden.shape[:3], self.t_out, 2)
        scale = F.elu(self.scale(hidden)).view(*hidden.shape[:3], self.t_out, 2) + 1.001
        return {"traj": loc[:, :, 0], "scale": scale[:, :, 0], "pi": pi[:, :, 0]}


class HiVTAdapted(nn.Module):
    """HiVT with its original AA/temporal/AL/global hierarchy and decoder."""

    adapted_baseline = True
    native_loss = "hivt"

    def __init__(
        self, *, t_out: int, d_model: int = 128, nhead: int = 4,
        n_temporal_layers: int = 4, n_social_layers: int = 3,
        n_modes: int = 6, dropout: float = 0.1, dt: float = 0.1,
        **_ignored,
    ) -> None:
        super().__init__()
        self.t_out, self.n_modes, self.dt = int(t_out), int(n_modes), float(dt)
        self.local_encoder = HiVTLocalEncoder(
            d_model, nhead, dropout, n_temporal_layers
        )
        self.global_interactor = HiVTGlobalInteractor(
            d_model, nhead, n_modes, n_social_layers, dropout
        )
        self.decoder = HiVTDecoder(d_model, n_modes, t_out)

    def forward(self, batch: dict) -> dict:
        motion, valid, _ = actor_displacements(batch["agents"])
        positions = batch["agents"][..., :2]
        lane_graph = centerlines_to_lane_segments(batch)
        headings = last_actor_heading(batch["agents"])
        local = self.local_encoder(
            motion[..., :2], positions, valid, headings, lane_graph
        )
        global_embed = self.global_interactor(
            local, positions[:, :, -1], headings, valid[:, :, -1]
        )
        return self.decoder(local, global_embed)

    def training_loss(self, out: dict, batch: dict) -> dict:
        traj, scale, pi = out["traj"].float(), out["scale"].float(), out["pi"].float()
        future = batch["future"].float()
        valid = batch["future_valid"] > 0.5
        distance = torch.linalg.vector_norm(traj - future[:, None], dim=-1)
        total_distance = (distance * valid[:, None]).sum(dim=-1)
        winner = total_distance.argmin(dim=-1)
        rows = torch.arange(traj.size(0), device=traj.device)
        selected, selected_scale = traj[rows, winner], scale[rows, winner].clamp_min(1.0e-3)
        nll = torch.log(2.0 * selected_scale) + (future - selected).abs() / selected_scale
        reg = (nll.sum(dim=-1) * valid).sum() / (2.0 * valid.sum().clamp_min(1))
        valid_steps = valid.sum(dim=-1).clamp_min(1)
        soft_target = torch.softmax(-total_distance / valid_steps[:, None], dim=-1).detach()
        cls = -(soft_target * F.log_softmax(pi, dim=-1)).sum(dim=-1).mean()
        loss = reg + cls
        return {"loss": loss, "reg": reg.detach(), "cls": cls.detach()}

    def build_optimizer(self, parameters, train_cfg):
        del parameters
        no_decay_ids: set[int] = set()
        for module in self.modules():
            if isinstance(module, (nn.LayerNorm, nn.GroupNorm, nn.Embedding)):
                for parameter in module.parameters(recurse=False):
                    no_decay_ids.add(id(parameter))
        decay, no_decay = [], []
        for name, parameter in self.named_parameters():
            if not parameter.requires_grad:
                continue
            if name.endswith("bias") or parameter.ndim < 2 or id(parameter) in no_decay_ids:
                no_decay.append(parameter)
            else:
                decay.append(parameter)
        optimizer = torch.optim.AdamW([
            {"params": decay, "weight_decay": train_cfg.weight_decay},
            {"params": no_decay, "weight_decay": 0.0},
        ], lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=64, eta_min=0.0
        )
        return optimizer, scheduler
