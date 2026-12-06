"""Two-mode RRB without MPC, following Bahari et al. (TR-C, 2021).

The paper, rather than the upstream experimental training script, defines the
objective and schedule. See docs/RRB_BASELINE.md for data adaptations and the
differences between the paper and https://github.com/vita-epfl/RRB.
Architecture and covariance fusion adapted from that BSD-2-Clause source.
Copyright (c) 2021, VITA lab at EPFL. See licenses/RRB-LICENSE.
"""
from __future__ import annotations

import math

import torch
from torch import nn

from trapred.data.map_tokens import SRC_CENTER
from trapred.data.windows import IDX_VALID


def _encoder(input_dim: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(input_dim, 32), nn.ReLU(), nn.Linear(32, 32), nn.ReLU(),
        nn.Dropout(0.2), nn.Linear(32, 64),
    )


@torch.no_grad()
def knowledge_trajectories(batch: dict, t_out: int, dt: float) -> dict:
    """Constant-speed travel on the two best matching ordered centerlines.

    No future coordinates participate in matching. A single available line is
    repeated. Missing maps fall back to CV, and finite lines stop at their end.
    No successor, lane-change, style or extra candidate is synthesized.
    """
    agents = batch["agents"].float()
    b = len(agents)
    ego = agents[:, 0, :, :2]
    origin = ego[:, -1]
    velocity = (ego[:, -1] - ego[:, -2]) / dt
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    time = torch.arange(1, t_out + 1, device=agents.device) * dt
    cv = origin[:, None] + velocity[:, None] * time[None, :, None]
    lines = batch["map_pts"][..., :2].float()
    # Polygon-derived lines may have either stored direction. Ego +x is forward.
    reverse = lines[:, :, -1, 0] < lines[:, :, 0, 0]
    lines = torch.where(reverse[:, :, None, None], lines.flip(2), lines)
    start, delta = lines[:, :, :-1], lines[:, :, 1:] - lines[:, :, :-1]
    lengths = torch.linalg.vector_norm(delta, dim=-1)
    valid_line = ((batch["map_valid"] > 0.5)
                  & (batch["map_src"] == SRC_CENTER) & (lengths.sum(-1) > 1e-4))
    valid_segment = (lengths > 1e-5) & valid_line[:, :, None]

    valid_history = agents[:, 0, :, IDX_VALID] > 0.5
    first_index = valid_history.long().argmax(-1)
    first = ego[torch.arange(b, device=ego.device), first_index]
    probes = torch.stack([first, origin, cv[:, 0], cv[:, -1]], dim=1)
    relative = probes[:, None, :, None] - start[:, :, None]
    fraction = ((relative * delta[:, :, None]).sum(-1)
                / lengths.square()[:, :, None].clamp_min(1e-8)).clamp(0, 1)
    projection = start[:, :, None] + fraction[..., None] * delta[:, :, None]
    distance = torch.linalg.vector_norm(probes[:, None, :, None] - projection, dim=-1)
    distance = distance.masked_fill(~valid_segment[:, :, None], float("inf"))
    nearest = distance.amin(-1)
    score = 2 * (nearest[..., 0] + nearest[..., 1]) + nearest[..., 2] + nearest[..., 3]
    # Stable order also defines the deterministic first mode used for top-1.
    order = score.argsort(dim=-1, stable=True)
    selected = order[:, :2]
    if selected.size(1) == 1:
        selected = selected.expand(-1, 2)
    selected_valid = valid_line.gather(1, selected)
    selected = torch.where(selected_valid, selected, selected[:, :1])
    rows = torch.arange(b, device=agents.device)[:, None]
    chosen = lines[rows, selected]
    seg_length = lengths[rows, selected]
    cumulative = torch.cat([seg_length.new_zeros(b, 2, 1), seg_length.cumsum(-1)], -1)
    nearest_segment = distance[:, :, 1].argmin(-1).gather(1, selected)
    origin_fraction = fraction[:, :, 1].gather(
        1, selected[:, :, None].expand(-1, -1, fraction.size(-1))
    ).gather(2, nearest_segment[:, :, None]).squeeze(-1)
    s0 = cumulative.gather(2, nearest_segment[:, :, None]).squeeze(-1)
    s0 = s0 + origin_fraction * seg_length.gather(2, nearest_segment[:, :, None]).squeeze(-1)
    desired = s0[:, :, None] + speed[:, None, None] * time[None, None]
    total = cumulative[:, :, -1:]
    covered = desired <= total + 1e-5
    travel = desired.minimum(total)
    index = torch.searchsorted(cumulative.contiguous(), travel.contiguous(), right=True) - 1
    index = index.clamp(0, chosen.size(2) - 2)
    p0 = chosen.gather(2, index[..., None].expand(-1, -1, -1, 2))
    p1 = chosen.gather(2, (index + 1)[..., None].expand(-1, -1, -1, 2))
    local = (travel - cumulative.gather(2, index)) / seg_length.gather(2, index).clamp_min(1e-8)
    trajectory = p0 + local[..., None] * (p1 - p0)
    has_map = valid_line.any(-1)
    trajectory = torch.where(has_map[:, None, None, None], trajectory, cv[:, None])
    return {"traj": trajectory, "map_available": has_map,
            "map_covered": covered & has_map[:, None, None], "line_index": selected}


def correlated_gaussian_nll(mean, std, rho, target):
    """Bivariate Gaussian NLL with numerical guards, in metric coordinates."""
    std = std.float().clamp(0.01, 100.0)
    rho = rho.float().clamp(-0.99, 0.99)
    normalized = (target.float() - mean.float()) / std
    z = normalized.square().sum(-1) - 2 * rho * normalized[..., 0] * normalized[..., 1]
    complement = (1 - rho.square()).clamp_min(1e-5)
    return (math.log(2 * math.pi) + std.log().sum(-1)
            + 0.5 * complement.log() + z / (2 * complement))


class RealisticResidualBlock(nn.Module):
    """Paper RRB_M with exactly two reference trajectories and no MPC."""

    def __init__(self, *, t_out: int, dt: float = 0.1, n_obs: int = 80,
                 site_names: list[str] | None = None,
                 residual_bounds: list[float] | None = None) -> None:
        super().__init__()
        if n_obs < 3 or t_out < 1 or dt <= 0:
            raise ValueError("RRB requires >=3 history steps and a positive horizon/dt")
        self.t_out, self.n_obs, self.dt, self.n_modes = int(t_out), int(n_obs), float(dt), 2
        self.site_names = list(site_names or ["default"])
        bounds = residual_bounds or [1.8] * len(self.site_names)
        if len(bounds) != len(self.site_names) or any(c <= 0 for c in bounds):
            raise ValueError("RRB needs one positive measured residual bound per site")
        self.register_buffer("residual_bounds", torch.tensor(bounds, dtype=torch.float32))
        self.register_buffer("kd_covariance", torch.eye(2).repeat(t_out, 1, 1))
        self.register_buffer("statistics_fitted", torch.tensor(False))
        self.history_encoder = _encoder(2 * (n_obs - 1))
        self.interaction_encoder = _encoder(2 * 3 * 3)
        self.kd_encoder = nn.Sequential(nn.Linear(t_out * 2, 32), nn.ReLU(),
                                        nn.Linear(32, 64), nn.ReLU())
        self.decoder = nn.Sequential(
            nn.Linear(64 + 64 + 2 * 64, 256), nn.ReLU(),
            nn.Linear(256, 128), nn.ReLU(), nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
        )
        self.mean_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(),
                                        nn.Linear(64, 2 * t_out * 2), nn.Tanh())
        # std_x, std_y, rho_xy, four KD/adapted cross correlations.
        self.uncertainty_head = nn.Sequential(nn.Linear(128, 64), nn.ReLU(),
                                              nn.Linear(64, 2 * t_out * 7))

    def encode_inputs(self, batch):
        agents = batch["agents"].float()
        if agents.size(2) != self.n_obs:
            raise ValueError(f"RRB expects {self.n_obs} history steps, got {agents.size(2)}")
        xy, valid = agents[..., :2], agents[..., IDX_VALID] > 0.5
        velocity = (xy[:, 0, 1:] - xy[:, 0, :-1]) / self.dt
        velocity = velocity * (valid[:, 0, 1:] & valid[:, 0, :-1])[..., None]
        history = self.history_encoder(velocity.flatten(1))
        last = xy[:, 1:, -1]
        eligible = valid[:, 1:, -3:].all(-1) & (last[..., 0] >= xy[:, :1, -1, 0])
        distance = (last - xy[:, :1, -1]).square().sum(-1).masked_fill(~eligible, float("inf"))
        count = min(3, last.size(1))
        indices = distance.argsort(dim=-1, stable=True)[:, :count]
        relative = xy[:, :1, -1:, :] - xy[:, 1:, -3:, :]
        relative = relative.gather(1, indices[:, :, None, None].expand(-1, -1, 3, 2))
        selected_valid = eligible.gather(1, indices)
        relative = relative * selected_valid[:, :, None, None]
        padded = agents.new_zeros(len(agents), 3, 3, 2)
        padded[:, :count] = relative
        # Upstream flattens time, neighbor, coordinate in that order.
        interaction = self.interaction_encoder(padded.transpose(1, 2).flatten(1))
        return history, interaction

    def forward(self, batch):
        history, interaction = self.encode_inputs(batch)
        kd = knowledge_trajectories(batch, self.t_out, self.dt)
        anchor = kd["traj"]
        embedded = self.kd_encoder(anchor.flatten(2)).flatten(1)
        feature = self.decoder(torch.cat([history, interaction, embedded], -1))
        unit_residual = self.mean_head(feature).view(-1, 2, self.t_out, 2)
        site = batch.get("site_index")
        if site is None:
            if len(self.site_names) != 1:
                raise ValueError("multi-site RRB needs site_index from SceneDataset")
            site = torch.zeros(len(anchor), device=anchor.device, dtype=torch.long)
        bound = self.residual_bounds[site.long()].view(-1, 1, 1, 1)
        residual = unit_residual * bound
        parameters = self.uncertainty_head(feature).view(-1, 2, self.t_out, 7).float()
        std = parameters[..., :2].clamp(-7, 7).exp()
        correlation = parameters[..., 2:].tanh() * 0.99
        kd_cov = self.kd_covariance.float()
        kd_var = kd_cov.diagonal(dim1=-2, dim2=-1).clamp_min(1e-4)
        kd_std = kd_var.sqrt()
        cross = correlation[..., 1:].view(-1, 2, self.t_out, 2, 2)
        cross = cross * std[..., :, None] * kd_std[None, None, :, None, :]
        diagonal_cross = cross.diagonal(dim1=-2, dim2=-1)
        denominator = (kd_var + std.square() - 2 * diagonal_cross).clamp_min(1e-6)
        # Author implementation bounds the Eq. 5 IVW gate with tanh.
        weight = 0.5 + 0.5 * ((kd_var - diagonal_cross) / denominator).tanh()
        other = 1 - weight
        variance = (weight.square() * std.square() + other.square() * kd_var
                    + 2 * weight * other * diagonal_cross).clamp_min(1e-6)
        mixed_std = variance.sqrt()
        covariance_xy = (
            weight[..., 0] * weight[..., 1] * correlation[..., 0] * std.prod(-1)
            + other[..., 0] * other[..., 1] * kd_cov[:, 0, 1]
            + weight[..., 0] * other[..., 1] * cross[..., 0, 1]
            + other[..., 0] * weight[..., 1] * cross[..., 1, 0]
        )
        rho = (covariance_xy / mixed_std.prod(-1)).clamp(-0.99, 0.99)
        trajectory = anchor + weight * residual
        return {"traj": trajectory, "scale": mixed_std, "rho": rho,
                # Eq. 6 does not train a mode classifier. Top-1 is the first
                # geometry-ranked reference, never an oracle or safety rerank.
                "pi": trajectory.new_zeros(len(trajectory), 2),
                "kd_traj": anchor, "residual": residual, "ivw_weight": weight,
                "map_available": kd["map_available"], "map_covered": kd["map_covered"]}

    def training_loss(self, out, batch):
        valid = batch["future_valid"].float()
        target = batch["future"].float()
        error = torch.linalg.vector_norm(out["traj"].float() - target[:, None], dim=-1)
        winner = (error * valid[:, None]).sum(-1).argmin(-1)
        rows = torch.arange(len(target), device=target.device)
        values = correlated_gaussian_nll(out["traj"][rows, winner],
                                        out["scale"][rows, winner],
                                        out["rho"][rows, winner], target)
        nll = (values * valid).sum() / valid.sum().clamp_min(1)
        return {"loss": nll, "nll": nll.detach()}

    def build_optimizer(self, parameters, train_cfg):
        optimizer = torch.optim.Adam(parameters, lr=train_cfg.lr, weight_decay=0.0)
        return optimizer, torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)

    @torch.no_grad()
    def fit_knowledge_statistics(self, loader, device):
        """Fixed KD covariance from training labels only, as in Section 3.2."""
        count = torch.zeros(self.t_out, dtype=torch.float64, device=device)
        total = torch.zeros(self.t_out, 2, dtype=torch.float64, device=device)
        outer = torch.zeros(self.t_out, 2, 2, dtype=torch.float64, device=device)
        available = covered = samples = points = 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            kd = knowledge_trajectories(batch, self.t_out, self.dt)
            valid = batch["future_valid"].double()
            error = kd["traj"].double() - batch["future"].double()[:, None]
            winner = (error.square().sum(-1).sqrt() * valid[:, None]).sum(-1).argmin(-1)
            selected = error[torch.arange(len(error), device=device), winner]
            count += valid.sum(0)
            total += (selected * valid[..., None]).sum(0)
            outer += torch.einsum("bti,btj,bt->tij", selected, selected, valid)
            available += int(kd["map_available"].sum())
            covered += int(kd["map_covered"].sum())
            samples += len(error)
            points += kd["map_covered"].numel()
        if (count < 2).any():
            raise ValueError("not enough valid training targets to estimate KD covariance")
        mean = total / count[:, None]
        covariance = outer / count[:, None, None] - mean[:, :, None] * mean[:, None, :]
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        covariance = vectors @ torch.diag_embed(eigenvalues.clamp_min(1e-4)) @ vectors.transpose(-1, -2)
        self.kd_covariance.copy_(covariance.float())
        self.statistics_fitted.fill_(True)
        return {"split": "train", "samples": samples,
                "map_available_rate": available / samples,
                "map_covered_point_rate": covered / max(points, 1),
                "kd_error_mean_m": mean.cpu().tolist(),
                "kd_covariance_m2": covariance.cpu().tolist()}
