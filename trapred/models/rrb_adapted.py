"""Wide, data-adapted RRB with supervised residual/speed/ranking auxiliaries.

This is a separate RRB-inspired baseline, not the paper reproduction. It keeps
two modes, MLP encoders, bounded residuals and uncertainty-based KD fusion.
See docs/RRB_ADAPTED_BASELINE.md for all departures from the original run.
"""
from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from trapred.data.windows import IDX_VALID
from trapred.models.rrb import RealisticResidualBlock, knowledge_trajectories, correlated_gaussian_nll


def _encoder(dimension):
    return nn.Sequential(nn.Linear(dimension, 64), nn.ReLU(), nn.Linear(64, 64),
                         nn.ReLU(), nn.Dropout(.1), nn.Linear(64, 128))


def observed_velocity(agents, dt):
    """Least-squares slope over the final one second of observed positions."""
    length = min(agents.size(2), max(3, round(1 / dt) + 1))
    position = agents[:, 0, -length:, :2].float()
    valid = (agents[:, 0, -length:, IDX_VALID] > .5).float()
    time = torch.arange(length, device=agents.device, dtype=torch.float32) * dt
    mean_time = (time * valid).sum(-1) / valid.sum(-1).clamp_min(1)
    centered = (time[None] - mean_time[:, None]) * valid
    slope = (position * centered[..., None]).sum(1) / centered.square().sum(-1, keepdim=True).clamp_min(1e-5)
    return slope


@torch.no_grad()
def adapted_knowledge(batch, t_out, dt):
    """Observation-only references with continuous starts and end tangents."""
    agents = batch["agents"].float()
    velocity = observed_velocity(agents, dt)
    speed = torch.linalg.vector_norm(velocity, dim=-1)
    # Reuse the original geometry ranking, replacing only the noisy speed.
    adjusted = dict(batch)
    adjusted_agents = agents.clone()
    adjusted_agents[:, 0, -2, :2] = agents[:, 0, -1, :2] - velocity * dt
    adjusted["agents"] = adjusted_agents
    result = knowledge_trajectories(adjusted, t_out, dt)
    lines = batch["map_pts"][..., :2].float()
    lines = torch.where((lines[:, :, -1, 0] < lines[:, :, 0, 0])[:, :, None, None],
                        lines.flip(2), lines)
    rows = torch.arange(len(agents), device=agents.device)[:, None]
    chosen = lines[rows, result["line_index"]]
    delta = chosen[:, :, 1:] - chosen[:, :, :-1]
    lengths = torch.linalg.vector_norm(delta, dim=-1)
    cumulative = torch.cat([lengths.new_zeros(len(agents), 2, 1), lengths.cumsum(-1)], -1)
    origin = agents[:, 0, -1, :2]
    fraction = (((origin[:, None, None] - chosen[:, :, :-1]) * delta).sum(-1)
                / lengths.square().clamp_min(1e-8)).clamp(0, 1)
    projection = chosen[:, :, :-1] + fraction[..., None] * delta
    distance = torch.linalg.vector_norm(origin[:, None, None] - projection, dim=-1)
    distance = distance.masked_fill(lengths < 1e-5, float("inf"))
    segment = distance.argmin(-1)
    projection0 = projection.gather(2, segment[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
    s0 = cumulative.gather(2, segment[:, :, None]).squeeze(2)
    s0 += (fraction * lengths).gather(2, segment[:, :, None]).squeeze(2)
    time = torch.arange(1, t_out + 1, device=agents.device) * dt
    desired = s0[:, :, None] + speed[:, None, None] * time
    excess = (desired - cumulative[:, :, -1:]).clamp_min(0)
    final_segment = (lengths > 1e-5).long().sum(-1).sub(1).clamp_min(0)
    final_delta = delta.gather(2, final_segment[:, :, None, None].expand(-1, -1, 1, 2)).squeeze(2)
    final_tangent = F.normalize(final_delta, dim=-1, eps=1e-6)
    trajectory = result["traj"] + excess[..., None] * final_tangent[:, :, None]
    # Fade the measured lateral offset instead of snapping to a centerline.
    offset = origin[:, None] - projection0
    trajectory += offset[:, :, None] * torch.exp(-time / 3)[None, None, :, None]
    cv = origin[:, None] + velocity[:, None] * time[None, :, None]
    trajectory = torch.where(result["map_available"][:, None, None, None], trajectory, cv[:, None])
    displacement = torch.diff(torch.cat([origin[:, None, None].expand(-1, 2, 1, -1), trajectory], 2), dim=2)
    tangent = F.normalize(displacement, dim=-1, eps=1e-6)
    stationary_tangent = trajectory.new_tensor([1., 0.]).expand_as(tangent)
    tangent = torch.where((displacement.square().sum(-1) > 1e-8)[..., None], tangent, stationary_tangent)
    result.update({"traj": trajectory, "tangent": tangent, "observed_velocity": velocity})
    return result


class AdaptedWideRRB(RealisticResidualBlock):
    def __init__(self, *, t_out, dt=.1, n_obs=80, site_names=None, residual_bounds=None,
                 max_long_accel=3., lateral_bound_scale=1.5, auxiliary_weight=.25,
                 speed_weight=.2, classification_weight=.2):
        super().__init__(t_out=t_out, dt=dt, n_obs=n_obs, site_names=site_names,
                         residual_bounds=residual_bounds)
        self.max_long_accel = float(max_long_accel)
        self.lateral_bound_scale = float(lateral_bound_scale)
        self.auxiliary_weight = float(auxiliary_weight)
        self.speed_weight = float(speed_weight)
        self.classification_weight = float(classification_weight)
        self.loss_epoch = 1
        self.history_encoder = _encoder(2 * (n_obs - 1))
        self.interaction_encoder = _encoder(18)
        self.kd_encoder = nn.Sequential(nn.Linear(2 * t_out, 64), nn.ReLU(),
                                       nn.Linear(64, 128), nn.ReLU())
        self.decoder = nn.Sequential(nn.Linear(512, 512), nn.ReLU(), nn.Linear(512, 256),
                                     nn.ReLU(), nn.Linear(256, 256), nn.ReLU(),
                                     nn.Linear(256, 256), nn.ReLU())
        self.mean_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(),
                                       nn.Linear(128, 2 * t_out * 2), nn.Tanh())
        self.uncertainty_head = nn.Sequential(nn.Linear(256, 128), nn.ReLU(),
                                              nn.Linear(128, 2 * t_out * 7))
        self.score_head = nn.Linear(256, 2)
        # Begin at the two KD references, without noisy position corrections.
        nn.init.normal_(self.mean_head[-2].weight, std=1e-4)
        nn.init.zeros_(self.mean_head[-2].bias)
        nn.init.zeros_(self.score_head.weight)
        nn.init.zeros_(self.score_head.bias)
        nn.init.zeros_(self.uncertainty_head[-1].weight)
        nn.init.zeros_(self.uncertainty_head[-1].bias)

    def set_training_epoch(self, epoch):
        self.loss_epoch = int(epoch)

    def encode_inputs(self, batch):
        agents = batch["agents"].float()
        if agents.size(2) != self.n_obs:
            raise ValueError("RRB adapted history length mismatch")
        xy, valid = agents[..., :2], agents[..., IDX_VALID] > .5
        velocity = (xy[:, 0, 1:] - xy[:, 0, :-1]) / self.dt
        pair_valid = valid[:, 0, 1:] & valid[:, 0, :-1]
        history = self.history_encoder((velocity * pair_valid[..., None] / 30).flatten(1))
        relative_last = xy[:, 1:, -1] - xy[:, :1, -1]
        # Adjacent rear traffic can influence a merge. Still only three neighbors.
        relevant = (relative_last[..., 0] >= 0) | (relative_last[..., 1].abs() < 8)
        eligible = valid[:, 1:, -3:].all(-1) & relevant
        distance = relative_last.square().sum(-1).masked_fill(~eligible, float("inf"))
        count = min(3, relative_last.size(1))
        index = distance.argsort(dim=-1, stable=True)[:, :count]
        relative = xy[:, :1, -1:] - xy[:, 1:, -3:]
        relative = relative.gather(1, index[:, :, None, None].expand(-1, -1, 3, 2))
        relative *= eligible.gather(1, index)[:, :, None, None]
        padded = agents.new_zeros(len(agents), 3, 3, 2)
        padded[:, :count] = relative / 50
        return history, self.interaction_encoder(padded.transpose(1, 2).flatten(1))

    def forward(self, batch):
        history, interaction = self.encode_inputs(batch)
        kd = adapted_knowledge(batch, self.t_out, self.dt)
        anchor = kd["traj"]
        embedded = self.kd_encoder((anchor / 100).flatten(2)).flatten(1)
        feature = self.decoder(torch.cat([history, interaction, embedded], -1))
        unit = self.mean_head(feature).view(-1, 2, self.t_out, 2).float()
        acceleration = self.max_long_accel * unit[..., 0]
        speed = torch.linalg.vector_norm(kd["observed_velocity"], dim=-1)[:, None, None]
        delta_speed = (speed + acceleration.cumsum(-1) * self.dt).clamp_min(0) - speed
        longitudinal = (delta_speed * self.dt).cumsum(-1)
        site = batch.get("site_index", torch.zeros(len(anchor), device=anchor.device, dtype=torch.long))
        bound = self.residual_bounds[site.long()][:, None, None] * self.lateral_bound_scale
        lateral = bound * torch.tanh(unit[..., 1].cumsum(-1) * self.dt * 2 / bound)
        tangent = kd["tangent"]
        normal = torch.stack([-tangent[..., 1], tangent[..., 0]], -1)
        residual = longitudinal[..., None] * tangent + lateral[..., None] * normal
        parameters = self.uncertainty_head(feature).view(-1, 2, self.t_out, 7).float()
        std = parameters[..., :2].clamp(-5, 5).exp()
        correlations = parameters[..., 2:].tanh() * .95
        covariance = self.kd_covariance.float()
        kd_var = covariance.diagonal(dim1=-2, dim2=-1).clamp_min(.01)
        cross = correlations[..., 1:].view(-1, 2, self.t_out, 2, 2)
        cross = cross * std[..., :, None] * kd_var.sqrt()[None, None, :, None, :]
        diagonal = cross.diagonal(dim1=-2, dim2=-1)
        denominator = (kd_var + std.square() - 2 * diagonal).clamp_min(1e-5)
        weight = .5 + .5 * ((kd_var - diagonal) / denominator).tanh()
        other = 1 - weight
        variance = (weight.square() * std.square() + other.square() * kd_var + 2 * weight * other * diagonal).clamp_min(1e-4)
        mixed_std = variance.sqrt()
        cov_xy = (weight.prod(-1) * correlations[..., 0] * std.prod(-1)
                  + other.prod(-1) * covariance[:, 0, 1]
                  + weight[..., 0] * other[..., 1] * cross[..., 0, 1]
                  + other[..., 0] * weight[..., 1] * cross[..., 1, 0])
        rho = (cov_xy / mixed_std.prod(-1)).clamp(-.95, .95)
        return {"traj": anchor + weight * residual, "scale": mixed_std, "rho": rho,
                "pi": self.score_head(feature), "unmixed_traj": anchor + residual,
                "kd_traj": anchor, "residual": residual, "ivw_weight": weight,
                "map_available": kd["map_available"], "map_covered": kd["map_covered"]}

    def training_loss(self, out, batch):
        valid = batch["future_valid"].float()
        target = batch["future"].float()
        distance = torch.linalg.vector_norm(out["traj"] - target[:, None], dim=-1)
        ade = (distance * valid[:, None]).sum(-1) / valid.sum(-1, keepdim=True).clamp_min(1)
        last = (valid.cumsum(-1) * valid).argmax(-1)
        rows = torch.arange(len(target), device=target.device)
        fde = distance[rows[:, None], torch.arange(2, device=target.device)[None], last[:, None]]
        winner = (ade + .25 * fde).argmin(-1)

        def average(values):
            return (values * valid).sum() / valid.sum().clamp_min(1)

        selected = out["traj"][rows, winner]
        geometric = average(F.smooth_l1_loss(selected, target, reduction="none").sum(-1))
        nll = average(correlated_gaussian_nll(selected, out["scale"][rows, winner], out["rho"][rows, winner], target))
        unmixed_error = F.smooth_l1_loss(out["unmixed_traj"], target[:, None].expand_as(out["unmixed_traj"]), reduction="none").sum(-1)
        unmixed_cost = (unmixed_error * valid[:, None]).sum(-1) / valid.sum(-1, keepdim=True).clamp_min(1)
        auxiliary = unmixed_cost.min(-1).values.mean()
        position0 = batch["agents"][:, 0, -1:, :2].float()
        selected_v = torch.diff(torch.cat([position0, selected], 1), dim=1) / self.dt
        target_v = torch.diff(torch.cat([position0, target], 1), dim=1) / self.dt
        pair_valid = valid * torch.cat([torch.ones_like(valid[:, :1]), valid[:, :-1]], -1)
        speed_error = F.smooth_l1_loss(selected_v, target_v, reduction="none").sum(-1)
        speed_loss = (speed_error * pair_valid).sum() / pair_valid.sum().clamp_min(1)
        classification = F.cross_entropy(out["pi"], winner.detach())
        # Gentle supervision on both modes prevents an unused second hypothesis.
        probability = torch.softmax(-(ade.detach() + .25 * fde.detach()), -1)
        both = (probability * unmixed_cost).sum(-1).mean()
        nll_weight = .2 * min(1., max(0., (self.loss_epoch - 1) / 4))
        loss = (geometric + nll_weight * nll + self.auxiliary_weight * auxiliary
                + self.speed_weight * speed_loss + self.classification_weight * classification
                + .05 * both)
        return {"loss": loss, "geometric": geometric.detach(), "nll": nll.detach(),
                "auxiliary": auxiliary.detach(), "speed": speed_loss.detach(),
                "classification": classification.detach()}

    def build_optimizer(self, parameters, train_cfg):
        import math
        optimizer = torch.optim.AdamW(parameters, lr=train_cfg.lr, weight_decay=train_cfg.weight_decay)
        def factor(epoch):
            if epoch < 2:
                return (epoch + 1) / 2
            progress = min(1., (epoch - 2) / max(1, train_cfg.epochs - 2))
            return .1 + .9 * .5 * (1 + math.cos(math.pi * progress))
        return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)

    @torch.no_grad()
    def fit_knowledge_statistics(self, loader, device):
        count = torch.zeros(self.t_out, device=device, dtype=torch.float64)
        total = torch.zeros(self.t_out, 2, device=device, dtype=torch.float64)
        outer = torch.zeros(self.t_out, 2, 2, device=device, dtype=torch.float64)
        samples = available = 0
        for batch in loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            kd = adapted_knowledge(batch, self.t_out, self.dt)
            error = kd["traj"].double() - batch["future"].double()[:, None]
            valid = batch["future_valid"].double()
            winner = (error.square().sum(-1).sqrt() * valid[:, None]).sum(-1).argmin(-1)
            selected = error[torch.arange(len(error), device=device), winner]
            count += valid.sum(0)
            total += (selected * valid[..., None]).sum(0)
            outer += torch.einsum("bti,btj,bt->tij", selected, selected, valid)
            samples += len(error)
            available += int(kd["map_available"].sum())
        if (count < 2).any():
            raise ValueError("not enough training observations for KD covariance")
        mean = total / count[:, None]
        covariance = outer / count[:, None, None] - mean[:, :, None] * mean[:, None, :]
        eigenvalues, vectors = torch.linalg.eigh(covariance)
        covariance = vectors @ torch.diag_embed(eigenvalues.clamp_min(.01)) @ vectors.transpose(-1, -2)
        self.kd_covariance.copy_(covariance.float())
        self.statistics_fitted.fill_(True)
        bias = self.uncertainty_head[-1].bias.view(2, self.t_out, 7)
        bias[..., :2].copy_(self.kd_covariance.diagonal(dim1=-2, dim2=-1).sqrt().log().clamp(-5, 5))
        return {"split": "train", "samples": samples, "map_available_rate": available / samples,
                "kd_covariance_m2": covariance.cpu().tolist()}
