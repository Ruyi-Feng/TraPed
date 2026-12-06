"""Conditional latent-variable MAT for diverse trajectories and reliable selection."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from trapred.data.map_tokens import SRC_CENTER
from trapred.data.windows import IDX_VALID
from trapred.models.constraints import nearest_centerline_geometry
from trapred.models.mat import MLP, constant_velocity
from trapred.models.map_backbone import MapAwareAgentBackbone

SELECTOR_FEATURE_PROFILES = (
    "full", "no_interaction", "intent_map", "trajectory_only",
)


class GenerativeMapTrajectoryTransformer(MapAwareAgentBackbone):
    """Generate K futures from a learned conditional prior, then rank them.

    During training a future-conditioned posterior supplies latent samples and
    a KL term aligns it with the scene-conditioned prior. Evaluation never
    reads the future: it uses deterministic samples from the prior so metrics
    and plots remain reproducible. ``stochastic=True`` can be used for fresh
    Monte-Carlo samples at inference time.
    """

    is_generative = True

    def __init__(
        self,
        *,
        latent_dim: int = 24,
        use_latent_prior: bool = True,
        use_enhanced_scorer: bool = True,
        constrained_decoder: bool = False,
        max_long_accel: float = 5.0,
        max_lateral_accel: float = 3.5,
        max_lateral_speed: float = 8.0,
        maneuver_conditioning: bool = False,
        structured_intent: bool = False,
        lane_width: float = 3.6,
        structured_residual_scale: float = 0.5,
        interaction_refinement_scale: float = 0.1,
        selector_feature_profile: str = "full",
        **kwargs,
    ) -> None:
        super().__init__(**kwargs)
        self.latent_dim = int(latent_dim)
        self.use_latent_prior = bool(use_latent_prior)
        self.use_enhanced_scorer = bool(use_enhanced_scorer)
        self.constrained_decoder = bool(constrained_decoder)
        self.max_long_accel = float(max_long_accel)
        self.max_lateral_accel = float(max_lateral_accel)
        self.max_lateral_speed = float(max_lateral_speed)
        self.maneuver_conditioning = bool(maneuver_conditioning)
        self.structured_intent = bool(structured_intent)
        self.lane_width = float(lane_width)
        self.structured_residual_scale = float(structured_residual_scale)
        self.interaction_refinement_scale = float(interaction_refinement_scale)
        if selector_feature_profile not in SELECTOR_FEATURE_PROFILES:
            raise ValueError(
                f"unknown selector feature profile {selector_feature_profile!r}; "
                f"expected one of {SELECTOR_FEATURE_PROFILES}"
            )
        self.selector_feature_profile = selector_feature_profile
        if self.latent_dim < 2:
            raise ValueError("latent_dim must be at least 2")
        if self.structured_intent and self.n_modes != 15:
            raise ValueError("structured_intent requires n_modes=15 (5 goals x 3 styles)")
        if self.structured_intent and self.maneuver_conditioning:
            raise ValueError("structured_intent replaces legacy maneuver_conditioning")

        d = self.d_model
        self.future_encoder = nn.GRU(input_size=3, hidden_size=d, batch_first=True)
        self.prior_head = MLP([d, d, 2 * self.latent_dim], kwargs.get("dropout", 0.1))
        self.posterior_head = MLP(
            [2 * d, d, 2 * self.latent_dim], kwargs.get("dropout", 0.1)
        )
        self.latent_proj = MLP(
            [self.latent_dim, d, d], kwargs.get("dropout", 0.1)
        )
        # Candidate token + endpoint + scale + prior energy, followed by the
        # explicit map/traffic features for the structured model.
        score_feature_dim = 12 if self.structured_intent else 0
        if self.use_enhanced_scorer:
            self.pi_head = MLP(
                [d + 5 + score_feature_dim, d, 1], kwargs.get("dropout", 0.1)
            )
        if self.structured_intent:
            # Goal order: left two, left one, keep, right one, right two.
            # Style order: conservative, normal, aggressive.
            mode_goal = torch.arange(5).repeat_interleave(3)
            mode_style = torch.arange(3).repeat(5)
            lane_offset = torch.tensor([2, 1, 0, -1, -2], dtype=torch.float32)
            style_accel = torch.tensor([-1.2, 0.0, 1.2], dtype=torch.float32)
            self.goal_embed = nn.Embedding(5, d)
            self.style_embed = nn.Embedding(3, d)
            self.goal_head = MLP([d, d, 5], kwargs.get("dropout", 0.1))
            self.style_head = MLP([d, d, 3], kwargs.get("dropout", 0.1))
            self.interaction_proj = MLP([score_feature_dim, d, d], kwargs.get("dropout", 0.1))
            self.refine_head = MLP([d, d, self.t_out * 2], kwargs.get("dropout", 0.1))
            nn.init.zeros_(self.refine_head.net[-1].weight)
            nn.init.zeros_(self.refine_head.net[-1].bias)
            self.register_buffer("mode_goal", mode_goal, persistent=True)
            self.register_buffer("mode_style", mode_style, persistent=True)
            self.register_buffer("goal_lane_offset", lane_offset, persistent=True)
            self.register_buffer("style_accel", style_accel, persistent=True)
        else:
            self.goal_embed = None
            self.style_embed = None
            self.goal_head = None
            self.style_head = None
            self.interaction_proj = None
            self.refine_head = None
            self.register_buffer("mode_goal", None, persistent=False)
            self.register_buffer("mode_style", None, persistent=False)
            self.register_buffer("goal_lane_offset", None, persistent=False)
            self.register_buffer("style_accel", None, persistent=False)
        if self.maneuver_conditioning:
            # 0=lane keeping, 1=positive lateral action, 2=negative lateral
            # action. Candidate slots are balanced across the three intents.
            self.maneuver_embed = nn.Embedding(3, d)
            self.maneuver_head = MLP([d, d, 3], kwargs.get("dropout", 0.1))
            self.register_buffer(
                "mode_maneuver", torch.arange(self.n_modes) % 3,
                persistent=True,
            )
        else:
            self.maneuver_embed = None
            self.maneuver_head = None
            self.register_buffer("mode_maneuver", None, persistent=False)
        self.register_buffer(
            "latent_anchors", self._make_anchors(self.n_modes, self.latent_dim),
            persistent=False,
        )

    def _lane_targets(self, batch: dict) -> tuple[torch.Tensor, torch.Tensor]:
        """Infer five target-lane centres at the ego longitudinal position."""
        agents = batch["agents"]
        b = agents.size(0)
        current_centre = agents[:, 0, -1, 13].float()
        expected = current_centre[:, None] + (
            self.goal_lane_offset.float()[None] * self.lane_width
        )
        if not all(key in batch for key in ("map_pts", "map_src", "map_valid")):
            return expected, torch.zeros_like(expected)

        map_xy = batch["map_pts"][..., :2].float()
        point_distance = torch.linalg.vector_norm(map_xy, dim=-1)
        point_index = point_distance.argmin(dim=-1)
        near_y = map_xy[..., 1].gather(2, point_index.unsqueeze(-1)).squeeze(-1)
        centre_valid = (
            (batch["map_valid"] > 0.5) & (batch["map_src"] == SRC_CENTER)
        )
        error = (near_y[:, :, None] - expected[:, None, :]).abs()
        error = error.masked_fill(~centre_valid[:, :, None], float("inf"))
        best_error, best_polyline = error.min(dim=1)
        selected_y = near_y.gather(1, best_polyline)
        available = torch.isfinite(best_error) & (best_error <= 0.75 * self.lane_width)
        target_y = torch.where(available, selected_y, expected)
        return target_y, available.float()

    def _structured_anchor(
        self, agents: torch.Tensor, target_y: torch.Tensor,
    ) -> torch.Tensor:
        """Build smooth lane-goal/style hypotheses before learned refinement."""
        b = agents.size(0)
        dtype, device = agents.dtype, agents.device
        time = torch.arange(1, self.t_out + 1, device=device, dtype=dtype) * self.dt
        initial_speed = agents[:, 0, -1, 2].clamp_min(0.0)
        accel = self.style_accel.to(dtype=dtype)[self.mode_style]
        velocity = (
            initial_speed[:, None, None] + accel[None, :, None] * time[None, None]
        ).clamp(min=0.0, max=55.0)
        longitudinal = (velocity * self.dt).cumsum(dim=-1)

        # Conservative drivers finish a lane change later; aggressive drivers
        # reach the selected lane earlier. The quintic has zero endpoint slope.
        duration_ratio = torch.tensor(
            [0.95, 0.78, 0.65], device=device, dtype=dtype
        )[self.mode_style]
        horizon = max(self.t_out * self.dt, self.dt)
        progress = (
            time[None, None] / (duration_ratio[None, :, None] * horizon)
        ).clamp(0.0, 1.0)
        smooth = progress.pow(3) * (10.0 - 15.0 * progress + 6.0 * progress.pow(2))
        lateral_goal = target_y[:, self.mode_goal].to(dtype)
        lateral = lateral_goal.unsqueeze(-1) * smooth.expand(b, -1, -1)
        return torch.stack([longitudinal, lateral], dim=-1)

    def _candidate_context_features(
        self,
        traj: torch.Tensor,
        batch: dict,
        target_y: torch.Tensor,
        lane_available: torch.Tensor,
    ) -> torch.Tensor:
        """Summarise map fit, adjacent-lane traffic and collision clearance."""
        b, k, t, _ = traj.shape
        agents = batch["agents"].float()
        last = agents[:, 1:, -1]
        valid = last[..., IDX_VALID] > 0.5
        ego_speed = agents[:, 0, -1, 2].clamp_min(0.0)
        current_centre = agents[:, 0, -1, 13]
        target_lane = self.goal_lane_offset.float()[self.mode_goal]

        if last.size(1):
            lane_coordinate = (
                (last[..., 1] - current_centre[:, None]) / self.lane_width
            )
            lane_delta = lane_coordinate[:, None, :] - target_lane[None, :, None]
            weights = (
                torch.exp(-0.5 * (lane_delta / 0.65).square())
                * torch.exp(-last[:, None, :, 0].abs() / 80.0)
                * valid[:, None, :].float()
            )
            weight_sum = weights.sum(dim=-1)
            lane_speed = (weights * last[:, None, :, 2]).sum(dim=-1) / weight_sum.clamp_min(1e-4)
            lane_speed = torch.where(weight_sum > 0.05, lane_speed, ego_speed[:, None])

            same_lane = valid[:, None, :] & (lane_delta.abs() < 0.55)
            front = last[:, None, :, 0].masked_fill(
                ~same_lane | (last[:, None, :, 0] <= 0.0), float("inf")
            ).amin(dim=-1)
            rear = (-last[:, None, :, 0]).masked_fill(
                ~same_lane | (last[:, None, :, 0] >= 0.0), float("inf")
            ).amin(dim=-1)
            front = torch.where(torch.isfinite(front), front, torch.full_like(front, 80.0))
            rear = torch.where(torch.isfinite(rear), rear, torch.full_like(rear, 80.0))

            future_time = torch.arange(
                1, t + 1, device=traj.device, dtype=torch.float32
            ) * self.dt
            neighbor_future = (
                last[..., :2].unsqueeze(2)
                + last[..., 2:4].unsqueeze(2) * future_time.view(1, 1, t, 1)
            )
            clearance = torch.linalg.vector_norm(
                traj.float().unsqueeze(2) - neighbor_future.unsqueeze(1), dim=-1
            ).masked_fill(~valid[:, None, :, None], float("inf")).amin(dim=(2, 3))
            has_neighbor = valid.any(dim=-1, keepdim=True)
            clearance = torch.where(
                has_neighbor, clearance, torch.full_like(clearance, 80.0)
            )
        else:
            lane_speed = ego_speed[:, None].expand(b, k)
            weight_sum = traj.new_zeros(b, k).float()
            front = rear = clearance = traj.new_full((b, k), 80.0).float()

        if all(key in batch for key in ("map_pts", "map_src", "map_valid")):
            centre_distance, tangent, covered = nearest_centerline_geometry(
                traj, batch, map_radius=95.0
            )
            mean_map_distance = (
                centre_distance * covered.float()
            ).sum(dim=-1) / covered.sum(dim=-1).clamp_min(1)
            end_map_distance = centre_distance[:, :, -1]
            position = torch.cat([traj.new_zeros(b, k, 1, 2), traj], dim=2).float()
            velocity = position[:, :, 1:] - position[:, :, :-1]
            alignment = (
                (velocity * tangent).sum(dim=-1).abs()
                / torch.linalg.vector_norm(velocity, dim=-1).clamp_min(1e-4)
            ).clamp(0.0, 1.0)
            alignment = (alignment * covered.float()).sum(dim=-1) / covered.sum(dim=-1).clamp_min(1)
        else:
            mean_map_distance = end_map_distance = traj.new_zeros(b, k).float()
            alignment = traj.new_ones(b, k).float()

        mode_available = lane_available[:, self.mode_goal]
        lateral_goal = target_y[:, self.mode_goal]
        goal_error = (traj[:, :, -1, 1].float() - lateral_goal).abs()
        lane_index = target_lane[None].expand(b, -1)
        style = self.style_accel.float()[self.mode_style][None].expand(b, -1)
        features = torch.stack([
            mode_available,
            (lane_speed / 40.0).clamp(-1.0, 2.0),
            ((lane_speed - ego_speed[:, None]) / 20.0).clamp(-2.0, 2.0),
            (front / 80.0).clamp(0.0, 1.0),
            (rear / 80.0).clamp(0.0, 1.0),
            (clearance / 40.0).clamp(0.0, 2.0),
            (mean_map_distance / self.lane_width).clamp(0.0, 3.0),
            (end_map_distance / self.lane_width).clamp(0.0, 3.0),
            alignment,
            (goal_error / self.lane_width).clamp(0.0, 3.0),
            lane_index / 2.0,
            style / 2.0,
        ], dim=-1)
        return features.to(dtype=traj.dtype)

    def _selector_inputs(
        self, query: torch.Tensor, endpoint: torch.Tensor,
        uncertainty: torch.Tensor, prior_energy: torch.Tensor,
        context: torch.Tensor | None,
    ) -> torch.Tensor:
        """Apply a fixed scorer-only feature mask for controlled ablations.

        Tensor width stays constant so every profile loads the exact same
        frozen proposal checkpoint. Masking happens after interaction
        refinement and therefore cannot change candidate trajectories.
        """
        basic = torch.cat([endpoint, uncertainty, prior_energy], dim=-1)
        if context is None:
            return torch.cat([query, basic], dim=-1)
        profile = self.selector_feature_profile
        if profile == "full":
            basic_mask = basic.new_ones(5)
            context_mask = context.new_ones(12)
        elif profile == "no_interaction":
            basic_mask = basic.new_ones(5)
            context_mask = context.new_tensor(
                [1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
            )
        elif profile == "intent_map":
            basic_mask = basic.new_tensor([1, 1, 0, 0, 0])
            context_mask = context.new_tensor(
                [1, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1]
            )
        else:  # trajectory_only
            basic_mask = basic.new_ones(5)
            context_mask = context.new_zeros(12)
        return torch.cat([
            query, basic * basic_mask, context * context_mask,
        ], dim=-1)

    @staticmethod
    def _make_anchors(n_modes: int, latent_dim: int) -> torch.Tensor:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(20260905)
        anchors = torch.randn(n_modes, latent_dim, generator=generator)
        anchors = anchors - anchors.mean(dim=0, keepdim=True)
        anchors = anchors / anchors.std(dim=0, keepdim=True).clamp_min(0.25)
        anchors[0].zero_()  # Include the conditional prior mean as one candidate.
        return anchors

    @staticmethod
    def _gaussian_params(raw: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        mu, logvar = raw.chunk(2, dim=-1)
        return mu, logvar.clamp(-6.0, 3.0)

    def _encode_future(self, batch: dict) -> torch.Tensor:
        future = batch["future"]
        valid = batch["future_valid"].to(future.dtype).unsqueeze(-1)
        previous = torch.cat([future.new_zeros(future.size(0), 1, 2), future[:, :-1]], dim=1)
        delta = (future - previous) * valid
        features = torch.cat([delta, valid], dim=-1)
        _, hidden = self.future_encoder(features)
        return hidden[-1]

    @staticmethod
    def _kl_per_dim(
        q_mu: torch.Tensor, q_logvar: torch.Tensor,
        p_mu: torch.Tensor, p_logvar: torch.Tensor,
    ) -> torch.Tensor:
        q_var = q_logvar.exp()
        p_var = p_logvar.exp()
        return 0.5 * (
            p_logvar - q_logvar + (q_var + (q_mu - p_mu).pow(2)) / p_var - 1.0
        )

    def forward(
        self, batch: dict, *, use_posterior: bool | None = None,
        stochastic: bool | None = None,
    ) -> dict:
        agents, h, context, context_pad = self.encode_scene(batch)
        b = agents.size(0)
        if self.use_latent_prior:
            p_mu, p_logvar = self._gaussian_params(self.prior_head(h[:, 0]))
        else:
            p_mu = h.new_zeros(b, self.latent_dim)
            p_logvar = h.new_zeros(b, self.latent_dim)

        if use_posterior is None:
            use_posterior = self.training and "future" in batch
        if stochastic is None:
            stochastic = bool(use_posterior)
        q_mu = q_logvar = None
        if use_posterior and self.use_latent_prior:
            if "future" not in batch or "future_valid" not in batch:
                raise ValueError("posterior sampling requires future and future_valid")
            future_state = self._encode_future(batch)
            q_mu, q_logvar = self._gaussian_params(
                self.posterior_head(torch.cat([h[:, 0], future_state], dim=-1))
            )
            source_mu, source_logvar = q_mu, q_logvar
        else:
            source_mu, source_logvar = p_mu, p_logvar

        if stochastic:
            eps = torch.randn(
                b, self.n_modes, self.latent_dim,
                device=agents.device, dtype=agents.dtype,
            )
        else:
            eps = self.latent_anchors.to(dtype=agents.dtype).unsqueeze(0).expand(b, -1, -1)
        std = (0.5 * source_logvar).exp()
        z = source_mu.unsqueeze(1) + std.unsqueeze(1) * eps
        latent_context = self.latent_proj(z) if self.use_latent_prior else 0.0

        query = (
            self.mode_q.expand(b, -1, -1)
            + h[:, :1]
            + latent_context
        )
        maneuver_logits = None
        goal_logits = style_logits = None
        target_y = lane_available = structured_anchor = None
        if self.structured_intent:
            query = (
                query
                + self.goal_embed(self.mode_goal).unsqueeze(0)
                + self.style_embed(self.mode_style).unsqueeze(0)
            )
            goal_logits = self.goal_head(h[:, 0])
            style_logits = self.style_head(h[:, 0])
        if self.maneuver_conditioning:
            mode_maneuver = self.mode_maneuver.to(device=agents.device)
            query = query + self.maneuver_embed(mode_maneuver).unsqueeze(0)
            maneuver_logits = self.maneuver_head(h[:, 0])
        query = self.decoder(query, context, memory_key_padding_mask=context_pad)

        decoder_output = self.step_head(query).view(
            b, self.n_modes, self.t_out, 2
        ).float()
        # Integrate in fp32: bf16-rounded cumulative positions create artificial
        # acceleration/jerk when physical losses take finite differences.
        cv_anchor = constant_velocity(agents, self.t_out, self.dt)
        if self.structured_intent:
            target_y, lane_available = self._lane_targets(batch)
            structured_anchor = self._structured_anchor(agents, target_y)
            residual = decoder_output.cumsum(dim=2)
            traj = structured_anchor + self.structured_residual_scale * residual

            # One interaction-aware correction pass. It receives features of
            # the actual proposal, not only a global scene embedding.
            first_features = self._candidate_context_features(
                traj, batch, target_y, lane_available
            )
            query = query + self.interaction_proj(first_features)
            refinement = torch.tanh(
                self.refine_head(query).float().view(b, self.n_modes, self.t_out, 2)
            ).cumsum(dim=2)
            traj = traj + self.interaction_refinement_scale * refinement
        elif self.constrained_decoder:
            # Bounded acceleration integration guarantees forward longitudinal
            # motion and avoids unconstrained coordinate residuals making U-turns.
            acceleration = torch.stack([
                self.max_long_accel * torch.tanh(decoder_output[..., 0]),
                self.max_lateral_accel * torch.tanh(decoder_output[..., 1]),
            ], dim=-1)
            initial_v = agents[:, 0, -1, 2:4].unsqueeze(1).unsqueeze(2)
            velocity = initial_v + acceleration.cumsum(dim=2) * self.dt
            velocity_x = velocity[..., 0].clamp(min=0.0, max=55.0)
            velocity_y = velocity[..., 1].clamp(
                min=-self.max_lateral_speed, max=self.max_lateral_speed
            )
            traj = (
                torch.stack([velocity_x, velocity_y], dim=-1) * self.dt
            ).cumsum(dim=2)
        else:
            residual = (
                decoder_output.cumsum(dim=2)
                if self.ablation["use_cumulative_residual"] else decoder_output
            )
            if self.ablation["use_cv_anchor"]:
                residual = residual + cv_anchor.unsqueeze(1)
            traj = residual
        scale = F.softplus(
            self.scale_head(query).view(b, self.n_modes, self.t_out, 2)
        ) + 0.1

        prior_std = (0.5 * p_logvar).exp().unsqueeze(1).clamp_min(1e-4)
        if self.use_latent_prior:
            prior_energy = ((z - p_mu.unsqueeze(1)) / prior_std).pow(2).mean(
                dim=-1, keepdim=True
            )
        else:
            prior_energy = traj.new_zeros(b, self.n_modes, 1)
        ranking_features = None
        if self.structured_intent:
            ranking_features = self._candidate_context_features(
                traj, batch, target_y, lane_available
            )
        if self.use_enhanced_scorer:
            score_features = self._selector_inputs(
                query, traj[:, :, -1], scale.mean(dim=2), prior_energy,
                ranking_features,
            )
            pi = self.pi_head(score_features).squeeze(-1)
        else:
            pi = self.pi_head(query).squeeze(-1)
        if goal_logits is not None and style_logits is not None:
            pi = (
                pi
                + F.log_softmax(goal_logits, dim=-1)[:, self.mode_goal]
                + F.log_softmax(style_logits, dim=-1)[:, self.mode_style]
                + torch.log(0.05 + 0.95 * lane_available[:, self.mode_goal])
            )
        if maneuver_logits is not None:
            maneuver_log_probability = F.log_softmax(maneuver_logits, dim=-1)
            pi = pi + maneuver_log_probability[:, self.mode_maneuver]
        out = {
            "traj": traj,
            "scale": scale,
            "pi": pi,
            # These are deliberately exposed before the in-model scorer.  A
            # standalone selector can consume the exact deterministic proposal
            # representation without participating in proposal generation.
            "candidate_query": query,
            "selector_explicit_features": torch.cat([
                traj[:, :, -1], scale.mean(dim=2), prior_energy,
                ranking_features if ranking_features is not None else query.new_zeros(b, self.n_modes, 0),
            ], dim=-1),
            "prior_mu": p_mu,
            "prior_logvar": p_logvar,
            "cv_anchor": cv_anchor,
        }
        if maneuver_logits is not None:
            out["maneuver_logits"] = maneuver_logits
            out["mode_maneuver"] = self.mode_maneuver
        if goal_logits is not None and style_logits is not None:
            out.update({
                "goal_logits": goal_logits,
                "style_logits": style_logits,
                "mode_goal": self.mode_goal,
                "mode_style": self.mode_style,
                "goal_lane_offset": self.goal_lane_offset,
                "lane_target_y": target_y,
                "lane_available": lane_available,
                "structured_anchor": structured_anchor,
                "ranking_features": ranking_features,
                "lane_width": self.lane_width,
            })
        if q_mu is not None and q_logvar is not None:
            out["posterior_mu"] = q_mu
            out["posterior_logvar"] = q_logvar
            out["latent_kl_per_dim"] = self._kl_per_dim(
                q_mu, q_logvar, p_mu, p_logvar
            )
        return out
