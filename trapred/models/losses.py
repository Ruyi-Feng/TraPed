"""Accuracy, mode-selection, diversity and optional maneuver objectives."""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F


def awta_temperature(epoch: int, initial: float, decay: float, minimum: float) -> float:
    """Epoch-based exponential annealing; absolute epoch preserves resume timing."""
    if epoch < 1:
        raise ValueError("epoch must be >= 1")
    if not all(math.isfinite(v) for v in (initial, decay, minimum)):
        raise ValueError("aWTA schedule values must be finite")
    if not 0.0 < minimum <= initial or not 0.0 < decay < 1.0:
        raise ValueError("aWTA requires 0 < minimum <= initial and 0 < decay < 1")
    return max(minimum, initial * decay ** (epoch - 1))


def awta_regression(cost: torch.Tensor, temperature: float) -> torch.Tensor:
    """aWTA Eq. 4-6, applied to our existing geometric auxiliary cost.

    All modes participate, with no uniform floor or top-k truncation. The
    assignment and the regression use the same cost, and q has no gradient.
    Reference: https://arxiv.org/abs/2409.11172
    """
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError("aWTA temperature must be finite and positive")
    cost = cost.float()
    detached = cost.detach()
    # Shift before division to retain a finite zero logit at low temperatures.
    logits = -(detached - detached.amin(dim=-1, keepdim=True)) / temperature
    responsibility = torch.softmax(logits, dim=-1)
    return (responsibility * cost).sum(dim=-1).mean()


def multimodal_loss(
    out: dict,
    future: torch.Tensor,
    future_valid: torch.Tensor,
    *,
    cls_w: float = 0.5,
    smooth_w: float = 0.0,
    endpoint_weight: float = 1.0,
    regression_w: float = 0.0,
    diversity_w: float = 0.0,
    lateral_diversity_w: float = 0.0,
    lateral_diversity_margin: float = 1.5,
    soft_cls_temp: float = 0.0,
    winner_fde_weight: float = 0.0,
    diversity_margin: float = 2.0,
    kl_weight: float = 0.0,
    kl_free_bits: float = 0.0,
    confidence_regret_weight: float = 0.0,
    all_mode_regression_weight: float = 0.0,
    all_mode_temperature: float = 1.0,
    all_mode_uniform_floor: float = 0.0,
    auxiliary_regression: str = "oracle_topk",
    selected_mode_regression_weight: float = 0.0,
    selected_mode_temperature: float = 1.0,
    pairwise_ranking_weight: float = 0.0,
    pairwise_ranking_temperature: float = 1.0,
    candidate_loss_topk: int = 0,
    maneuver_weight: float = 0.0,
    maneuver_threshold: float = 1.5,
    intent_weight: float = 0.0,
    style_weight: float = 0.0,
    hypothesis_weight: float = 0.0,
    structured_diversity_weight: float = 0.0,
) -> dict:
    if auxiliary_regression not in ("oracle_topk", "awta"):
        raise ValueError("unknown auxiliary_regression strategy")
    if auxiliary_regression == "awta" and (
        candidate_loss_topk != 0 or all_mode_uniform_floor != 0.0
    ):
        raise ValueError("aWTA requires candidate_loss_topk=0 and uniform_floor=0")
    traj = out["traj"]                 # [B, K, T, 2]
    scale = out["scale"]
    pi = out["pi"]
    gt = future.unsqueeze(1)           # [B, 1, T, 2]
    valid = future_valid.unsqueeze(1).unsqueeze(-1)  # [B, 1, T, 1]
    valid_t = future_valid.unsqueeze(1)
    dist = torch.linalg.vector_norm(traj - gt, dim=-1)
    ade = (dist * valid_t).sum(dim=-1) / valid_t.sum(dim=-1).clamp_min(1.0)
    last_idx = (future_valid.cumsum(dim=-1) * future_valid).argmax(dim=-1)
    b = torch.arange(traj.size(0), device=traj.device)
    mode = torch.arange(traj.size(1), device=traj.device)
    fde = dist[b[:, None], mode[None, :], last_idx[:, None]]
    l1_ade = ((traj - gt).abs() * valid).sum(dim=(2, 3)) / valid.sum(
        dim=(2, 3)
    ).clamp_min(1.0)
    winner_cost = l1_ade + winner_fde_weight * fde
    winner = winner_cost.argmin(dim=-1)
    b = torch.arange(traj.size(0), device=traj.device)
    w_traj = traj[b, winner].float()
    # Floor scale in fp32 to keep Laplace NLL stable under AMP.
    w_scale = scale[b, winner].float().clamp_min(0.1)
    nll = torch.log(2.0 * w_scale) + (future.float() - w_traj).abs() / w_scale
    time_weight = torch.linspace(
        1.0, max(1.0, endpoint_weight), future.size(1),
        device=future.device, dtype=torch.float32,
    )
    weighted_valid = future_valid * time_weight.unsqueeze(0)
    nll = (nll * weighted_valid.unsqueeze(-1)).sum() / weighted_valid.sum().clamp_min(1.0)
    # A direct geometric term prevents the heteroscedastic scale head from
    # trading away trajectory accuracy by increasing its predicted scale.
    # It is opt-in so existing experiments retain their exact objective.
    regression = (
        (future.float() - w_traj).abs() * weighted_valid.unsqueeze(-1)
    ).sum() / weighted_valid.sum().clamp_min(1.0)

    # The standard best-of-K objective above only sends coordinate gradients to
    # the oracle winner.  These optional terms provide inference-aligned
    # supervision to every proposal, or only a configured top-K subset, without
    # forcing all modes equally onto the same observed future (which would
    # collapse multimodality).
    per_mode_regression = (
        (traj.float() - gt.float()).abs() * weighted_valid[:, None, :, None]
    ).sum(dim=(2, 3)) / weighted_valid.sum(dim=-1, keepdim=True).clamp_min(1.0)
    per_mode_cost = per_mode_regression + winner_fde_weight * fde.float()
    if candidate_loss_topk < 0:
        raise ValueError("candidate_loss_topk must be non-negative")
    supervised_k = (
        traj.size(1) if candidate_loss_topk == 0
        else min(int(candidate_loss_topk), traj.size(1))
    )
    oracle_topk = winner_cost.detach().float().topk(
        supervised_k, dim=-1, largest=False
    ).indices
    selected_topk = pi.detach().float().topk(
        supervised_k, dim=-1, largest=True
    ).indices

    if all_mode_regression_weight > 0.0 and auxiliary_regression == "awta":
        all_mode_regression = awta_regression(per_mode_cost, all_mode_temperature)
    elif all_mode_regression_weight > 0.0:
        if all_mode_temperature <= 0.0:
            raise ValueError("all_mode_temperature must be positive")
        if not 0.0 <= all_mode_uniform_floor <= 1.0:
            raise ValueError("all_mode_uniform_floor must be in [0, 1]")
        oracle_cost = winner_cost.detach().float().gather(1, oracle_topk)
        supervised_cost = per_mode_cost.gather(1, oracle_topk)
        responsibility = torch.softmax(
            -oracle_cost / float(all_mode_temperature), dim=-1
        )
        if all_mode_uniform_floor > 0.0:
            uniform = torch.full_like(responsibility, 1.0 / supervised_k)
            responsibility = (
                (1.0 - float(all_mode_uniform_floor)) * responsibility
                + float(all_mode_uniform_floor) * uniform
            )
        all_mode_regression = (
            responsibility * supervised_cost
        ).sum(dim=-1).mean()
    else:
        all_mode_regression = traj.new_zeros(())

    if selected_mode_regression_weight > 0.0:
        if selected_mode_temperature <= 0.0:
            raise ValueError("selected_mode_temperature must be positive")
        # Detaching the weights makes this a proposal correction term: the
        # candidates currently likely to be selected receive the strongest
        # coordinate gradient, while ranking is handled by cls/pairwise terms.
        selected_logits = pi.detach().float().gather(1, selected_topk)
        selected_cost = per_mode_cost.gather(1, selected_topk)
        selected_weight = torch.softmax(
            selected_logits / float(selected_mode_temperature), dim=-1
        )
        selected_mode_regression = (
            selected_weight * selected_cost
        ).sum(dim=-1).mean()
    else:
        selected_mode_regression = traj.new_zeros(())

    if pairwise_ranking_weight > 0.0 and traj.size(1) > 1:
        if pairwise_ranking_temperature <= 0.0:
            raise ValueError("pairwise_ranking_temperature must be positive")
        ranking_scores = pi.float().gather(1, selected_topk)
        ranking_costs = winner_cost.detach().float().gather(1, selected_topk)
        i, j = torch.triu_indices(
            supervised_k, supervised_k, offset=1, device=traj.device
        )
        score_gap = ranking_scores[:, i] - ranking_scores[:, j]
        cost_gap = ranking_costs[:, j] - ranking_costs[:, i]
        strength = (
            cost_gap.abs() / float(pairwise_ranking_temperature)
        ).tanh()
        pairwise_ranking = (
            F.softplus(-torch.sign(cost_gap) * score_gap) * strength
        ).sum() / strength.sum().clamp_min(1.0)
    else:
        pairwise_ranking = traj.new_zeros(())

    if soft_cls_temp > 0.0:
        target = torch.softmax(-winner_cost.detach() / soft_cls_temp, dim=-1)
        cls = -(target * F.log_softmax(pi, dim=-1)).sum(dim=-1).mean()
    else:
        cls = F.cross_entropy(pi, winner)
    # Kept only as an opt-in legacy term. Physical-v2 sets this to zero and
    # handles acceleration/jerk solely through thresholded invalid-motion loss.
    if smooth_w > 0.0:
        acc = w_traj[:, 2:, :] - 2.0 * w_traj[:, 1:-1, :] + w_traj[:, :-2, :]
        smooth = (acc.pow(2) * future_valid[:, 2:].unsqueeze(-1)).mean()
    else:
        smooth = traj.new_zeros(())

    if traj.size(1) > 1:
        endpoints = traj[b[:, None], mode[None, :], last_idx[:, None]]
        pair_dist = torch.cdist(endpoints, endpoints)
        off_diag = ~torch.eye(traj.size(1), dtype=torch.bool, device=traj.device)
        diversity = F.relu(diversity_margin - pair_dist[:, off_diag]).mean()
        lateral_dist = (
            endpoints[:, :, None, 1] - endpoints[:, None, :, 1]
        ).abs()
        lateral_diversity = F.relu(
            lateral_diversity_margin - lateral_dist[:, off_diag]
        ).mean()
    else:
        diversity = traj.new_zeros(())
        lateral_diversity = traj.new_zeros(())
    confidence_regret = (
        torch.softmax(pi, dim=-1) * winner_cost.detach()
    ).sum(dim=-1).mean()
    kl_per_dim = out.get("latent_kl_per_dim")
    if kl_per_dim is None:
        kl = traj.new_zeros(())
    else:
        kl = kl_per_dim.float().clamp_min(float(kl_free_bits)).sum(dim=-1).mean()
    maneuver_logits = out.get("maneuver_logits")
    if maneuver_logits is None:
        maneuver = traj.new_zeros(())
    else:
        cv_anchor = out.get("cv_anchor")
        if cv_anchor is None:
            lateral_residual = future[b, last_idx, 1]
        else:
            lateral_residual = (
                future[b, last_idx, 1] - cv_anchor[b, last_idx, 1]
            )
        maneuver_target = torch.zeros_like(last_idx)
        maneuver_target = torch.where(
            lateral_residual > float(maneuver_threshold),
            torch.ones_like(maneuver_target), maneuver_target,
        )
        maneuver_target = torch.where(
            lateral_residual < -float(maneuver_threshold),
            torch.full_like(maneuver_target, 2), maneuver_target,
        )
        maneuver = F.cross_entropy(maneuver_logits.float(), maneuver_target)
    goal_logits = out.get("goal_logits")
    style_logits = out.get("style_logits")
    structured_anchor = out.get("structured_anchor")
    if goal_logits is None or style_logits is None or structured_anchor is None:
        intent = traj.new_zeros(())
        style = traj.new_zeros(())
        hypothesis = traj.new_zeros(())
        structured_diversity = traj.new_zeros(())
    else:
        lane_targets = out["lane_target_y"].float()
        final_position = future[b, last_idx].float()
        goal_target = (
            final_position[:, None, 1] - lane_targets
        ).abs().argmin(dim=-1)
        intent = F.cross_entropy(goal_logits.float(), goal_target)

        cv_anchor = out["cv_anchor"].float()
        longitudinal_residual = (
            final_position[:, 0] - cv_anchor[b, last_idx, 0]
        )
        style_target = torch.ones_like(last_idx)
        style_target = torch.where(
            longitudinal_residual < -2.0, torch.zeros_like(style_target), style_target
        )
        style_target = torch.where(
            longitudinal_residual > 2.0, torch.full_like(style_target, 2), style_target
        )
        style = F.cross_entropy(style_logits.float(), style_target)

        endpoint_scale = traj.new_tensor([20.0, float(out["lane_width"])])
        hypothesis = F.smooth_l1_loss(
            (traj[:, :, -1].float() - structured_anchor[:, :, -1].float())
            / endpoint_scale,
            torch.zeros_like(traj[:, :, -1].float()),
        )

        mode_goal = out["mode_goal"]
        mode_style = out["mode_style"]
        lane_offset = out["goal_lane_offset"].float()[mode_goal]
        endpoint = traj[:, :, -1].float()
        upper = torch.triu(
            torch.ones(traj.size(1), traj.size(1), dtype=torch.bool, device=traj.device),
            diagonal=1,
        )
        different_goal = (mode_goal[:, None] != mode_goal[None, :]) & upper
        required_lateral = (
            lane_offset[:, None] - lane_offset[None, :]
        ).abs() * float(out["lane_width"]) * 0.55
        actual_lateral = (
            endpoint[:, :, None, 1] - endpoint[:, None, :, 1]
        ).abs()
        lane_diversity = F.relu(required_lateral - actual_lateral)[:, different_goal].mean()

        same_goal = (mode_goal[:, None] == mode_goal[None, :]) & upper
        style_delta = mode_style[None, :] - mode_style[:, None]
        ordered_longitudinal = endpoint[:, None, :, 0] - endpoint[:, :, None, 0]
        required_longitudinal = style_delta.float() * 2.0
        style_diversity = F.relu(
            required_longitudinal - ordered_longitudinal
        )[:, same_goal].mean()
        structured_diversity = lane_diversity + style_diversity
    loss = (
        nll
        + regression_w * regression
        + cls_w * cls
        + smooth_w * smooth
        + diversity_w * diversity
        + lateral_diversity_w * lateral_diversity
        + kl_weight * kl
        + confidence_regret_weight * confidence_regret
        + all_mode_regression_weight * all_mode_regression
        + selected_mode_regression_weight * selected_mode_regression
        + pairwise_ranking_weight * pairwise_ranking
        + maneuver_weight * maneuver
        + intent_weight * intent
        + style_weight * style
        + hypothesis_weight * hypothesis
        + structured_diversity_weight * structured_diversity
    )
    return {
        "loss": loss,
        "nll": nll.detach(),
        "regression": regression.detach(),
        "cls": cls.detach(),
        "smooth": smooth.detach(),
        "diversity": diversity.detach(),
        "lateral_diversity": lateral_diversity.detach(),
        "kl": kl.detach(),
        "confidence_regret": confidence_regret.detach(),
        "all_mode_regression": all_mode_regression.detach(),
        "selected_mode_regression": selected_mode_regression.detach(),
        "pairwise_ranking": pairwise_ranking.detach(),
        "maneuver": maneuver.detach(),
        "intent": intent.detach(),
        "style": style.detach(),
        "hypothesis": hypothesis.detach(),
        "structured_diversity": structured_diversity.detach(),
        "minade": ade.min(dim=-1).values.mean().detach(),
    }
