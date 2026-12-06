"""Evaluate geometric, feasible and probabilistic diversity of CVAE candidates."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from fig.comparison.metric_charts import plot_diversity as plot_report
from trapred.config import load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.eval.metrics import batch_metrics
from trapred.models.attention import ATTENTION_BACKENDS, configure_attention_backend
from trapred.models.constraints import safety_rerank, trajectory_constraint_terms
from trapred.models.factory import load_model_from_ckpt
from trapred.train import _device, _move


def _greedy_distinct(points: np.ndarray, valid: np.ndarray, order: np.ndarray, threshold: float) -> int:
    centres: list[np.ndarray] = []
    for index in order:
        if not valid[index]:
            continue
        point = points[index]
        if all(float(np.linalg.norm(point - centre)) >= threshold for centre in centres):
            centres.append(point)
    return len(centres)


def _lane_count(item_batch: dict, endpoints: torch.Tensor, feasible: torch.Tensor) -> list[int]:
    """Count centreline tokens reached by feasible endpoints in each scene."""
    b, _, _ = endpoints.shape
    map_xy = item_batch["map_pts"][..., :2].float()
    token_valid = (item_batch["map_valid"] > 0.5) & (item_batch["map_src"] == 1)
    point_valid = token_valid.unsqueeze(-1).expand(-1, -1, map_xy.size(2)).reshape(b, -1)
    distance = torch.cdist(endpoints.float(), map_xy.reshape(b, -1, 2))
    distance = distance.masked_fill(~point_valid.unsqueeze(1), float("inf"))
    token = distance.argmin(dim=-1) // map_xy.size(2)
    counts = []
    for row in range(b):
        valid_tokens = token[row][feasible[row]].detach().cpu().tolist()
        counts.append(len(set(valid_tokens)) if valid_tokens else 0)
    return counts


def _add_metric(acc: dict[str, float], metrics: dict[str, float], n: int) -> None:
    for key, value in metrics.items():
        acc[key] = acc.get(key, 0.0) + float(value) * n


@torch.no_grad()
def evaluate(
    model, loader, device, dt: float, *, rerank_strength: float,
    hard_filter: bool = True,
) -> tuple[dict, dict]:
    model.eval()
    raw_metric_acc: dict[str, float] = {}
    safe_metric_acc: dict[str, float] = {}
    total = 0
    time_raw = time_safe = time_feasible = None
    feasible_time_scenes = 0
    feasible_hist = np.zeros(model.n_modes + 1, dtype=np.int64)
    raw_usage = np.zeros(model.n_modes, dtype=np.int64)
    safe_usage = np.zeros(model.n_modes, dtype=np.int64)
    scalar: dict[str, list[float]] = {
        "raw_pairwise": [], "safe_pairwise": [], "feasible_pairwise": [],
        "raw_endpoint": [], "safe_endpoint": [], "feasible_endpoint": [],
        "raw_longitudinal_range": [], "safe_longitudinal_range": [],
        "feasible_longitudinal_range": [], "raw_lateral_range": [],
        "safe_lateral_range": [], "feasible_lateral_range": [],
        "raw_distinct": [], "safe_distinct": [], "feasible_distinct": [],
        "feasible_lane_count": [], "probability_entropy": [],
        "effective_probability_modes": [],
        "kinematic_violation_rate": [], "lane_violation_mode_rate": [],
        "heading_violation_mode_rate": [], "collision_violation_mode_rate": [],
    }

    for batch in loader:
        batch = _move(batch, device)
        raw = model(batch)
        terms = trajectory_constraint_terms(raw["traj"], batch, dt)
        safe, _ = safety_rerank(
            raw, batch, dt, strength=rerank_strength, hard_filter=hard_filter
        )
        bs, modes, t_out, _ = raw["traj"].shape
        total += bs
        _add_metric(
            raw_metric_acc,
            batch_metrics(raw, batch["future"], batch["future_valid"]), bs,
        )
        _add_metric(
            safe_metric_acc,
            batch_metrics(safe, batch["future"], batch["future_valid"]), bs,
        )

        probability = torch.softmax(raw["pi"].float(), dim=-1)
        safe_probability = torch.softmax(safe["pi"].float(), dim=-1)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(dim=-1)
        scalar["probability_entropy"].extend(
            (entropy / math.log(modes)).detach().cpu().tolist()
        )
        scalar["effective_probability_modes"].extend(entropy.exp().cpu().tolist())
        raw_selected = probability.argmax(dim=-1).cpu().numpy()
        safe_selected = safe_probability.argmax(dim=-1).cpu().numpy()
        raw_usage += np.bincount(raw_selected, minlength=modes)
        safe_usage += np.bincount(safe_selected, minlength=modes)

        raw_traj = raw["traj"].float()
        safe_traj = safe["traj"].float()
        feasible = terms["feasible"]
        scalar["kinematic_violation_rate"].extend(
            (~terms["kinematic_ok"]).float().mean(dim=-1).cpu().tolist()
        )
        scalar["lane_violation_mode_rate"].extend(
            (~terms["lane_ok"]).float().mean(dim=-1).cpu().tolist()
        )
        scalar["heading_violation_mode_rate"].extend(
            (~terms["heading_ok"]).float().mean(dim=-1).cpu().tolist()
        )
        scalar["collision_violation_mode_rate"].extend(
            (~terms["collision_ok"]).float().mean(dim=-1).cpu().tolist()
        )
        feasible_count = feasible.sum(dim=-1).cpu().numpy()
        feasible_hist += np.bincount(feasible_count, minlength=modes + 1)

        pair_mask = torch.triu(
            torch.ones(modes, modes, dtype=torch.bool, device=device), diagonal=1
        )
        raw_distance = torch.linalg.vector_norm(
            raw_traj[:, :, None] - raw_traj[:, None, :], dim=-1
        )
        safe_distance = torch.linalg.vector_norm(
            safe_traj[:, :, None] - safe_traj[:, None, :], dim=-1
        )
        batch_raw_time = raw_distance[:, pair_mask].mean(dim=1)
        batch_safe_time = safe_distance[:, pair_mask].mean(dim=1)
        time_raw = batch_raw_time.sum(dim=0) if time_raw is None else time_raw + batch_raw_time.sum(dim=0)
        time_safe = batch_safe_time.sum(dim=0) if time_safe is None else time_safe + batch_safe_time.sum(dim=0)

        feasible_pair = feasible[:, :, None] & feasible[:, None, :] & pair_mask
        pair_count = feasible_pair.sum(dim=(1, 2))
        has_pair = pair_count > 0
        if has_pair.any():
            feasible_sum = (
                raw_distance * feasible_pair.unsqueeze(-1)
            ).sum(dim=(1, 2)) / pair_count.clamp_min(1).unsqueeze(-1)
            contribution = feasible_sum[has_pair].sum(dim=0)
            time_feasible = contribution if time_feasible is None else time_feasible + contribution
            feasible_time_scenes += int(has_pair.sum())

        raw_pair_scene = batch_raw_time.mean(dim=-1)
        safe_pair_scene = batch_safe_time.mean(dim=-1)
        scalar["raw_pairwise"].extend(raw_pair_scene.cpu().tolist())
        scalar["safe_pairwise"].extend(safe_pair_scene.cpu().tolist())

        endpoints_raw = raw_traj[:, :, -1]
        endpoints_safe = safe_traj[:, :, -1]
        endpoint_raw_dist = torch.cdist(endpoints_raw, endpoints_raw)
        endpoint_safe_dist = torch.cdist(endpoints_safe, endpoints_safe)
        scalar["raw_endpoint"].extend(endpoint_raw_dist[:, pair_mask].mean(dim=1).cpu().tolist())
        scalar["safe_endpoint"].extend(endpoint_safe_dist[:, pair_mask].mean(dim=1).cpu().tolist())
        scalar["raw_longitudinal_range"].extend(
            endpoints_raw[..., 0].amax(dim=1).sub(endpoints_raw[..., 0].amin(dim=1)).cpu().tolist()
        )
        scalar["safe_longitudinal_range"].extend(
            endpoints_safe[..., 0].amax(dim=1).sub(endpoints_safe[..., 0].amin(dim=1)).cpu().tolist()
        )
        scalar["raw_lateral_range"].extend(
            endpoints_raw[..., 1].amax(dim=1).sub(endpoints_raw[..., 1].amin(dim=1)).cpu().tolist()
        )
        scalar["safe_lateral_range"].extend(
            endpoints_safe[..., 1].amax(dim=1).sub(endpoints_safe[..., 1].amin(dim=1)).cpu().tolist()
        )
        scalar["feasible_lane_count"].extend(_lane_count(batch, endpoints_raw, feasible))

        raw_np = endpoints_raw.cpu().numpy()
        safe_np = endpoints_safe.cpu().numpy()
        feasible_np = feasible.cpu().numpy()
        raw_order = torch.argsort(probability, dim=-1, descending=True).cpu().numpy()
        safe_order = torch.argsort(safe_probability, dim=-1, descending=True).cpu().numpy()
        for row in range(bs):
            all_valid = np.ones(modes, dtype=bool)
            scalar["raw_distinct"].append(
                _greedy_distinct(raw_np[row], all_valid, raw_order[row], 2.0)
            )
            scalar["safe_distinct"].append(
                _greedy_distinct(safe_np[row], all_valid, safe_order[row], 2.0)
            )
            scalar["feasible_distinct"].append(
                _greedy_distinct(raw_np[row], feasible_np[row], raw_order[row], 2.0)
            )
            valid_idx = np.flatnonzero(feasible_np[row])
            if len(valid_idx) >= 2:
                points = endpoints_raw[row, valid_idx]
                distances = torch.cdist(points, points)
                mask = torch.triu(
                    torch.ones(len(valid_idx), len(valid_idx), dtype=torch.bool), diagonal=1
                )
                scalar["feasible_endpoint"].append(float(distances[mask].mean()))
                scalar["feasible_pairwise"].append(float(feasible_sum[row].mean()))
                scalar["feasible_longitudinal_range"].append(
                    float(points[:, 0].max() - points[:, 0].min())
                )
                scalar["feasible_lateral_range"].append(
                    float(points[:, 1].max() - points[:, 1].min())
                )

    def means(prefix: dict[str, list[float]]) -> dict[str, float]:
        return {
            key: float(np.mean(values)) if values else 0.0
            for key, values in prefix.items()
        }

    p_raw = raw_usage / max(raw_usage.sum(), 1)
    p_safe = safe_usage / max(safe_usage.sum(), 1)
    usage_entropy_raw = -float(np.sum(p_raw[p_raw > 0] * np.log(p_raw[p_raw > 0]))) / math.log(model.n_modes)
    usage_entropy_safe = -float(np.sum(p_safe[p_safe > 0] * np.log(p_safe[p_safe > 0]))) / math.log(model.n_modes)
    summary = means(scalar)
    summary.update({
        "scenes": total,
        "modes": model.n_modes,
        "mean_raw_feasible_count": float(np.dot(feasible_hist, np.arange(model.n_modes + 1)) / max(total, 1)),
        "scenes_with_no_feasible_candidate_rate": float(feasible_hist[0] / max(total, 1)),
        "scenes_with_at_least_3_feasible_rate": float(feasible_hist[3:].sum() / max(total, 1)),
        "scenes_with_feasible_pair_rate": float(feasible_time_scenes / max(total, 1)),
        "raw_mode_usage_entropy": usage_entropy_raw,
        "safe_mode_usage_entropy": usage_entropy_safe,
        "raw_mode_usage": raw_usage.tolist(),
        "safe_mode_usage": safe_usage.tolist(),
        "feasible_count_histogram": feasible_hist.tolist(),
    })
    curves = {
        "time_s": (np.arange(1, model.t_out + 1) * dt).tolist(),
        "raw_pairwise_m": (time_raw / total).cpu().tolist(),
        "safe_pairwise_m": (time_safe / total).cpu().tolist(),
        "feasible_pairwise_m": (
            time_feasible / max(feasible_time_scenes, 1)
        ).cpu().tolist() if time_feasible is not None else [0.0] * model.t_out,
    }
    metrics = {
        "raw_accuracy": {key: value / total for key, value in raw_metric_acc.items()},
        "safe_accuracy": {key: value / total for key, value in safe_metric_acc.items()},
        "diversity": summary,
    }
    return metrics, curves


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--ckpt", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS, default="math")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--rerank-strength", type=float, default=4.0)
    parser.add_argument(
        "--soft-rerank", action="store_true",
        help="adjust candidate probabilities without duplicating valid trajectories",
    )
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    configure_attention_backend(args.attention_backend)
    device = _device() if args.device == "auto" else torch.device(args.device)
    ds = SceneDataset(build_cache(cfg, force=False), args.split)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    dt = 1.0 / float(ds.meta.get("fps", cfg.window.target_fps))
    model = load_model_from_ckpt(args.ckpt, device)
    metrics, curves = evaluate(
        model, loader, device, dt, rerank_strength=args.rerank_strength,
        hard_filter=not args.soft_rerank,
    )
    report = {"checkpoint": str(args.ckpt), "split": args.split, **metrics, "curves": curves}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    plot_report(metrics, curves, args.output.with_suffix(".png"))
    print(json.dumps(metrics, indent=2))
    print("wrote", args.output)
    print("wrote", args.output.with_suffix(".png"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
