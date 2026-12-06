"""Evaluate checkpoints on observation-defined congested test samples.

Congestion is identified only from positions in the observed history.  This
avoids using future labels and avoids relying on precomputed velocity/accel
features when constructing the evaluation subset.
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from trapred.config import load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.data.windows import IDX_VALID
from trapred.eval.evaluate_merge_only import (
    ConstantVelocityModel,
    _safe_name,
    _summary_rows,
    _write_summary,
    evaluate_subsets,
    parse_model_specs,
)
from trapred.models.attention import ATTENTION_BACKENDS, configure_attention_backend
from trapred.models.factory import load_model_from_ckpt
from trapred.train import _device


def _observed_speed(
    positions: np.ndarray,
    valid: np.ndarray,
    dt: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Return interval speeds and their validity from observed positions."""
    speed = np.linalg.norm(np.diff(positions, axis=-2), axis=-1) / dt
    pair_valid = valid[..., 1:] & valid[..., :-1]
    return speed, pair_valid


def congestion_diagnostics(
    item: dict,
    *,
    dt: float,
    ego_history_seconds: float = 3.0,
    local_history_seconds: float = 1.0,
    radius_m: float = 50.0,
    max_ego_mean_speed_mps: float = 8.0,
    max_ego_p90_speed_mps: float = 10.0,
    max_local_median_speed_mps: float = 8.0,
    slow_speed_mps: float = 10.0,
    min_slow_fraction: float = 0.60,
    min_neighbors: int = 3,
) -> dict | None:
    """Return observation-only congestion diagnostics when all criteria pass."""
    if dt <= 0.0:
        raise ValueError("dt must be positive")
    agents = item["agents"].numpy()
    history_length = agents.shape[1]
    ego_intervals = min(
        history_length - 1, max(1, int(round(ego_history_seconds / dt)))
    )
    local_intervals = min(
        history_length - 1, max(1, int(round(local_history_seconds / dt)))
    )

    ego = agents[0, -(ego_intervals + 1):]
    ego_speed, ego_pair_valid = _observed_speed(
        ego[:, :2], ego[:, IDX_VALID] > 0.5, dt
    )
    ego_valid_speed = ego_speed[ego_pair_valid]
    minimum_ego_intervals = max(2, int(np.ceil(0.8 * ego_intervals)))
    if len(ego_valid_speed) < minimum_ego_intervals:
        return None
    ego_mean_speed = float(np.mean(ego_valid_speed))
    ego_p90_speed = float(np.quantile(ego_valid_speed, 0.90))

    local_history = agents[:, -(local_intervals + 1):]
    actor_speed, actor_pair_valid = _observed_speed(
        local_history[..., :2], local_history[..., IDX_VALID] > 0.5, dt
    )
    actor_interval_count = actor_pair_valid.sum(axis=1)
    minimum_local_intervals = max(2, int(np.ceil(0.5 * local_intervals)))
    actor_speed_sum = np.where(actor_pair_valid, actor_speed, 0.0).sum(axis=1)
    actor_mean_speed = actor_speed_sum / np.maximum(actor_interval_count, 1)

    last = agents[:, -1]
    current_valid = last[:, IDX_VALID] > 0.5
    current_distance = np.linalg.norm(last[:, :2], axis=1)
    local = (
        current_valid
        & (current_distance <= radius_m)
        & (actor_interval_count >= minimum_local_intervals)
    )
    # Slot zero is the ego.  Congestion additionally requires enough nearby
    # vehicles so a single slow or stopping vehicle is not mislabeled.
    neighbor_count = int(local[1:].sum())
    if neighbor_count < min_neighbors or not local[0]:
        return None
    local_speeds = actor_mean_speed[local]
    local_median_speed = float(np.median(local_speeds))
    slow_fraction = float(np.mean(local_speeds <= slow_speed_mps))

    accepted = (
        ego_mean_speed <= max_ego_mean_speed_mps
        and ego_p90_speed <= max_ego_p90_speed_mps
        and local_median_speed <= max_local_median_speed_mps
        and slow_fraction >= min_slow_fraction
    )
    if not accepted:
        return None
    return {
        "ego_mean_speed_mps": ego_mean_speed,
        "ego_p90_speed_mps": ego_p90_speed,
        "local_median_speed_mps": local_median_speed,
        "slow_vehicle_fraction": slow_fraction,
        "neighbor_count": neighbor_count,
    }


def select_congested_cases(
    ds: SceneDataset,
    *,
    dt: float,
    show_progress: bool = False,
    **criteria,
) -> list[dict]:
    if show_progress:
        from tqdm import tqdm
        indices = tqdm(range(len(ds)), desc="select congested cases", unit="sample")
    else:
        indices = range(len(ds))
    selected = []
    for sample_index in indices:
        diagnostics = congestion_diagnostics(ds[sample_index], dt=dt, **criteria)
        if diagnostics is None:
            continue
        selected.append({
            "case_id": len(selected) + 1,
            "sample_index": sample_index,
            "metadata": dict(ds.rows[ds.index[sample_index]]),
            **diagnostics,
        })
    return selected


def _write_manifest(path: Path, selected: list[dict]) -> None:
    diagnostics = (
        "case_id", "sample_index", "ego_mean_speed_mps", "ego_p90_speed_mps",
        "local_median_speed_mps", "slow_vehicle_fraction", "neighbor_count",
    )
    fields = ["site", "csv", "ego_id", "start_frame", "t_last", *diagnostics]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for row in selected:
            metadata = row["metadata"]
            writer.writerow({
                "site": metadata.get("site", ""),
                "csv": metadata.get("csv", ""),
                "ego_id": metadata.get("ego_id", ""),
                "start_frame": metadata.get("start_frame", ""),
                "t_last": metadata.get("t_last", ""),
                **{key: row[key] for key in diagnostics},
            })


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--include-cv", action="store_true")
    parser.add_argument("--ego-history-seconds", type=float, default=3.0)
    parser.add_argument("--local-history-seconds", type=float, default=1.0)
    parser.add_argument("--radius-m", type=float, default=50.0)
    parser.add_argument("--max-ego-mean-speed-mps", type=float, default=8.0)
    parser.add_argument("--max-ego-p90-speed-mps", type=float, default=10.0)
    parser.add_argument("--max-local-median-speed-mps", type=float, default=8.0)
    parser.add_argument("--slow-speed-mps", type=float, default=10.0)
    parser.add_argument("--min-slow-fraction", type=float, default=0.60)
    parser.add_argument("--min-neighbors", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS, default="math")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)

    try:
        model_paths = parse_model_specs(args.model)
    except ValueError as exc:
        parser.error(str(exc))
    if not model_paths and not args.include_cv:
        parser.error("provide at least one --model or use --include-cv")
    if args.include_cv and "CV" in model_paths:
        parser.error("model name 'CV' is reserved when --include-cv is used")
    missing = [str(path) for path in model_paths.values() if not path.is_file()]
    if missing:
        parser.error("missing checkpoint(s):\n  " + "\n  ".join(missing))
    positive = {
        "--batch-size": args.batch_size,
        "--ego-history-seconds": args.ego_history_seconds,
        "--local-history-seconds": args.local_history_seconds,
        "--radius-m": args.radius_m,
        "--max-ego-mean-speed-mps": args.max_ego_mean_speed_mps,
        "--max-ego-p90-speed-mps": args.max_ego_p90_speed_mps,
        "--max-local-median-speed-mps": args.max_local_median_speed_mps,
        "--slow-speed-mps": args.slow_speed_mps,
    }
    for option, value in positive.items():
        if value <= 0:
            parser.error(f"{option} must be positive")
    if args.min_neighbors < 0:
        parser.error("--min-neighbors must be non-negative")
    if not 0.0 <= args.min_slow_fraction <= 1.0:
        parser.error("--min-slow-fraction must be in [0, 1]")

    cfg = load_config(args.config)
    ds = SceneDataset(build_cache(cfg, force=False), args.split)
    dt = 1.0 / float(ds.meta.get("fps", cfg.window.target_fps))
    criteria = {
        "ego_history_seconds": args.ego_history_seconds,
        "local_history_seconds": args.local_history_seconds,
        "radius_m": args.radius_m,
        "max_ego_mean_speed_mps": args.max_ego_mean_speed_mps,
        "max_ego_p90_speed_mps": args.max_ego_p90_speed_mps,
        "max_local_median_speed_mps": args.max_local_median_speed_mps,
        "slow_speed_mps": args.slow_speed_mps,
        "min_slow_fraction": args.min_slow_fraction,
        "min_neighbors": args.min_neighbors,
    }
    selected = select_congested_cases(
        ds, dt=dt, show_progress=True, **criteria
    )
    if not selected:
        raise RuntimeError(
            f"no observation-defined congested samples found in the {args.split} split"
        )

    configure_attention_backend(args.attention_backend)
    device = _device() if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(args.output_dir / "congested_cases.csv", selected)

    models: list[tuple[str, Path | None]] = list(model_paths.items())
    if args.include_cv:
        models.append(("CV", None))
    results = {}
    checkpoints = {}
    for name, checkpoint in models:
        print(f"evaluating {name} on {len(selected)} congested samples", flush=True)
        model = (
            ConstantVelocityModel(ds.future.shape[1], dt).to(device)
            if checkpoint is None
            else load_model_from_ckpt(checkpoint, device)
        )
        metrics = evaluate_subsets(
            model, ds, selected, device, dt, args.batch_size
        )
        results[name] = metrics
        checkpoints[name] = (
            "analytical constant velocity" if checkpoint is None else str(checkpoint)
        )
        (args.output_dir / f"metrics_congested_{_safe_name(name)}.json").write_text(
            json.dumps(metrics, indent=2), encoding="utf-8"
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    site_counts = {
        site: sum(row["metadata"].get("site", "") == site for row in selected)
        for site in sorted({row["metadata"].get("site", "") for row in selected})
    }
    report = {
        "split": args.split,
        "selection_unit": "ego-window sample",
        "selection_definition": (
            "Congestion is selected using observed positions only: persistent low "
            "ego speed over the final observation interval, enough locally observed "
            "neighbors, low local median speed, and a minimum fraction of locally "
            "slow vehicles. Future trajectories are not used for selection."
        ),
        "speed_source": "finite differences of observed xy positions",
        "target_fps": float(ds.meta.get("fps", cfg.window.target_fps)),
        "criteria": criteria,
        "congested_count": len(selected),
        "congested_count_by_site": site_counts,
        "prediction_protocol": "raw model scores; no safety reranking",
        "checkpoints": checkpoints,
        "results": results,
    }
    (args.output_dir / "congested_only_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_summary(
        args.output_dir / "congested_only_summary.csv", _summary_rows(results)
    )
    print(json.dumps(report, indent=2), flush=True)
    print(f"congested-only results -> {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
