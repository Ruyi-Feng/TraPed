"""Evaluate checkpoints on geometry-confirmed merge cases from one data split.

The default ``event`` selection keeps one representative sliding window for
each physical merge event, preventing long merges from being counted many
times.  ``window`` selection is also available for an exhaustive window-level
diagnostic.
"""
from __future__ import annotations

import argparse
import csv
import json
import re
from collections import defaultdict
from pathlib import Path

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from trapred.config import load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.eval.lane_action_geometry import lane_action_geometry
from trapred.models.attention import ATTENTION_BACKENDS, configure_attention_backend
from trapred.models.factory import load_model_from_ckpt
from trapred.models.mat import constant_velocity
from trapred.train import _device, evaluate_loader


class ConstantVelocityModel(torch.nn.Module):
    """Expose constant velocity through the common multimodal interface."""

    def __init__(self, t_out: int, dt: float) -> None:
        super().__init__()
        self.t_out = int(t_out)
        self.dt = float(dt)

    def forward(self, batch: dict) -> dict:
        traj = constant_velocity(batch["agents"], self.t_out, self.dt).unsqueeze(1)
        return {
            "traj": traj,
            "scale": torch.ones_like(traj),
            "pi": traj.new_zeros(traj.size(0), 1),
        }


def _representative(rows: list[dict], ds: SceneDataset) -> dict:
    midpoint = ds.future.shape[1] / 2.0
    # Prefer a transition near the middle so the selected window contains both
    # the approach to the merge and enough post-merge ground truth.
    chosen = min(
        rows,
        key=lambda row: (abs(row["switch_step"] - midpoint), -row["score"]),
    )
    result = dict(chosen)
    result["overlapping_window_count"] = len(rows)
    return result


def select_merge_cases(
    ds: SceneDataset,
    *,
    selection_unit: str = "event",
    event_gap_steps: int = 80,
    show_progress: bool = False,
) -> list[dict]:
    """Select only GT merges; explicitly exclude lane changes and diverges."""
    if selection_unit not in {"event", "window"}:
        raise ValueError("selection_unit must be 'event' or 'window'")
    if event_gap_steps < 0:
        raise ValueError("event_gap_steps must be non-negative")

    candidates: list[dict] = []
    indices = tqdm(
        range(len(ds)),
        desc="select merge cases",
        unit="window",
        disable=not show_progress,
    )
    for sample_index in indices:
        geometry = lane_action_geometry(ds[sample_index])
        if geometry is None or geometry["action_type"] != "merge":
            continue
        metadata = dict(ds.rows[ds.index[sample_index]])
        event_step = int(metadata.get("t_last", 0)) + int(geometry["switch_step"])
        candidates.append({
            "sample_index": sample_index,
            "metadata": metadata,
            "event_step": event_step,
            **geometry,
        })

    if selection_unit == "window":
        selected = []
        for row in candidates:
            item = dict(row)
            item["overlapping_window_count"] = 1
            selected.append(item)
    else:
        grouped: dict[tuple[str, str, int], list[dict]] = defaultdict(list)
        for row in candidates:
            metadata = row["metadata"]
            key = (
                str(metadata.get("site", "")),
                str(metadata.get("csv", "")),
                int(metadata.get("ego_id", -1)),
            )
            grouped[key].append(row)

        selected = []
        for rows in grouped.values():
            rows.sort(key=lambda row: row["event_step"])
            cluster = [rows[0]]
            for row in rows[1:]:
                if row["event_step"] - cluster[-1]["event_step"] <= event_gap_steps:
                    cluster.append(row)
                else:
                    selected.append(_representative(cluster, ds))
                    cluster = [row]
            selected.append(_representative(cluster, ds))

    selected.sort(key=lambda row: (
        row["metadata"].get("site", ""),
        row["metadata"].get("csv", ""),
        int(row["metadata"].get("ego_id", -1)),
        row["event_step"],
    ))
    for case_id, row in enumerate(selected, 1):
        row["case_id"] = case_id
    return selected


def parse_model_specs(specs: list[str]) -> dict[str, Path]:
    models: dict[str, Path] = {}
    for text in specs:
        name, separator, path = text.partition("=")
        name = name.strip()
        path = path.strip()
        if not separator or not name or not path:
            raise ValueError(f"invalid model specification {text!r}; expected NAME=CHECKPOINT")
        if name in models:
            raise ValueError(f"duplicate model name {name!r}")
        models[name] = Path(path)
    return models


def _safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", name).strip("._") or "model"


def _loader(ds: SceneDataset, indices: list[int], batch_size: int) -> DataLoader:
    return DataLoader(
        Subset(ds, indices),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )


def evaluate_subsets(
    model: torch.nn.Module,
    ds: SceneDataset,
    selected: list[dict],
    device: torch.device,
    dt: float,
    batch_size: int,
) -> dict:
    overall_indices = [int(row["sample_index"]) for row in selected]
    result = {
        "overall": evaluate_loader(
            model, _loader(ds, overall_indices, batch_size), device, dt
        ),
        "by_site": {},
    }
    sites = sorted({str(row["metadata"].get("site", "")) for row in selected})
    for site in sites:
        indices = [
            int(row["sample_index"])
            for row in selected
            if str(row["metadata"].get("site", "")) == site
        ]
        result["by_site"][site] = evaluate_loader(
            model, _loader(ds, indices, batch_size), device, dt
        )
    return result


def _write_manifest(path: Path, selected: list[dict]) -> None:
    geometry_fields = (
        "case_id", "sample_index", "event_step", "switch_step", "switch_x",
        "switch_y", "lateral_shift", "source_token", "target_token",
        "source_start_distance", "target_end_distance", "start_lane_margin",
        "end_lane_margin", "backward_lane_separation",
        "forward_lane_separation", "convergence", "score",
        "overlapping_window_count",
    )
    fields = ["site", "csv", "ego_id", "start_frame", "t_last", *geometry_fields]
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
                **{field: row[field] for field in geometry_fields},
            })


def _summary_rows(results: dict) -> list[dict]:
    rows = []
    for model_name, model_result in results.items():
        rows.append({"model": model_name, "site": "ALL", **model_result["overall"]})
        for site, metrics in model_result["by_site"].items():
            rows.append({"model": model_name, "site": site, **metrics})
    return rows


def _write_summary(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--model", action="append", default=[], metavar="NAME=CHECKPOINT")
    parser.add_argument("--include-cv", action="store_true")
    parser.add_argument("--selection-unit", choices=("event", "window"), default="event")
    parser.add_argument("--event-gap-steps", type=int, default=80)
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
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive")
    if args.event_gap_steps < 0:
        parser.error("--event-gap-steps must be non-negative")
    missing = [str(path) for path in model_paths.values() if not path.is_file()]
    if missing:
        parser.error("missing checkpoint(s):\n  " + "\n  ".join(missing))

    configure_attention_backend(args.attention_backend)
    cfg = load_config(args.config)
    ds = SceneDataset(build_cache(cfg, force=False), args.split)
    selected = select_merge_cases(
        ds,
        selection_unit=args.selection_unit,
        event_gap_steps=args.event_gap_steps,
        show_progress=True,
    )
    if not selected:
        raise RuntimeError(
            f"no geometry-confirmed merge cases found in the {args.split} split"
        )

    device = _device() if args.device == "auto" else torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("--device cuda requested, but CUDA is unavailable")
    dt = 1.0 / float(ds.meta.get("fps", cfg.window.target_fps))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    _write_manifest(args.output_dir / "merge_cases.csv", selected)

    models: list[tuple[str, Path | None]] = list(model_paths.items())
    if args.include_cv:
        if "CV" in model_paths:
            parser.error("model name 'CV' is reserved when --include-cv is used")
        models.append(("CV", None))

    results = {}
    checkpoints = {}
    for name, checkpoint in models:
        print(f"evaluating {name} on {len(selected)} merge cases", flush=True)
        model = (
            ConstantVelocityModel(ds.future.shape[1], dt).to(device)
            if checkpoint is None
            else load_model_from_ckpt(checkpoint, device)
        )
        metrics = evaluate_subsets(
            model, ds, selected, device, dt, args.batch_size
        )
        results[name] = metrics
        checkpoints[name] = "analytical constant velocity" if checkpoint is None else str(checkpoint)
        (args.output_dir / f"metrics_merge_{_safe_name(name)}.json").write_text(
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
        "selection_unit": args.selection_unit,
        "selection_definition": (
            "Ground-truth future changes from a source centreline to a destination "
            "centreline whose separation decreases in the ego-forward direction. "
            "Parallel lane changes, diverges/exits, ambiguous transitions, and samples "
            "without adequate local centreline geometry are excluded. In event mode, "
            "overlapping windows are clustered per site/recording/ego and the window "
            "whose transition is nearest the prediction-horizon midpoint is retained."
        ),
        "event_gap_steps": args.event_gap_steps if args.selection_unit == "event" else None,
        "target_fps": float(ds.meta.get("fps", cfg.window.target_fps)),
        "prediction_protocol": "raw model scores; no safety reranking",
        "merge_count": len(selected),
        "merge_count_by_site": site_counts,
        "checkpoints": checkpoints,
        "results": results,
    }
    (args.output_dir / "merge_only_report.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    _write_summary(args.output_dir / "merge_only_summary.csv", _summary_rows(results))
    print(json.dumps(report, indent=2), flush=True)
    print(f"merge-only results -> {args.output_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
