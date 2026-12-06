"""Evaluate MAT and trajectory predictors on all GT ramp merge/diverge events.

The source data does not label roads as ``ramp`` or ``mainline``.  We therefore
use the map topology visible to the model: a GT lane transition between two
centre lines that converge forward is an on-ramp merge; one that diverges
forward is an off-ramp exit.  Parallel centre-line transitions are ordinary
lane changes and are excluded.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from trapred.config import load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.eval.metrics import _masked_ade_fde
from trapred.eval.lane_action_geometry import lane_action_geometry
from trapred.models.attention import ATTENTION_BACKENDS, configure_attention_backend
from trapred.models.constraints import trajectory_constraint_terms
from trapred.models.factory import load_model_from_ckpt
from trapred.train import _device


def select_events(ds: SceneDataset, event_gap_frames: int) -> list[dict]:
    """Keep one transition-centred window for each physical ramp event."""
    candidates = []
    for sample_index in range(len(ds)):
        geometry = lane_action_geometry(ds[sample_index])
        if geometry is None or geometry["action_type"] not in ("merge", "diverge"):
            continue
        meta = dict(ds.rows[ds.index[sample_index]])
        clock = int(meta.get("t_last", meta.get("start_frame", 0))) + int(geometry["switch_step"])
        candidates.append({"sample_index": sample_index, "metadata": meta,
                           "event_clock": clock, **geometry})

    grouped: dict[tuple[str, str, int, str], list[dict]] = defaultdict(list)
    for row in candidates:
        meta = row["metadata"]
        grouped[(str(meta.get("site", "")), str(meta.get("csv", "")),
                 int(meta.get("ego_id", -1)), row["action_type"])].append(row)

    selected = []
    for rows in grouped.values():
        rows.sort(key=lambda row: row["event_clock"])
        cluster = [rows[0]]
        for row in rows[1:]:
            if row["event_clock"] - cluster[-1]["event_clock"] <= event_gap_frames:
                cluster.append(row)
            else:
                selected.append(_representative(cluster, ds))
                cluster = [row]
        selected.append(_representative(cluster, ds))
    selected.sort(key=lambda row: (row["metadata"].get("site", ""),
                                   row["action_type"], row["event_clock"]))
    for case, row in enumerate(selected, 1):
        row["case"] = case
    return selected


def _representative(rows: list[dict], ds: SceneDataset) -> dict:
    midpoint = ds.future.shape[1] / 2.0
    # A transition at the middle of the horizon supplies both pre- and
    # post-transition GT while avoiding duplicate sliding-window samples.
    return min(rows, key=lambda row: (abs(row["switch_step"] - midpoint), -row["score"]))


def _stack(ds: SceneDataset, rows: list[dict], device: torch.device) -> dict:
    items = [ds[row["sample_index"]] for row in rows]
    return {key: torch.stack([item[key] for item in items]).to(device) for key in items[0]}


@torch.no_grad()
def evaluate(model, ds: SceneDataset, rows: list[dict], device: torch.device, dt: float, batch_size: int) -> list[dict]:
    output = []
    for start in range(0, len(rows), batch_size):
        batch_rows = rows[start:start + batch_size]
        batch = _stack(ds, batch_rows, device)
        prediction = model(batch)
        terms = trajectory_constraint_terms(prediction["traj"], batch, dt)
        traj = prediction["traj"].float().cpu().numpy()
        probability = prediction["pi"].float().cpu().numpy()
        gt = batch["future"].cpu().numpy()
        valid = (batch["future_valid"].cpu().numpy() > 0.5).astype(np.float64)
        ade, fde = _masked_ade_fde(traj, gt, valid)
        selected = probability.argmax(axis=1)
        oracle = ade.argmin(axis=1)
        feasible = terms["feasible"].cpu().numpy()
        for i, row in enumerate(batch_rows):
            output.append({
                "case": row["case"], "action": row["action_type"],
                "site": row["metadata"].get("site", ""),
                "csv": row["metadata"].get("csv", ""),
                "ego_id": int(row["metadata"].get("ego_id", -1)),
                "start_frame": int(row["metadata"].get("start_frame", -1)),
                "switch_step": int(row["switch_step"]),
                "convergence": float(row["convergence"]),
                "mlADE": float(ade[i, selected[i]]), "mlFDE": float(fde[i, selected[i]]),
                "minADE": float(ade[i, oracle[i]]), "minFDE": float(fde[i, oracle[i]]),
                "selectionGapADE": float(ade[i, selected[i]] - ade[i, oracle[i]]),
                "selectionGapFDE": float(fde[i, selected[i]] - fde[i, oracle[i]]),
                "oracleSelected": bool(selected[i] == oracle[i]),
                "candidateFeasibleRate": float(feasible[i].mean()),
                "selectedFeasible": bool(feasible[i, selected[i]]),
            })
    return output


def summarize(rows: list[dict]) -> dict:
    scalar = ("mlADE", "mlFDE", "minADE", "minFDE", "selectionGapADE",
              "selectionGapFDE", "candidateFeasibleRate", "selectedFeasible", "oracleSelected")
    def aggregate(subset: list[dict]) -> dict:
        return {"count": len(subset), **{key: float(np.mean([r[key] for r in subset])) for key in scalar}}
    return {
        "overall": aggregate(rows),
        "by_action": {action: aggregate([r for r in rows if r["action"] == action])
                      for action in ("merge", "diverge") if any(r["action"] == action for r in rows)},
        "by_site": {site: aggregate([r for r in rows if r["site"] == site])
                    for site in sorted({r["site"] for r in rows})},
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--model", action="append", required=True, metavar="NAME=CHECKPOINT")
    parser.add_argument("--event-gap-frames", type=int, default=80)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--attention-backend", choices=ATTENTION_BACKENDS, default="math")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args(argv)
    model_paths = {}
    for text in args.model:
        name, sep, path = text.partition("=")
        if not sep or not name or not path:
            parser.error("--model must have the form NAME=CHECKPOINT")
        model_paths[name] = Path(path)

    configure_attention_backend(args.attention_backend)
    cfg = load_config(args.config)
    ds = SceneDataset(build_cache(cfg, force=False), args.split)
    selected = select_events(ds, args.event_gap_frames)
    if not selected:
        raise RuntimeError("no geometry-defined ramp merge/diverge events found")
    device = _device() if args.device == "auto" else torch.device(args.device)
    dt = 1.0 / float(ds.meta.get("fps", cfg.window.target_fps))
    report = {
        "split": args.split,
        "selection_definition": (
            "GT transitions between two local centre lines are retained only when the lines "
            "topologically converge forward (ramp-to-mainline merge) or diverge forward "
            "(mainline-to-ramp exit). Parallel lane changes are excluded. One window with "
            "the transition closest to the horizon midpoint represents each ego event."
        ),
        "event_count": len(selected),
        "event_counts": {action: sum(r["action_type"] == action for r in selected)
                         for action in ("merge", "diverge")},
        "models": {},
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    event_columns = ("case", "action_type", "sample_index", "event_clock", "switch_step", "convergence",
                     "lateral_shift", "source_start_distance", "target_end_distance")
    with (args.output_dir / "ramp_transition_events.csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=["site", "csv", "ego_id", "start_frame", *event_columns])
        writer.writeheader()
        for row in selected:
            writer.writerow({"site": row["metadata"].get("site", ""), "csv": row["metadata"].get("csv", ""),
                             "ego_id": row["metadata"].get("ego_id", ""), "start_frame": row["metadata"].get("start_frame", ""),
                             **{key: row[key] for key in event_columns}})
    for name, checkpoint in model_paths.items():
        model = load_model_from_ckpt(checkpoint, device)
        case_metrics = evaluate(model, ds, selected, device, dt, args.batch_size)
        report["models"][name] = {"checkpoint": str(checkpoint), "summary": summarize(case_metrics)}
        with (args.output_dir / f"{name}_ramp_transition_cases.csv").open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(case_metrics[0]))
            writer.writeheader(); writer.writerows(case_metrics)
    (args.output_dir / "ramp_transition_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
