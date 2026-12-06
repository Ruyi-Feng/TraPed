"""Evaluate the analytical constant-velocity baseline without a checkpoint."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from trapred.config import load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.eval.metrics import cv_metrics
from trapred.models.mat import constant_velocity
from trapred.train import _device, _move


class ConstantVelocityModel(torch.nn.Module):
    """Adapter that exposes CV through the same fixed-K evaluation interface."""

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


@torch.no_grad()
def evaluate_cv(loader, device: torch.device, t_out: int, dt: float) -> dict:
    totals: dict[str, float] = {}
    count = 0
    for batch in loader:
        batch = _move(batch, device)
        pred = constant_velocity(batch["agents"], t_out, dt)
        metrics = cv_metrics(pred, batch["future"], batch["future_valid"])
        size = int(batch["future"].size(0))
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value) * size
        count += size
    raw = {key: value / max(count, 1) for key, value in totals.items()}
    return {
        "minADE": raw["cvADE"], "minFDE": raw["cvFDE"],
        "mlADE": raw["cvADE"], "mlFDE": raw["cvFDE"],
        "MR2": raw["cvMR2"], "MR5": raw["cvMR5"],
        **raw,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--split", choices=("train", "val", "test"), default="test")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    cache_dir = build_cache(cfg, force=False)
    device = _device()
    ds = SceneDataset(cache_dir, args.split)
    t_out = int(ds.meta["t_out"])
    dt = 1.0 / float(ds.meta.get("fps", cfg.window.target_fps))
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False)
    metrics = evaluate_cv(loader, device, t_out, dt)
    metrics["by_site"] = {}
    sites = sorted({
        row.get("site", "") for row in ds.meta.get("rows", [])
        if row.get("split") == args.split and row.get("site", "")
    })
    for site in sites:
        site_ds = SceneDataset(cache_dir, args.split, site=site)
        site_loader = DataLoader(site_ds, batch_size=args.batch_size, shuffle=False)
        metrics["by_site"][site] = evaluate_cv(site_loader, device, t_out, dt)

    output = args.output or cfg.out_path / f"metrics_{args.split}_cv.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    print("metrics ->", output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
