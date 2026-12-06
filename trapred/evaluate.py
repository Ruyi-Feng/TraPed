"""Evaluate a checkpoint on val/test and write qualitative plots."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from fig.trajectories.evaluation_samples import plot_samples
from trapred.ablations import ABLATION_PROFILES, ablation_run_name
from trapred.config import load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.models.factory import ARCHES, ckpt_path, load_model_from_ckpt
from trapred.models.attention import ATTENTION_BACKENDS, configure_attention_backend
from trapred.train import _device, _move, evaluate_loader


def load_model(ckpt_file: Path, device: torch.device):
    return load_model_from_ckpt(ckpt_file, device)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, default=Path("configs/expresswayA_sample.yaml"))
    parser.add_argument("--ckpt", type=Path, default=None)
    parser.add_argument("--arch", choices=ARCHES, default="mat")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--run-name", default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument(
        "--attention-backend", choices=ATTENTION_BACKENDS, default="math",
        help="evaluation defaults to the stable math backend on Windows CUDA",
    )
    parser.add_argument(
        "--disable-mha-fastpath", action="store_true",
        help=(
            "disable the fused Transformer inference fast path; useful as a "
            "fallback after a Windows CUDA process crash"
        ),
    )
    parser.add_argument("--ablation", choices=tuple(ABLATION_PROFILES), default=None)
    args = parser.parse_args(argv)
    if args.ablation is not None and args.arch != "mat_cvae":
        parser.error("--ablation requires --arch mat_cvae")

    cfg = load_config(args.config)
    if args.batch_size is not None:
        cfg.train.batch_size = args.batch_size
    device = _device()
    configure_attention_backend(args.attention_backend)
    if args.disable_mha_fastpath:
        torch.backends.mha.set_fastpath_enabled(False)
    cache_dir = build_cache(cfg, force=False)
    run_name = args.run_name
    if run_name is None and args.ablation is not None:
        run_name = ablation_run_name(args.ablation)
    out_dir = cfg.out_path / run_name if run_name else cfg.out_path
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt = args.ckpt or ckpt_path(out_dir, args.arch)
    model = load_model(ckpt, device)
    ds = SceneDataset(cache_dir, args.split)
    loader = DataLoader(ds, batch_size=cfg.train.batch_size, shuffle=False)
    dt = 1.0 / float(ds.meta.get("fps", cfg.window.target_fps))
    metrics = evaluate_loader(model, loader, device, dt)
    metrics["by_site"] = {}
    split_sites = sorted({
        row.get("site", "") for row in ds.meta.get("rows", [])
        if row.get("split") == args.split and row.get("site", "")
    })
    for site in split_sites:
        site_ds = SceneDataset(cache_dir, args.split, site=site)
        site_loader = DataLoader(
            site_ds, batch_size=cfg.train.batch_size, shuffle=False
        )
        metrics["by_site"][site] = evaluate_loader(
            model, site_loader, device, dt
        )
    out_json = out_dir / f"metrics_{args.split}_{args.arch}.json"
    out_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(json.dumps(metrics, indent=2))
    plot_path = out_dir / f"qual_{args.split}_{args.arch}.png"
    plot_samples(model, ds, plot_path, device)
    print("plots ->", plot_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
