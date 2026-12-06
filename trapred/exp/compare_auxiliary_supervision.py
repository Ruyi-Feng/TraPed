"""Matched Oracle Top-3, aWTA and WTA-only regression experiment.

This adapts aWTA assignment ONLY to the auxiliary geometric loss. The winner
NLL/regression and scorer objectives remain active. It is not a reproduction
of replacing every WTA objective in the original aWTA paper.
The wta arm disables auxiliary candidate regression while preserving all
shared scorer and diversity objectives.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys

from trapred.config import load_config


REPO = Path(__file__).resolve().parents[2]
METRICS = (
    "minADE", "minFDE", "mlADE", "mlFDE", "top3ADE", "top3FDE",
    "selectionGapADE", "selectionGapFDE", "MR2", "MR5",
    "oracleFDEModeRate", "selectedFDERank",
)


def train_arguments(args, method: str, seed: int, run: str) -> list[str]:
    if method not in ("top3", "awta", "wta"):
        raise ValueError(f"Unknown supervision method: {method}")
    attention = getattr(args, "attention_backend", None) or (
        "math" if method == "wta" else "auto"
    )
    # Matched to run_cumulative_top3_loss.ps1. Explicit settings shared by arms.
    common = [
        "-m", "trapred.train", "--config", str(args.config),
        "--arch", "mat_cvae", "--run-name", run, "--seed", str(seed),
        "--epochs", str(args.epochs), "--early-stopping-patience", "0",
        "--batch-size", "4", "--grad-accum", "8", "--num-workers", "0",
        "--amp", "--amp-dtype", "auto", "--attention-backend", attention,
        "--lr", "0.0001", "--weight-decay", "0.0001", "--warmup-epochs", "4",
        "--grad-clip", "0.5", "--d-model", "128", "--nhead", "4",
        "--temporal-layers", "2", "--social-layers", "2",
        "--decoder-layers", "1", "--map-layers", "1",
        "--n-modes", str(args.modes), "--latent-dim", "16", "--dropout", "0.1",
        "--no-latent-prior", "--enhanced-scorer", "--no-structured-intent",
        "--ablation", "full", "--interaction-refinement-scale", "0.0",
        "--selector-feature-profile", "trajectory_only",
        "--endpoint-weight", "2.0", "--regression-weight", "1.0",
        "--winner-fde-weight", "0.5", "--diversity-weight", "0.05",
        "--lateral-diversity-weight", "0.01", "--soft-cls-temp", "1.0",
        "--cls-weight", "0.5", "--confidence-regret-weight", "0.1",
        "--all-mode-regression-weight", "0.0" if method == "wta" else str(args.aux_weight),
        "--all-mode-temperature", "1.0", "--selected-mode-regression-weight", "0.0",
        "--selected-mode-temperature", "0.75", "--pairwise-ranking-weight", "0.0",
        "--pairwise-ranking-temperature", "0.75", "--kl-weight", "0.0",
        "--kl-free-bits", "0.0", "--intent-weight", "0.0", "--style-weight", "0.0",
        "--hypothesis-weight", "0.0", "--structured-diversity-weight", "0.0",
        "--physics-weight", "0.0", "--map-constraint-weight", "0.0",
        "--checkpoint-metric", "reliable",
    ]
    if method in ("top3", "wta"):
        # Keep inactive assignment settings identical to the Top-3 arm so the
        # only changed training argument is its auxiliary regression weight.
        return common + ["--auxiliary-regression", "oracle_topk",
                         "--candidate-loss-topk", "3", "--all-mode-uniform-floor", "0.05"]
    return common + [
        "--auxiliary-regression", "awta", "--candidate-loss-topk", "0",
        "--all-mode-uniform-floor", "0.0",
        "--awta-initial-temperature", str(args.temperature),
        "--awta-decay", str(args.decay),
        "--awta-min-temperature", str(args.min_temperature),
    ]


def invoke(arguments: list[str], log: Path) -> None:
    env = dict(os.environ, PYTHONUTF8="1", PYTHONIOENCODING="utf-8",
               TORCH_SHOW_CPP_STACKTRACES="1")
    with log.open("a", encoding="utf-8") as handle:
        command = [sys.executable, "-X", "faulthandler", "-u", *arguments]
        handle.write(subprocess.list2cmdline(command) + "\n")
        handle.flush()
        with subprocess.Popen(command, cwd=REPO, env=env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                              errors="replace") as process:
            for line in process.stdout:
                print(line, end="", flush=True)
                handle.write(line)
                handle.flush()
            code = process.wait()
            status = f"Process exit code: {code} (0x{code & 0xffffffff:08X})"
            handle.write(status + "\n")
            handle.flush()
            if code:
                raise RuntimeError(f"{status}. See {log}")


def check_manifest(manifest: Path, signature: dict) -> None:
    """Allow only a backend correction in a run that has no training state.

    A failed first launch has config/log files but no checkpoint. Preserve its
    original manifest while recording the corrected runtime arguments. Never
    silently change settings for a partially or fully trained experiment.
    """
    saved = json.loads(manifest.read_text(encoding="utf-8"))
    if saved == signature:
        return
    previous = saved.get("arguments", [])
    current = signature["arguments"]
    if "--attention-backend" in previous and "--attention-backend" in current:
        corrected = list(previous)
        corrected[corrected.index("--attention-backend") + 1] = current[
            current.index("--attention-backend") + 1
        ]
        backend_only = dict(saved, arguments=corrected) == signature
    else:
        backend_only = False
    has_state = any((manifest.parent / name).exists() for name in (
        "last.pt", "best_mat_cvae.pt", ".auxiliary_train_complete",
        "history_mat_cvae.json",
    ))
    if backend_only and not has_state:
        backup = manifest.with_name("auxiliary_experiment.before_backend_fix.json")
        if not backup.exists():
            backup.write_text(json.dumps(saved, indent=2), encoding="utf-8")
        manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        print(f"Updated attention backend for untrained run: {manifest.parent}", flush=True)
        return
    raise ValueError(f"Settings differ from {manifest}. Use a new --prefix.")


def summarize(runs: list[tuple[str, int, Path]], root: Path, prefix: str, modes: int) -> None:
    for split in ("val", "test"):
        rows = []
        for method, seed, run_dir in runs:
            path = run_dir / f"metrics_{split}_mat_cvae.json"
            data = json.loads(path.read_text(encoding="utf-8"))
            for site, values in [("ALL", data), *data.get("by_site", {}).items()]:
                rows.append(dict(method=method, seed=seed, modes=modes, site=site,
                                 **{key: values.get(key, "") for key in METRICS}))
        path = root / f"{prefix}-k{modes}_{split}_comparison.csv"
        with path.open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        print(f"Comparison -> {path}")
        for row in rows:
            if row["site"] == "ALL":
                print(row)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=REPO / "configs/multisite_renminlu_v4_joint_prior.yaml")
    parser.add_argument("--stage", choices=("all", "train", "evaluate", "summary"), default="all")
    parser.add_argument("--methods", nargs="+", choices=("top3", "awta", "wta"), default=["top3", "awta"])
    parser.add_argument("--modes", type=int, choices=(6, 15), default=6)
    parser.add_argument("--seeds", nargs="+", type=int, default=[42])
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--aux-weight", type=float, default=0.25)
    parser.add_argument("--temperature", type=float, default=8.0)
    parser.add_argument("--decay", type=float, default=0.834)
    parser.add_argument("--min-temperature", type=float, default=0.001)
    parser.add_argument("--prefix", default="auxcompare-v1")
    parser.add_argument("--attention-backend", choices=("auto", "math"), default=None,
                        help="default: math for WTA, auto for existing Top-3/aWTA runs")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not args.prefix or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789-_" for c in args.prefix):
        parser.error("prefix must contain only letters, numbers, hyphens and underscores")
    if args.epochs < 1 or not math.isfinite(args.aux_weight) or args.aux_weight <= 0:
        parser.error("epochs and auxiliary weight must be positive")
    if not all(math.isfinite(v) for v in (args.temperature, args.decay, args.min_temperature)) or not (
        0 < args.min_temperature <= args.temperature and 0 < args.decay < 1
    ):
        parser.error("invalid aWTA temperature schedule")
    args.config = args.config.resolve()
    cfg = load_config(args.config)
    root = (REPO / cfg.out_path).resolve()
    runs = []
    for seed in dict.fromkeys(args.seeds):
        for method in dict.fromkeys(args.methods):
            run = f"{args.prefix}-{method}-k{args.modes}-seed{seed}"
            run_dir = root / run
            runs.append((method, seed, run_dir))
            arguments = train_arguments(args, method, seed, run)
            signature = dict(version=1, arguments=arguments,
                             config_sha256=hashlib.sha256(args.config.read_bytes()).hexdigest())
            if args.dry_run:
                print(subprocess.list2cmdline([sys.executable, *arguments]))
                print(f"Output -> {run_dir}")
                continue
            meta = json.loads((root / "cache/meta.json").read_text(encoding="utf-8"))
            if meta.get("t_in") != 80 or meta.get("t_out") != 60 or meta.get("configured_sites") != [
                "ExpresswayA", "FreewayD", "FreewayC", "Renminlu"
            ]:
                raise ValueError("Expected the existing four-site 8 s -> 6 s cache")
            manifest = run_dir / "auxiliary_experiment.json"
            if manifest.exists():
                check_manifest(manifest, signature)
            elif run_dir.exists() and any(run_dir.iterdir()):
                raise ValueError(f"Refusing to overwrite an unrecognized run: {run_dir}")
            elif args.stage in ("all", "train"):
                run_dir.mkdir(parents=True, exist_ok=True)
                manifest.write_text(json.dumps(signature, indent=2), encoding="utf-8")
            else:
                raise FileNotFoundError(f"Train this experiment first: {run_dir}")
            marker = run_dir / ".auxiliary_train_complete"
            checkpoint = run_dir / "best_mat_cvae.pt"
            if args.stage in ("all", "train") and not (marker.exists() and checkpoint.exists()):
                if (run_dir / "last.pt").exists():
                    arguments += ["--resume"]
                elif checkpoint.exists():
                    raise ValueError(f"Best checkpoint without last.pt in {run_dir}")
                invoke(arguments, run_dir / "train.log")
                history = json.loads((run_dir / "history_mat_cvae.json").read_text(encoding="utf-8"))
                if not history or history[-1]["epoch"] != args.epochs or not checkpoint.exists() or not all(
                    math.isfinite(float(history[-1][key]))
                    for key in ("train_loss", "minADE", "minFDE", "mlADE", "mlFDE", "checkpoint_score")
                ):
                    raise RuntimeError(f"Training did not finish the requested budget: {run_dir}")
                marker.write_text("complete\n", encoding="utf-8")
            if args.stage in ("all", "evaluate"):
                if not checkpoint.exists():
                    raise FileNotFoundError(checkpoint)
                for split in ("val", "test"):
                    # Always reevaluate to avoid stale metrics after resumed training.
                    invoke(["-m", "trapred.evaluate", "--config", str(args.config),
                            "--arch", "mat_cvae", "--run-name", run, "--split", split,
                            "--batch-size", "4", "--attention-backend", "math"],
                           run_dir / f"evaluate_{split}.log")
    if not args.dry_run and args.stage in ("all", "evaluate", "summary"):
        summarize(runs, root, args.prefix, args.modes)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
