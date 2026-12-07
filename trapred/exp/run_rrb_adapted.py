"""Validation-only screening and isolated full training of wide adapted RRB."""
from __future__ import annotations

import argparse
from dataclasses import asdict
import hashlib
import json
import math
import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from trapred.config import dump_config, load_config
from trapred.data.dataset import SceneDataset, build_cache
from trapred.exp._rrb_signatures import restore_runner_source
from trapred.exp.run_qcnet_baseline import read_json, run_step, verify_cases
from trapred.models.factory import build_model, model_kwargs, torch_load
from trapred.train import set_seed


RUN = "baseline-rrb-adapted-wide-k2"
PROFILES = {
    "balanced": {"lr": .0003, "lateral_bound_scale": 1.5, "auxiliary_weight": .25, "speed_weight": .2},
    "auxiliary": {"lr": .0003, "lateral_bound_scale": 2., "auxiliary_weight": .5, "speed_weight": .5},
    "fast": {"lr": .001, "lateral_bound_scale": 1.5, "auxiliary_weight": .25, "speed_weight": .2},
}
METRICS = ("minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE")


def configuration(repo, profile, epochs):
    cfg = load_config(repo / "configs/multisite_renminlu_v4_joint_prior.yaml")
    geometry = read_json(repo / "configs/rrb_road_geometry.json")
    cfg.model.n_modes = 2
    cfg.model.structured_intent = False
    cfg.model.rrb.n_obs = round(cfg.window.t_input_s * cfg.window.target_fps)
    cfg.model.rrb.site_names = [site.name for site in cfg.site_configs]
    cfg.model.rrb.residual_bounds = [geometry[site]["C_m"] for site in cfg.model.rrb.site_names]
    cfg.model.rrb_adapted.n_obs = cfg.model.rrb.n_obs
    cfg.model.rrb_adapted.site_names = list(cfg.model.rrb.site_names)
    cfg.model.rrb_adapted.residual_bounds = list(cfg.model.rrb.residual_bounds)
    for key, value in PROFILES[profile].items():
        if hasattr(cfg.model.rrb_adapted, key):
            setattr(cfg.model.rrb_adapted, key, value)
    cfg.train.lr = PROFILES[profile]["lr"]
    cfg.train.epochs = epochs
    cfg.train.batch_size = 32
    cfg.train.grad_accum = 1
    cfg.train.weight_decay = .0001
    cfg.train.warmup_epochs = 0
    cfg.train.grad_clip = 1.
    cfg.train.amp = False
    cfg.train.num_workers = 0
    cfg.train.early_stopping_patience = 0
    cfg.train.checkpoint_metric = "reliable"
    for name in vars(cfg.train):
        if name.startswith("loss_"):
            setattr(cfg.train, name, 0.0)
    cfg.train.loss_auxiliary_regression = "oracle_topk"
    cfg.train.loss_endpoint_weight = 1.0
    return cfg


def _signature(repo, cfg, train_samples, val_samples):
    # All settings are frozen before looking at any test predictions.
    sources = ["trapred/models/rrb_adapted.py", "trapred/models/rrb.py",
               "trapred/exp/run_rrb_adapted.py", "trapred/train.py",
               "configs/multisite_renminlu_v4_joint_prior.yaml", "configs/rrb_road_geometry.json"]
    return {"configuration": asdict(cfg), "train_samples": train_samples,
            "val_samples": val_samples, "seed": 42,
            "sources": {path: hashlib.sha256((repo / path).read_bytes()).hexdigest() for path in sources},
            "cache_metadata_sha256": hashlib.sha256((cfg.out_path / "cache/meta.json").read_bytes()).hexdigest()}


def compatible_signature(previous, current):
    sources = restore_runner_source(
        previous.get("sources", {}), current["sources"], "run_rrb_adapted",
    )
    return previous == {**current, "sources": sources}


def prepare(repo, cfg, run_dir, *, train_samples=None, val_samples=None):
    run_dir.mkdir(parents=True, exist_ok=True)
    signature = _signature(repo, cfg, train_samples, val_samples)
    path = run_dir / ".experiment.json"
    if path.is_file():
        if not compatible_signature(read_json(path), signature):
            raise ValueError(f"Incompatible source/settings for {run_dir}; choose a new run name")
    elif any(run_dir.glob("*.pt")):
        raise ValueError(f"Unsigned existing checkpoint in {run_dir}")
    else:
        path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
    config_path = run_dir / "rrb_adapted_config.yaml"
    dump_config(cfg, config_path)
    initial = run_dir / "initialization.pt"
    if initial.is_file():
        return config_path, initial
    dataset = SceneDataset(build_cache(cfg, force=False), "train")
    if dataset.site_names != cfg.model.rrb_adapted.site_names:
        raise ValueError("Site order differs from shared cache")
    if train_samples:
        from torch.utils.data import Subset
        indices = torch.randperm(len(dataset), generator=torch.Generator().manual_seed(42))[:train_samples].tolist()
        dataset = Subset(dataset, indices)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    set_seed(42)
    model = build_model("rrb_adapted", t_out=60, dt=.1, model=cfg.model).to(device)
    report = model.fit_knowledge_statistics(DataLoader(dataset, batch_size=64), device)
    report["parameters"] = sum(p.numel() for p in model.parameters())
    temporary = initial.with_suffix(".tmp")
    torch.save({"arch": "rrb_adapted", "model": model.state_dict(),
                "cfg": model_kwargs(cfg.model, t_out=60, dt=.1)}, temporary)
    temporary.replace(initial)
    (run_dir / "knowledge_statistics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"RRB adapted: {report['parameters']} parameters, {report['samples']} training calibration samples", flush=True)
    return config_path, initial


def train(repo, cfg, name, logs, *, train_samples=None, val_samples=None):
    run_dir = cfg.out_path / name
    config, initial = prepare(repo, cfg, run_dir, train_samples=train_samples, val_samples=val_samples)
    last_file = run_dir / "last.pt"
    last = torch_load(last_file, "cpu") if last_file.is_file() else None
    if last and last["epoch"] == cfg.train.epochs:
        return run_dir
    args = ["-m", "trapred.train", "--config", str(config), "--arch", "rrb_adapted",
            "--run-name", name, "--init-checkpoint", str(initial)]
    if train_samples:
        args += ["--train-samples", str(train_samples)]
    if val_samples:
        args += ["--val-samples", str(val_samples)]
    if last:
        args.append("--resume")
    run_step("train-" + name, args, logs)
    last = torch_load(last_file, "cpu")
    if last["epoch"] != cfg.train.epochs or any(row["train_skipped_steps"] for row in last["history"]):
        raise RuntimeError("Adapted RRB did not complete its valid training budget")
    return run_dir


def select_profile(root, prefix):
    rows = []
    for profile in PROFILES:
        history = read_json(root / f"{prefix}-screen-{profile}/history_rrb_adapted.json")
        best = min(history, key=lambda row: row["checkpoint_score"])
        if not math.isfinite(best["checkpoint_score"]):
            raise RuntimeError("non-finite screening score")
        rows.append({"profile": profile, "epoch": best["epoch"],
                     "score": best["checkpoint_score"], **{key: best[key] for key in METRICS}})
    chosen = min(rows, key=lambda row: row["score"])["profile"]
    result = {"selection_split": "val", "criterion": "mlADE + 0.25*mlFDE",
              "train_samples": 12000, "val_samples": 3000, "epochs": 6,
              "profiles": rows, "selected_profile": chosen,
              "test_used_for_selection": False}
    destination = root / prefix
    destination.mkdir(exist_ok=True)
    (destination / "validation_selection.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print("Validation selection:", json.dumps(result, indent=2), flush=True)
    return chosen


def summarize(root, run_dir):
    import csv
    rows = []
    for scenario in ("Full", "Merge", "Congested"):
        if scenario == "Full":
            data = read_json(run_dir / "metrics_test_rrb_adapted.json")
            original_path = root / "baseline-rrb-8s6s-k2/metrics_test_rrb.json"
            proposed = read_json(root / "top3loss-full-cumulative6/metrics_test_mat_cvae.json")
            cv = read_json(root / "metrics_test_cv.json")
        else:
            scope = scenario.lower()
            data = read_json(run_dir / f"{scope}_only_test/metrics_{scope}_RRB-Adapted.json")["overall"]
            original_path = root / f"baseline-rrb-8s6s-k2/{scope}_only_test/metrics_{scope}_RRB.json"
            proposed = read_json(root / f"{scope}_only_test_formal_k6/metrics_{scope}_Ours-Top3Loss-K6.json")["overall"]
            cv = read_json(root / f"{scope}_only_test/{scope}_only_report.json")["results"]["CV"]["overall"]
        comparisons = [("RRB-Adapted", 2, data), ("CV", 1, cv), ("Proposed", 6, proposed)]
        if original_path.is_file():
            original = read_json(original_path)
            comparisons.insert(1, ("RRB-Original-adapter", 2, original.get("overall", original)))
        for model, modes, metrics in comparisons:
            values = {key: float(metrics.get(key, metrics.get({"top3ADE": "minADE", "top3FDE": "minFDE"}.get(key, key)))) for key in METRICS}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError("Non-finite final comparison")
            rows.append({"scenario": scenario, "model": model, "modes": modes, **values})
    with (run_dir / "rrb_adapted_three_scenarios.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# Adapted wide RRB", "", "Same Full/Merge/Congested test samples. RRB has K=2; Proposed K=6. "
             "Adaptations were selected on validation only. Adapted RRB includes a trained mode classifier. "
             "Top3 for K=2 equals Min.", "",
             "| Scenario | Model | K | MinADE | MinFDE | Top3ADE | Top3FDE | MlADE | MlFDE |",
             "|---|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in rows:
        lines.append(f"| {row['scenario']} | {row['model']} | {row['modes']} | " + " | ".join(f"{row[key]:.3f}" for key in METRICS) + " |")
    (run_dir / "rrb_adapted_three_scenarios.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("Screen", "Train", "Evaluate", "All"), default="All")
    parser.add_argument("--run-name", default=RUN)
    args = parser.parse_args(argv)
    if Path(args.run_name).name != args.run_name or args.run_name in (".", ".."):
        parser.error("run name must be a directory name")
    repo = Path(__file__).resolve().parents[2]
    os.chdir(repo)
    os.environ["PYTHONUTF8"] = "1"
    root = repo / "outputs/MultiSiteRenminluV4"
    logs = root / args.run_name / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    if args.stage in ("All", "Screen"):
        for profile in PROFILES:
            cfg = configuration(repo, profile, 6)
            train(repo, cfg, f"{args.run_name}-screen-{profile}", logs, train_samples=12000, val_samples=3000)
        select_profile(root, args.run_name)
    selection = root / args.run_name / "validation_selection.json"
    if not selection.is_file():
        raise FileNotFoundError("Run the validation-only Screen stage first")
    selected = read_json(selection)["selected_profile"]
    cfg = configuration(repo, selected, 50)
    if args.stage in ("All", "Train"):
        train(repo, cfg, args.run_name, logs)
    if args.stage in ("All", "Evaluate"):
        run_dir = root / args.run_name
        config = run_dir / "rrb_adapted_config.yaml"
        checkpoint = run_dir / "best_rrb_adapted.pt"
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        for split in ("val", "test"):
            run_step("full-" + split, ["-m", "trapred.evaluate", "--config", str(config),
                     "--arch", "rrb_adapted", "--run-name", args.run_name, "--split", split,
                     "--batch-size", "32"], logs)
        for scenario in ("merge", "congested"):
            commands = ["-m", f"trapred.eval.evaluate_{scenario}_only", "--config", str(config),
                        "--model", f"RRB-Adapted={checkpoint}", "--split", "test", "--batch-size", "32",
                        "--output-dir", str(run_dir / f"{scenario}_only_test")]
            if scenario == "merge":
                commands += ["--selection-unit", "event", "--event-gap-steps", "80"]
            run_step("evaluate-" + scenario, commands, logs)
            verify_cases(root, run_dir, scenario)
        summarize(root, run_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
