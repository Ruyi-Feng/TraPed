"""Resumable QCNet training, three-scenario testing and six-metric comparison."""
from __future__ import annotations

import argparse
import csv
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time

from trapred.config import QCNetCfg


METRICS = ("minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE")
RUN = "baseline-qcnet-8s6s"
BASELINES = {
    "Transformer": ("baseline-transformer-8s6s-v2", "transformer"),
    "LSTM": ("baseline-lstm-8s6s-v2", "lstm"),
    "LaneGCN": ("baseline-lanegcn-8s6s", "lanegcn"),
    "HiVT": ("baseline-hivt-8s6s", "hivt"),
    "CVAE": ("baseline-cvae-8s6s-v2", "cvae"),
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def valid_metrics(path, *, nested=False):
    try:
        data = read_json(path)
        if nested:
            data = data["overall"]
        return all(math.isfinite(float(data[key])) for key in METRICS)
    except (OSError, ValueError, TypeError, KeyError):
        return False


def run_step(name, arguments, log_dir):
    print(f"\n[{name}] {subprocess.list2cmdline([sys.executable, '-u', *arguments])}", flush=True)
    with (log_dir / f"{name}.log").open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            [sys.executable, "-u", *arguments], stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT, text=True, encoding="utf-8", errors="replace",
        )
        try:
            for line in process.stdout:
                print(line, end="", flush=True)
                log.write(line)
                log.flush()
            code = process.wait()
        except BaseException:
            process.terminate()
            process.wait()
            raise
    if code:
        raise RuntimeError(f"{name} exited with {code}; see {log_dir / (name + '.log')}")


def evaluate_with_retry(name, arguments, log_dir):
    error = None
    for batch in (4, 2, 1):
        try:
            run_step(name, [*arguments, "--batch-size", str(batch)], log_dir)
            return
        except RuntimeError as exc:
            error = exc
            print(f"[retry] {name}: batch={batch} failed", flush=True)
            if batch > 1:
                time.sleep(5)
    raise error


def verify_cases(root, run_dir, scenario):
    case_name = f"{scenario}_cases.csv"
    actual = run_dir / f"{scenario}_only_test" / case_name
    reference = root / f"{scenario}_only_test_formal_k6" / case_name
    if not reference.is_file():
        reference = root / f"{scenario}_only_test" / case_name
    if not reference.is_file():
        raise FileNotFoundError(f"Cannot align {scenario} test cases: {reference}")
    with actual.open(encoding="utf-8-sig", newline="") as handle:
        actual_rows = list(csv.DictReader(handle))
    with reference.open(encoding="utf-8-sig", newline="") as handle:
        expected_rows = list(csv.DictReader(handle))
    if actual_rows != expected_rows:
        raise ValueError(f"{scenario}: case manifest differs from the shared test cases")
    print(f"[aligned] {scenario}: {len(actual_rows)} identical cases", flush=True)


def summarize(root, run_dir):
    rows = []
    for scenario, label in (("all", "All scenarios"), ("merge", "Merge area"),
                            ("congested", "Congested area")):
        if scenario == "all":
            ours = read_json(root / "top3loss-full-cumulative6" / "metrics_test_mat_cvae.json")
            data = {"Proposed": ours}
            data.update({name: read_json(root / run / f"metrics_test_{arch}.json")
                         for name, (run, arch) in BASELINES.items()})
            data["CV"] = read_json(root / "metrics_test_cv.json")
            data["QCNet"] = read_json(run_dir / "metrics_test_qcnet.json")
        else:
            baseline_report = read_json(root / f"{scenario}_only_test" / f"{scenario}_only_report.json")
            data = {name: baseline_report["results"][name]["overall"]
                    for name in (*BASELINES, "CV")}
            ours_path = (root / f"{scenario}_only_test_formal_k6" /
                         f"metrics_{scenario}_Ours-Top3Loss-K6.json")
            data["Proposed"] = read_json(ours_path)["overall"]
            data["QCNet"] = read_json(
                run_dir / f"{scenario}_only_test" / f"metrics_{scenario}_QCNet.json"
            )["overall"]
        for model in ("Proposed", "QCNet", *BASELINES, "CV"):
            metrics = data[model]
            values = {key: float(metrics.get(key, metrics.get(
                {"top3ADE": "minADE", "top3FDE": "minFDE"}.get(key, key)
            ))) for key in METRICS}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"non-finite comparison metrics: {scenario}/{model}")
            rows.append({"scenario": label, "model": model, **values})
    output = root / "qcnet_vs_baselines_three_scenarios"
    with output.with_suffix(".csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    lines = ["# QCNet and baseline comparison", "",
             "Same cached 8 s observations and 6 s futures, K=6 for learned models. "
             "QCNet uses its native objective with a TraPed data adapter. Errors are in metres.", ""]
    for scenario in ("All scenarios", "Merge area", "Congested area"):
        lines += [f"## {scenario}", "",
                  "| Model | MinADE | MinFDE | Top3 ADE | Top3 FDE | MlADE | MlFDE |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            if row["scenario"] == scenario:
                lines.append("| " + row["model"] + " | " + " | ".join(
                    f"{row[key]:.3f}" for key in METRICS
                ) + " |")
        lines.append("")
    output.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("comparison ->", output.with_suffix(".csv"), flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("All", "Train", "Evaluate", "Summary"), default="All")
    parser.add_argument("--epochs", type=int, default=70)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--skip-tests", action="store_true")
    parser.add_argument("--reevaluate", action="store_true")
    args = parser.parse_args(argv)
    if args.epochs < 1 or args.patience < 0:
        parser.error("epochs must be positive and patience non-negative")
    repo = Path(__file__).resolve().parents[2]
    # Relative site/data paths in the shared config are rooted in the repository.
    import os
    os.chdir(repo)
    os.environ["PYTHONUTF8"] = "1"
    config = repo / "configs/multisite_renminlu_v4_joint_prior.yaml"
    root = repo / "outputs/MultiSiteRenminluV4"
    run_dir = root / RUN
    logs = root / "qcnet_baseline_logs"
    logs.mkdir(parents=True, exist_ok=True)
    meta = read_json(root / "cache/meta.json")
    if (meta.get("t_in"), meta.get("t_out"), meta.get("configured_sites")) != (
        80, 60, ["ExpresswayA", "FreewayD", "FreewayC", "Renminlu"]
    ):
        raise ValueError("QCNet baseline requires the existing four-site 8s->6s cache")
    signature_data = {
        "experiment": "qcnet-pytorch-sparse-v1", "epochs": args.epochs,
        "patience": args.patience, "seed": 42,
        "qcnet_config": asdict(QCNetCfg()),
        "train_settings": {"dim": 128, "heads": 8, "map_layers": 1, "agent_layers": 2,
                           "decoder_layers": 2, "modes": 6, "batch": 4, "accum": 8,
                           "lr": 0.0005, "weight_decay": 0.0001, "dropout": 0.1,
                           "grad_clip": 0.5, "checkpoint_metric": "reliable"},
        "shared_config_sha256": hashlib.sha256(config.read_bytes()).hexdigest(),
        "cache_metadata_sha256": hashlib.sha256((root / "cache/meta.json").read_bytes()).hexdigest(),
        "model_sha256": hashlib.sha256((repo / "trapred/models/qcnet.py").read_bytes()).hexdigest(),
    }
    signature_path = run_dir / ".qcnet_experiment.json"
    if signature_path.exists():
        if read_json(signature_path) != signature_data:
            raise ValueError("QCNet run configuration changed; refusing incompatible resume")
    elif run_dir.exists() and any(run_dir.glob("*.pt")):
        raise ValueError("QCNet checkpoint has no experiment signature; refusing to overwrite")
    elif args.stage in ("All", "Train"):
        run_dir.mkdir(parents=True, exist_ok=True)
        signature_path.write_text(json.dumps(signature_data, indent=2), encoding="utf-8")
    else:
        raise FileNotFoundError(f"Train QCNet first: {signature_path}")

    checkpoint = run_dir / "best_qcnet.pt"
    marker = run_dir / ".train_complete"
    if args.stage in ("All", "Train"):
        if not args.skip_tests:
            run_step("01-tests", ["-m", "pytest", "tests/test_qcnet.py", "tests/test_qcnet_workflow.py", "-q",
                     "--basetemp", str(root / "qcnet_launch_pytest_tmp"),
                     "-p", "no:cacheprovider"], logs)
        if not (marker.is_file() and checkpoint.is_file()):
            train_args = [
                "-m", "trapred.train", "--config", str(config), "--arch", "qcnet",
                "--run-name", RUN, "--epochs", str(args.epochs), "--seed", "42",
                "--batch-size", "4", "--grad-accum", "8", "--num-workers", "0",
                "--amp", "--amp-dtype", "auto", "--attention-backend", "math",
                "--lr", "0.0005", "--weight-decay", "0.0001", "--warmup-epochs", "0",
                "--grad-clip", "0.5", "--early-stopping-patience", str(args.patience),
                "--d-model", "128", "--nhead", "8", "--temporal-layers", "2",
                "--social-layers", "2", "--map-layers", "1", "--decoder-layers", "2",
                "--n-modes", "6", "--dropout", "0.1", "--no-structured-intent",
                "--physics-weight", "0", "--map-constraint-weight", "0",
                "--checkpoint-metric", "reliable",
            ]
            if (run_dir / "last.pt").is_file():
                train_args.append("--resume")
            elif checkpoint.exists():
                raise ValueError("QCNet best checkpoint exists without last.pt; refusing overwrite")
            run_step("10-train-qcnet", train_args, logs)
            import torch
            last = torch.load(run_dir / "last.pt", map_location="cpu", weights_only=False)
            history = read_json(run_dir / "history_qcnet.json")
            if not checkpoint.is_file() or not history or not all(
                math.isfinite(float(history[-1][key]))
                for key in ("train_loss", "minADE", "minFDE", "mlADE", "mlFDE", "checkpoint_score")
            ):
                raise RuntimeError("QCNet training did not produce finite checkpoint/history")
            finished = last["epoch"] >= args.epochs or (
                args.patience > 0 and last.get("stale_epochs", 0) >= args.patience
            )
            if not finished:
                raise RuntimeError("QCNet training stopped before budget/early stopping; inspect logs")
            marker.write_text(json.dumps({"epoch": last["epoch"], **signature_data}, indent=2), encoding="utf-8")
        else:
            print("[skip] QCNet training complete", flush=True)

    if args.stage in ("All", "Evaluate"):
        if not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        for split in ("val", "test"):
            metrics_path = run_dir / f"metrics_{split}_qcnet.json"
            if args.reevaluate or not valid_metrics(metrics_path):
                evaluate_with_retry(f"20-all-{split}", [
                    "-m", "trapred.evaluate", "--config", str(config), "--arch", "qcnet",
                    "--run-name", RUN, "--split", split, "--attention-backend", "math",
                    "--disable-mha-fastpath",
                ], logs)
            else:
                print(f"[skip] full {split} metrics complete", flush=True)
        for scenario in ("merge", "congested"):
            scope_dir = run_dir / f"{scenario}_only_test"
            metrics_path = scope_dir / f"metrics_{scenario}_QCNet.json"
            report_path = scope_dir / f"{scenario}_only_report.json"
            if args.reevaluate or not valid_metrics(metrics_path, nested=True) or not report_path.is_file():
                scope_args = [
                "-m", f"trapred.eval.evaluate_{scenario}_only", "--config", str(config),
                    "--split", "test", "--model", f"QCNet={checkpoint}",
                    "--attention-backend", "math", "--output-dir", str(scope_dir),
                ]
                if scenario == "merge":
                    scope_args += ["--selection-unit", "event", "--event-gap-steps", "80"]
                evaluate_with_retry(f"21-{scenario}-test", scope_args, logs)
            else:
                print(f"[skip] {scenario} metrics complete", flush=True)
            verify_cases(root, run_dir, scenario)

    if args.stage in ("All", "Evaluate", "Summary"):
        for scenario in ("merge", "congested"):
            verify_cases(root, run_dir, scenario)
        summarize(root, run_dir)
        run_step("30-baseline-summary", ["-m", "trapred.eval.summarize_proposed_comparison", "--root", str(root)], logs)
        run_step("31-baseline-table", ["-m", "trapred.eval.summarize_8s6s_baselines", "--root", str(root),
                 "--ours-run", "top3loss-full-cumulative6"], logs)
        run_step("32-model-complexity", ["-m", "trapred.eval.summarize_model_complexity", "--root", str(root),
                 "--output-dir", str(root / "model_complexity_current")], logs)
    print("\nQCNet baseline stage complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
