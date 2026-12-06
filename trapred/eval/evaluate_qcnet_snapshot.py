"""Evaluate one immutable QCNet snapshot across three fixed test subsets."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from trapred.data.dataset import SceneDataset
from trapred.eval.metrics import _masked_ade_fde
from trapred.models.factory import load_model_from_ckpt
from trapred.exp.run_qcnet_baseline import BASELINES, METRICS, read_json


def sample_metrics(out, batch):
    """Same formulas and score sorting as trapred.eval.metrics.batch_metrics."""
    traj = out["traj"].detach().float().cpu().numpy()
    pi = out["pi"].detach().float().cpu().numpy()
    target = batch["future"].detach().float().cpu().numpy()
    valid = (batch["future_valid"].detach().cpu().numpy() > 0.5).astype(np.float64)
    ade, fde = _masked_ade_fde(traj, target, valid)
    selected = pi.argmax(-1)
    top3 = np.argsort(-pi, axis=-1)[:, :min(3, pi.shape[1])]
    rows = np.arange(len(pi))
    return np.column_stack([
        ade.min(-1), fde.min(-1),
        np.take_along_axis(ade, top3, axis=1).min(-1),
        np.take_along_axis(fde, top3, axis=1).min(-1),
        ade[rows, selected], fde[rows, selected],
    ])


def fixed_cases(root, ds, scenario, output):
    reference = root / f"{scenario}_only_test_formal_k6" / f"{scenario}_cases.csv"
    with reference.open(encoding="utf-8-sig", newline="") as handle:
        cases = list(csv.DictReader(handle))
    indices = []
    for case in cases:
        index = int(case["sample_index"])
        if index < 0 or index >= len(ds):
            raise ValueError(f"invalid {scenario} test index: {index}")
        metadata = ds.rows[ds.index[index]]
        for key in ("site", "csv", "ego_id", "start_frame", "t_last"):
            if str(metadata.get(key, "")) != case[key]:
                raise ValueError(f"{scenario} case {index}: {key} no longer matches cache")
        indices.append(index)
    if len(indices) != len(set(indices)):
        raise ValueError(f"duplicate {scenario} sample indices")
    shutil.copy2(reference, output / reference.name)
    return np.asarray(indices, dtype=np.int64)


def write_table(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args(argv)
    if Path(args.name).name != args.name or args.batch_size < 1:
        parser.error("name must be a simple directory name and batch size positive")
    repo = Path(__file__).resolve().parents[2]
    root = repo / "outputs/MultiSiteRenminluV4"
    source = root / "baseline-qcnet-8s6s/best_qcnet.pt"
    output = root / "qcnet_snapshot_tests" / args.name
    output.mkdir(parents=True, exist_ok=False)
    checkpoint = output / "best_qcnet.pt"
    for attempt in range(3):
        before = source.stat()
        shutil.copy2(source, checkpoint)
        after = source.stat()
        if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
            break
        if attempt == 2:
            raise RuntimeError("QCNet checkpoint changed during snapshot copy")
        time.sleep(1)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if blob["arch"] != "qcnet":
        raise ValueError("snapshot is not QCNet")
    metadata = {
        "source": str(source), "snapshot": str(checkpoint),
        "snapshot_created_at": datetime.now().astimezone().isoformat(),
        "checkpoint_epoch": int(blob["epoch"]),
        "checkpoint_metric": blob["checkpoint_metric"],
        "validation_checkpoint_score": float(blob["checkpoint_score"]),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "batch_size": args.batch_size, "precision": "float32",
        "protocol": "One full-test forward pass; fixed per-sample subset aggregation; raw model scores",
    }
    print(json.dumps(metadata, indent=2), flush=True)
    (output / "snapshot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    del blob
    ds = SceneDataset(root / "cache", "test")
    groups = {
        "All scenarios": np.arange(len(ds)),
        "Merge area": fixed_cases(root, ds, "merge", output),
        "Congested area": fixed_cases(root, ds, "congested", output),
    }
    print("samples:", {name: len(indices) for name, indices in groups.items()}, flush=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = load_model_from_ckpt(checkpoint, device)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    values = np.empty((len(ds), len(METRICS)), dtype=np.float64)
    start = time.monotonic()
    offset = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            out = model(batch)
            rows = sample_metrics(out, batch)
            values[offset:offset + len(rows)] = rows
            offset += len(rows)
            if (index + 1) % 32 == 0 or offset == len(ds):
                print(f"test {offset}/{len(ds)}, elapsed {time.monotonic() - start:.1f}s", flush=True)
    if offset != len(ds) or not np.isfinite(values).all():
        raise RuntimeError("incomplete or non-finite test errors")
    metadata["test_seconds"] = time.monotonic() - start
    metadata["counts"] = {name: len(indices) for name, indices in groups.items()}
    np.savez_compressed(output / "sample_errors.npz", metrics=np.asarray(METRICS),
                        errors=values, merge_indices=groups["Merge area"],
                        congested_indices=groups["Congested area"])
    qcnet_rows = []
    comparison = []
    for scenario, indices in groups.items():
        metrics = dict(zip(METRICS, values[indices].mean(0).tolist()))
        row = {"scenario": scenario, "model": "QCNet", **metrics}
        qcnet_rows.append(row)
        comparison.append(row)
        if scenario == "All scenarios":
            ours = read_json(root / "top3loss-full-cumulative6/metrics_test_mat_cvae.json")
            baselines = {name: read_json(root / run / f"metrics_test_{arch}.json")
                         for name, (run, arch) in BASELINES.items()}
        else:
            scope = "merge" if scenario == "Merge area" else "congested"
            ours = read_json(root / f"{scope}_only_test_formal_k6" /
                             f"metrics_{scope}_Ours-Top3Loss-K6.json")["overall"]
            report = read_json(root / f"{scope}_only_test/{scope}_only_report.json")
            baselines = {name: report["results"][name]["overall"] for name in BASELINES}
        for name, metrics in {"Proposed": ours, **baselines}.items():
            comparison.append({"scenario": scenario, "model": name,
                               **{key: metrics[key] for key in METRICS}})
    write_table(output / "qcnet_three_scenarios.csv", qcnet_rows)
    write_table(output / "comparison_three_scenarios.csv", comparison)
    lines = [f"# QCNet interim test results, epoch {metadata['checkpoint_epoch']}", "",
             f"Validation-selected checkpoint. SHA256: `{metadata['checkpoint_sha256']}`.", ""]
    for scenario in groups:
        lines += [f"## {scenario} (n={len(groups[scenario]):,})", "",
                  "| Model | MinADE | MinFDE | Top3 ADE | Top3 FDE | MlADE | MlFDE |",
                  "|---|---:|---:|---:|---:|---:|---:|"]
        for row in comparison:
            if row["scenario"] == scenario:
                lines.append("| " + row["model"] + " | " + " | ".join(
                    f"{row[key]:.3f}" for key in METRICS) + " |")
        lines.append("")
    (output / "comparison_three_scenarios.md").write_text("\n".join(lines), encoding="utf-8")
    (output / "snapshot_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(qcnet_rows, indent=2), flush=True)
    print("results ->", output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
