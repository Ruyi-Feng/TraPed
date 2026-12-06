"""Evaluate one immutable NDPNet snapshot across three fixed test subsets."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

from trapred.data.dataset import SceneDataset
from trapred.eval.metrics import _masked_ade_fde
from trapred.models.factory import load_model_from_ckpt
from trapred.exp.run_ndpnet_baseline import BASELINES, METRICS, read_json


_gpu_memory_cache = None


def global_gpu_memory():
    """Read physical free memory, including other WDDM processes.

    CUDA mem_get_info on this Windows system reports a per-process virtual
    budget and does not reflect the live training process's physical usage.
    """
    global _gpu_memory_cache
    if _gpu_memory_cache is None or time.monotonic() - _gpu_memory_cache[0] > 2:
        output = subprocess.check_output([
            'nvidia-smi', '--query-gpu=memory.free,memory.total',
            '--format=csv,noheader,nounits', '--id=0',
        ], text=True, timeout=10)
        free, total = (int(v.strip()) * 1024**2 for v in output.strip().split(','))
        _gpu_memory_cache = (time.monotonic(), free, total)
    return _gpu_memory_cache[1:]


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
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--memory-fraction", type=float, default=0.05)
    parser.add_argument("--minimum-free-mib", type=int, default=1400)
    parser.add_argument("--idle-seconds", type=float, default=0.04)
    parser.add_argument("--checkpoint-kind", choices=("best", "last"), default="best")
    parser.add_argument("--training-pid", type=int, default=None)
    parser.add_argument("--variant", choices=("full", "mini"), default="full")
    parser.add_argument("--snapshot-source", type=Path, default=None,
                        help="reuse an already frozen checkpoint rather than the live training file")
    args = parser.parse_args(argv)
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    if not 0 < args.memory_fraction <= 0.08 or args.minimum_free_mib < 1024:
        parser.error("concurrent evaluation requires a <=8% allocation limit and >=1 GiB free reserve")
    if args.idle_seconds < 0:
        parser.error("idle-seconds cannot be negative")
    if Path(args.name).name != args.name or args.batch_size < 1:
        parser.error("name must be a simple directory name and batch size positive")
    repo = Path(__file__).resolve().parents[2]
    root = repo / "outputs/MultiSiteRenminluV4"
    mini = args.variant == "mini"
    model_name = "NDPNet-mini" if mini else "NDPNet"
    prefix = "ndpnet_mini" if mini else "ndpnet"
    source = args.snapshot_source or root / ("baseline-ndpnet-mini-8s6s" if mini else "baseline-ndpnet-8s6s") / ("best_ndpnet.pt" if args.checkpoint_kind == "best" else "last.pt")
    output = root / f"{prefix}_snapshot_tests" / args.name
    output.mkdir(parents=True, exist_ok=True)
    checkpoint = output / ("best_ndpnet.pt" if args.checkpoint_kind == "best" else "last.pt")
    if not checkpoint.is_file():
        temporary = output / 'checkpoint_copy.tmp'
        for attempt in range(3):
            before = source.stat()
            shutil.copy2(source, temporary)
            after = source.stat()
            if (before.st_size, before.st_mtime_ns) == (after.st_size, after.st_mtime_ns):
                temporary.replace(checkpoint)
                break
            if attempt == 2:
                raise RuntimeError("NDPNet checkpoint changed during snapshot copy")
            time.sleep(1)
    blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
    if blob["arch"] != "ndpnet":
        raise ValueError("snapshot is not NDPNet")
    if mini and (blob["cfg"]["d_model"], blob["cfg"]["nhead"], blob["cfg"]["ndpnet_config"]["head_dim"]) != (52, 4, 13):
        raise ValueError("snapshot is not NDPNet-mini scheme A")
    from zoneinfo import ZoneInfo
    last_history = blob.get("history", [{}])[-1]
    metadata = {
        "model": model_name, "device": "cuda:0",
        "source": str(source), "snapshot": str(checkpoint),
        "snapshot_created_at": datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(),
        "checkpoint_epoch": int(blob["epoch"]),
        "checkpoint_kind": args.checkpoint_kind,
        "checkpoint_metric": blob.get("checkpoint_metric", "reliable"),
        "validation_checkpoint_score": float(blob.get("checkpoint_score", last_history.get("checkpoint_score", float('nan')))),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "batch_size": args.batch_size, "precision": "float32",
        "cuda_memory_fraction": args.memory_fraction,
        "minimum_free_mib": args.minimum_free_mib,
        "idle_seconds_per_batch": args.idle_seconds,
        "status": "running",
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    if device.type != "cuda":
        raise RuntimeError("Requested concurrent GPU evaluation, but CUDA is unavailable")
    torch.cuda.set_per_process_memory_fraction(args.memory_fraction, device)
    free, total = global_gpu_memory()
    if free / 1024**2 < args.minimum_free_mib + 512:
        raise RuntimeError("Insufficient GPU reserve before evaluation; training is untouched")
    model = load_model_from_ckpt(checkpoint, device)
    torch.cuda.reset_peak_memory_stats()
    minimum_free_seen = free / 1024**2
    trainer = None
    try:
        import psutil
        psutil.Process().nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        if args.training_pid is not None:
            trainer = psutil.Process(args.training_pid)
            metadata['training_pid'] = trainer.pid
            metadata['training_started_unix'] = trainer.create_time()
    except (ImportError, AttributeError, OSError):
        pass

    def record_guard():
        if trainer is None:
            return
        cpu = trainer.cpu_times()
        observation = {
            'time': datetime.now(ZoneInfo('Asia/Hong_Kong')).isoformat(),
            'training_pid': trainer.pid, 'training_started_unix': trainer.create_time(),
            'training_cpu_seconds': cpu.user + cpu.system,
            'global_free_mib': global_gpu_memory()[0] / 1024**2,
        }
        with (output / 'training_guard.jsonl').open('a', encoding='utf-8') as handle:
            handle.write(json.dumps(observation) + '\n')
    record_guard()
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=0,
                        pin_memory=device.type == "cuda")
    values = np.empty((len(ds), len(METRICS)), dtype=np.float64)
    start = time.monotonic()
    offset = 0
    with torch.no_grad():
        for index, batch in enumerate(loader):
            free, _ = global_gpu_memory()
            minimum_free_seen = min(minimum_free_seen, free / 1024**2)
            # Yield only this evaluator when VRAM reserve drops. Never touch training.
            waiting_since = time.monotonic()
            while free / 1024**2 < args.minimum_free_mib:
                torch.cuda.empty_cache()
                time.sleep(2)
                free, _ = global_gpu_memory()
                if time.monotonic() - waiting_since > 60:
                    raise RuntimeError("GPU reserve dropped; stopping evaluator to preserve training")
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            out = model(batch)
            rows = sample_metrics(out, batch)
            values[offset:offset + len(rows)] = rows
            offset += len(rows)
            del out, batch
            time.sleep(args.idle_seconds)
            if (index + 1) % 128 == 0 or offset == len(ds):
                record_guard()
                progress = {"done": offset, "total": len(ds), "elapsed_seconds": time.monotonic() - start,
                            "peak_allocated_mib": torch.cuda.max_memory_allocated() / 1024**2,
                            "free_mib": global_gpu_memory()[0] / 1024**2}
                (output / "progress.json").write_text(json.dumps(progress, indent=2), encoding="utf-8")
                print(f"test {offset}/{len(ds)}, elapsed {progress['elapsed_seconds']:.1f}s, "
                      f"peak {progress['peak_allocated_mib']:.0f} MiB, free {progress['free_mib']:.0f} MiB", flush=True)
    if offset != len(ds) or not np.isfinite(values).all():
        raise RuntimeError("incomplete or non-finite test errors")
    metadata["test_seconds"] = time.monotonic() - start
    metadata["cuda_peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 1024**2
    metadata["cuda_peak_reserved_mib"] = torch.cuda.max_memory_reserved() / 1024**2
    metadata["minimum_free_seen_mib"] = minimum_free_seen
    metadata["status"] = "complete"
    metadata["counts"] = {name: len(indices) for name, indices in groups.items()}
    np.savez_compressed(output / "sample_errors.npz", metrics=np.asarray(METRICS),
                        errors=values, merge_indices=groups["Merge area"],
                        congested_indices=groups["Congested area"])
    ndpnet_rows = []
    by_site = {}
    for site in ds.site_names:
        site_indices = np.asarray([i for i, raw_index in enumerate(ds.index)
                                   if ds.rows[raw_index].get("site") == site], dtype=np.int64)
        if len(site_indices):
            by_site[site] = {"n": len(site_indices), **dict(zip(METRICS, values[site_indices].mean(0).tolist()))}
    (output / "metrics_test_ndpnet.json").write_text(json.dumps({
        **dict(zip(METRICS, values.mean(0).tolist())), "by_site": by_site,
        "checkpoint_epoch": metadata["checkpoint_epoch"], "interim_snapshot": True,
    }, indent=2), encoding="utf-8")
    comparison = []
    for scenario, indices in groups.items():
        metrics = dict(zip(METRICS, values[indices].mean(0).tolist()))
        row = {"scenario": scenario, "model": model_name, **metrics}
        ndpnet_rows.append(row)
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
    qc_reference = root / "qcnet_snapshot_tests/qcnet-interim-20261028-epoch27-run2/qcnet_three_scenarios.csv"
    if qc_reference.is_file():
        with qc_reference.open(encoding="utf-8-sig", newline="") as handle:
            for row in csv.DictReader(handle):
                comparison.append({"scenario": row["scenario"], "model": "QCNet (epoch27 snapshot)",
                                   **{key: float(row[key]) for key in METRICS}})
    write_table(output / f"{prefix}_three_scenarios.csv", ndpnet_rows)
    write_table(output / "comparison_three_scenarios.csv", comparison)
    selection = 'Validation-selected checkpoint' if args.checkpoint_kind == 'best' else 'Latest completed-epoch checkpoint'
    lines = [f"# {model_name} interim test results, epoch {metadata['checkpoint_epoch']}", "",
             f"{selection}. SHA256: `{metadata['checkpoint_sha256']}`.", ""]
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
    print(json.dumps(ndpnet_rows, indent=2), flush=True)
    print("results ->", output, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
