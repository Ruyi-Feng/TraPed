"""Compare current checkpoints on identical GPU-resident scene batches."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import gc
import hashlib
import json
from pathlib import Path
import random
import subprocess
import time
from zoneinfo import ZoneInfo

import numpy as np
import torch
from torch.utils.data import default_collate

from trapred.data.dataset import SceneDataset
from trapred.models.attention import configure_attention_backend
from trapred.models.factory import load_model_from_ckpt


MODELS = (
    ("NDPNet", "baseline-ndpnet-8s6s", "ndpnet"),
    ("NDPNet-mini", "baseline-ndpnet-mini-8s6s", "ndpnet"),
    ("Proposed", "top3loss-full-cumulative6", "mat_cvae"),
    ("HiVT", "baseline-hivt-8s6s", "hivt"),
    ("QCNet", "baseline-qcnet-8s6s", "qcnet"),
    ("LaneGCN", "baseline-lanegcn-8s6s", "lanegcn"),
    ("LSTM", "baseline-lstm-8s6s-v2", "lstm"),
    ("Transformer", "baseline-transformer-8s6s-v2", "transformer"),
    ("RRB-Adapt", "baseline-rrb-adapted-wide-k2", "rrb_adapted"),
)

MODEL_MODES = {"RRB-Adapt": 2}


def gpu_state():
    return subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,temperature.gpu,clocks.sm",
        "--format=csv,noheader", "--id=0"], text=True, timeout=10).strip()


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None, *, model_specs=MODELS, output_root=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--samples-per-site", type=int, default=64)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--warmup-batches", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--models", nargs="+", choices=[name for name, _, _ in model_specs],
                        help="Benchmark only these models; default is all models.")
    args = parser.parse_args(argv)
    if min(args.batch_size, args.samples_per_site, args.repeats, args.warmup_batches, args.threads) < 1:
        parser.error("all dimensions must be positive")
    specs_selected = [spec for spec in model_specs if args.models is None or spec[0] in args.models]
    modes_by_model = {name: MODEL_MODES.get(name, 6) for name, _, _ in specs_selected}
    if not torch.cuda.is_available():
        raise RuntimeError("this benchmark requires a CUDA GPU")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.mha.set_fastpath_enabled(False)
    configure_attention_backend("math")
    repo = Path(__file__).resolve().parents[2]
    root = repo / "outputs/MultiSiteRenminluV4"
    if output_root is None:
        output_root = root / "inference_benchmarks"
    output = output_root / datetime.now(ZoneInfo("Asia/Hong_Kong")).strftime("gpu-fp32-b%Y%m%d-%H%M%S")
    output.mkdir(parents=True, exist_ok=False)
    ds = SceneDataset(root / "cache", "test")
    site_indices = {}
    for site in ds.site_names:
        indices = [i for i, raw in enumerate(ds.index) if ds.rows[raw].get("site") == site]
        if len(indices) < args.samples_per_site:
            raise ValueError(f"insufficient test scenes at {site}")
        site_indices[site] = [indices[j] for j in np.linspace(0, len(indices)-1, args.samples_per_site, dtype=int)]
    selected = [site_indices[site][i] for i in range(args.samples_per_site) for site in ds.site_names]
    if len(selected) % args.batch_size:
        raise ValueError("selected scene count must be divisible by batch size")
    manifest = [{"test_sample_index": i, **ds.rows[ds.index[i]]} for i in selected]
    (output / "sample_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    batches = []
    for start in range(0, len(selected), args.batch_size):
        batch = default_collate([ds[i] for i in selected[start:start + args.batch_size]])
        # Supply observed inputs only, identical for every architecture.
        batches.append({key: value.cuda() for key, value in batch.items() if key not in ("future", "future_valid")})
    torch.cuda.synchronize()
    metadata = {
        "started_at": datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(),
        "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__, "cuda": torch.version.cuda,
        "gpu_before": gpu_state(), "batch_size": args.batch_size, "precision": "FP32",
        "tf32": False, "attention_backend": "math", "mha_fastpath": False,
        "cpu_threads": args.threads, "repeats": args.repeats, "warmup_batches_per_model_per_repeat": args.warmup_batches,
        "test_scenes": len(selected), "samples_per_site": args.samples_per_site,
        "timed_batches_per_model": len(batches) * args.repeats,
        "history_steps": 80, "future_steps": 60,
        "modes": next(iter(set(modes_by_model.values()))) if len(set(modes_by_model.values())) == 1 else None,
        "modes_by_model": modes_by_model,
        "timing": "Synchronized perf_counter_ns around model(batch), including model adapters/graph construction/decoding. Excludes disk I/O, checkpoint load, H2D, metrics and plots.",
        "scope": "Current repository implementations, eager eval + inference_mode, no torch.compile or architecture-specific export.",
        "manifest_sha256": hashlib.sha256((output / "sample_manifest.json").read_bytes()).hexdigest(),
        "status": "running", "models": {}, "round_orders": [],
    }
    metadata_path = output / "metadata.json"

    def save():
        metadata_path.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print("OUTPUT", output, flush=True)
    print(json.dumps({k: v for k, v in metadata.items() if k not in ("models", "round_orders")}, indent=2), flush=True)
    raw = []
    rng = random.Random(42)
    save()
    try:
        with torch.inference_mode():
            for repeat in range(args.repeats):
                specs = list(specs_selected)
                rng.shuffle(specs)
                metadata["round_orders"].append([name for name, _, _ in specs])
                for name, run, arch in specs:
                    path = root / run / f"best_{arch}.pt"
                    before = path.stat()
                    checkpoint_hash = hashlib.sha256(path.read_bytes()).hexdigest()
                    if name in metadata["models"] and metadata["models"][name]["checkpoint_sha256"] != checkpoint_hash:
                        raise RuntimeError(f"{name} checkpoint changed during benchmark")
                    blob = torch.load(path, map_location="cpu", weights_only=False)
                    epoch = blob.get("epoch")
                    del blob
                    model = load_model_from_ckpt(path, torch.device("cuda:0"))
                    after = path.stat()
                    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
                        raise RuntimeError(f"{name} checkpoint changed while loading")
                    metadata["models"][name] = {
                        "checkpoint": str(path), "checkpoint_sha256": checkpoint_hash,
                        "checkpoint_epoch": epoch, "parameters": sum(p.numel() for p in model.parameters()),
                        "modes": modes_by_model[name],
                    }
                    torch.cuda.synchronize()
                    for index in range(args.warmup_batches):
                        prediction = model(batches[index % len(batches)])
                    assert prediction["traj"].shape == (args.batch_size, modes_by_model[name], 60, 2)
                    assert prediction["pi"].shape == (args.batch_size, modes_by_model[name])
                    assert torch.isfinite(prediction["traj"]).all() and torch.isfinite(prediction["pi"]).all()
                    del prediction
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    round_times = []
                    for index, batch in enumerate(batches):
                        torch.cuda.synchronize()
                        started = time.perf_counter_ns()
                        prediction = model(batch)
                        torch.cuda.synchronize()
                        milliseconds = (time.perf_counter_ns() - started) / 1e6
                        round_times.append(milliseconds)
                        raw.append({"model": name, "repeat": repeat + 1, "batch_index": index,
                                    "batch_size": args.batch_size, "milliseconds": milliseconds})
                        del prediction
                    print(f"ROUND {repeat+1}/{args.repeats} {name}: mean={np.mean(round_times):.3f} ms/batch, "
                          f"p50={np.median(round_times):.3f}, peak={torch.cuda.max_memory_allocated()/1024**2:.1f} MiB", flush=True)
                    del model
                    gc.collect()
                    torch.cuda.empty_cache()
                    write_csv(output / "raw_timings.csv", raw)
                    save()
        rows = []
        for name, _, _ in specs_selected:
            times = np.asarray([row["milliseconds"] for row in raw if row["model"] == name])
            repeat_means = [np.mean([row["milliseconds"] for row in raw if row["model"] == name and row["repeat"] == repeat + 1])
                            for repeat in range(args.repeats)]
            rows.append({"model": name, "parameters": metadata["models"][name]["parameters"],
                         "modes": modes_by_model[name],
                         "batch_size": args.batch_size, "mean_ms_per_batch": float(times.mean()),
                         "median_ms_per_batch": float(np.median(times)), "p95_ms_per_batch": float(np.percentile(times, 95)),
                         "amortized_ms_per_scene": float(times.mean()/args.batch_size),
                         "scenes_per_second": float(1000*args.batch_size/times.mean()),
                         "round_mean_std_ms": float(np.std(repeat_means)), "timed_batches": len(times)})
        write_csv(output / "inference_speed.csv", rows)
        lines = ["# GPU inference speed", "", f"{metadata['gpu']}, FP32, batch {args.batch_size}. "
                 f"Identical {len(selected)} test scenes, {args.repeats} repeats, {args.warmup_batches} warmup batches per round.", "",
                 "Wall time includes model forward, its adapters and graph construction. Inputs are GPU-resident. "
                 "Data loading, transfers and metrics are excluded. Amortized scene time is batch latency divided by batch size.", "",
                 "| Model | K | Params (M) | Mean ms/batch | Median ms/batch | P95 ms/batch | Amortized ms/scene | Scenes/s |",
                 "|---|---:|---:|---:|---:|---:|---:|---:|"]
        for row in rows:
            lines.append(f"| {row['model']} | {row['modes']} | {row['parameters']/1e6:.3f} | {row['mean_ms_per_batch']:.3f} | "
                         f"{row['median_ms_per_batch']:.3f} | {row['p95_ms_per_batch']:.3f} | "
                         f"{row['amortized_ms_per_scene']:.3f} | {row['scenes_per_second']:.1f} |")
        (output / "inference_speed.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
        metadata.update(status="complete", completed_at=datetime.now(ZoneInfo("Asia/Hong_Kong")).isoformat(), gpu_after=gpu_state())
        save()
        print("RESULTS", json.dumps(rows, indent=2), flush=True)
    except BaseException as error:
        metadata.update(status="failed", error=repr(error))
        save()
        raise
    return output


if __name__ == "__main__":
    main()
