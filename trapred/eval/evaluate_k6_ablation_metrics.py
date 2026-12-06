"""Evaluate seven metrics for the current independently retrained K6 ablations."""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import torch

from trapred.data.dataset import SceneDataset
from trapred.eval.evaluate_top1_diagnostics import infer, top1_metrics, write_csv
from trapred.models.attention import configure_attention_backend
from trapred.models.factory import load_model_from_ckpt
from trapred.eval.horizon_errors import digest, manifest_indices
from trapred.eval.summarize_k6_ablation import VARIANTS


METRICS = ("minADE", "minFDE", "mlADE", "mlFDE", "lateralMAE", "longitudinalMAE", "speedMAE")
LABELS = ("minADE", "minFDE", "mlADE", "mlFDE", "Lateral MAE", "Longitudinal MAE", "Speed MAE")
SPECS = (("proposed_k6", "Proposed K6", "top3loss-full-cumulative6"),) + tuple(
    (variant, label, f"k6-formal-ablation-{variant.replace('_', '-')}")
    for variant, (_, label) in VARIANTS.items()
)


def sample_metrics(pred, dist, scores, gt, valid, dt, origin):
    """Use raw score Top-1 for deployed errors and independent candidate minima."""
    valid = np.asarray(valid) > .5
    dist = np.asarray(dist, dtype=np.float64)
    if dist.ndim != 3 or (dist.shape[0], dist.shape[2]) != valid.shape or scores.shape != dist.shape[:2]:
        raise ValueError("expected distances [N,K,T], scores [N,K] and validity [N,T]")
    if not np.isfinite(dist).all() or not np.isfinite(scores).all():
        raise ValueError("non-finite candidate outputs")
    result = top1_metrics(pred, gt, valid, dt, origin)
    b = np.arange(len(gt))
    last = np.where(valid, np.arange(valid.shape[1]), -1).max(axis=1)
    selected_dist = dist[b, scores.argmax(axis=1)]
    np.testing.assert_allclose(result["mlADE"], np.where(valid, selected_dist, 0).sum(axis=1) / valid.sum(axis=1), atol=2e-5, rtol=2e-6)
    np.testing.assert_allclose(result["mlFDE"], selected_dist[b, last], atol=2e-5, rtol=2e-6)
    ade = np.where(valid[:, None], dist, 0).sum(axis=2) / valid.sum(axis=1)[:, None]
    fde = dist[b[:, None], np.arange(dist.shape[1])[None, :], last[:, None]]
    result.update(minADE=ade.min(axis=1), minFDE=fde.min(axis=1))
    return {key: result[key] for key in METRICS}


def save_results(output, rows, protocol, checks):
    write_csv(output / "ablation_seven_metrics.csv", rows)
    write_csv(output / "historical_metric_checks.csv", checks)
    (output / "ablation_seven_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    lines = [
        "# Current proposed K6 ablation results", "",
        "The reference is top3loss-full-cumulative6. All seven ablations use independently "
        "retrained checkpoints selected on validation data. No retraining or test-based selection is performed here.", "",
        "Observation 8 s, prediction 6 s, sampling 10 Hz, K=6. Position errors are in m and speed errors in m/s. "
        "ADE and MAE average valid timestamps within each sample. FDE uses the last valid future timestamp. "
        "All metrics are then averaged equally over samples.", "",
        "minADE and minFDE independently select the best candidate using ground truth. "
        "The other five metrics use the same trajectory selected by the raw maximum model score.", "",
        "Lateral MAE and Longitudinal MAE measure absolute y and x errors in the fixed last-observation "
        "ego-heading frame. Speed MAE compares scalar speeds from adjacent positions at dt=0.1 s, "
        "including the first interval from the last observed position. Intervals with missing adjacent labels are excluded.", "",
        "All seven metrics are recomputed from the same predictions using FP32 math attention with the MHA fast path disabled. "
        "Small differences from older tables can result from inference backend and batch settings. "
        "Historical differences are recorded in historical_metric_checks.csv.", "",
    ]
    for scenario, title in (("all", "Full test set"), ("merge", "Merge"), ("congested", "Congested")):
        selected = [row for row in rows if row["scenario"] == scenario]
        write_csv(output / f"ablation_seven_metrics_{scenario}.csv", selected)
        lines += [f"## {title} (n={selected[0]['n_samples']:,})", "",
                  "| Model | " + " | ".join(LABELS) + " |",
                  "| --- | " + " | ".join(["---:"] * len(METRICS)) + " |"]
        for row in selected:
            lines.append("| " + row["model"] + " | " + " | ".join(f"{row[k]:.4f}" for k in METRICS) + " |")
        lines.append("")
    (output / "ablation_seven_metrics.md").write_text("\n".join(lines), encoding="utf-8")


def historical_metrics(root, run, variant, scenario):
    if scenario == "all":
        return json.loads((root / run / "metrics_test_mat_cvae.json").read_text(encoding="utf-8"))
    if variant == "proposed_k6":
        path = root / f"{scenario}_only_test_formal_k6" / f"metrics_{scenario}_Ours-Top3Loss-K6.json"
        return json.loads(path.read_text(encoding="utf-8"))["overall"]
    path = root / f"k6_formal_ablation_{scenario}_test" / f"{scenario}_only_report.json"
    return json.loads(path.read_text(encoding="utf-8"))["results"][variant]["overall"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/MultiSiteRenminluV4"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = (args.output_dir or root / "k6_formal_ablation_seven_metrics").resolve()
    (output / "predictions").mkdir(parents=True, exist_ok=True)
    ds = SceneDataset(root / "cache", "test")
    gt = np.asarray(ds.future[ds.index])
    valid = np.asarray(ds.future_valid[ds.index]) > .5
    origin = np.stack([ds.agents[i, 0, -1, :2] for i in ds.index])
    fps = float(ds.meta["fps"])
    subsets = {"all": np.arange(len(ds))}
    manifests = {}
    for scenario in ("merge", "congested"):
        path = root / f"{scenario}_only_test_formal_k6" / f"{scenario}_cases.csv"
        indices = manifest_indices(ds, path)
        ablation_path = root / f"k6_formal_ablation_{scenario}_test" / f"{scenario}_cases.csv"
        np.testing.assert_array_equal(indices, manifest_indices(ds, ablation_path))
        subsets[scenario] = indices
        manifests[scenario] = {"reference": str(path), "ablation": str(ablation_path),
                               "reference_sha256": digest(path), "ablation_sha256": digest(ablation_path)}
    configure_attention_backend("math")
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = torch.device(args.device)
    shared = {
        "cache_metadata": digest(root / "cache/meta.json"),
        "test_indices_sha256": hashlib.sha256(np.array(ds.index, dtype=np.int64).tobytes()).hexdigest(),
        "metric_source_sha256": digest(Path(__file__)),
        "top1_metric_source_sha256": digest(Path(__file__).with_name("evaluate_top1_diagnostics.py")),
        "model_source_sha256": hashlib.sha256("".join(digest(p) for p in sorted((Path(__file__).resolve().parents[1] / "models").rglob("*.py"))).encode()).hexdigest(),
        "batch_size": args.batch_size, "device": args.device, "torch": torch.__version__,
        "fp32": True, "attention_backend": "math", "mha_fastpath": False,
    }
    protocol = {"split": "test", "started_at": datetime.now().astimezone().isoformat(),
                "fps": fps, "t_in": ds.agents.shape[2], "t_out": gt.shape[1],
                "scenario_counts": {k: len(v) for k, v in subsets.items()},
                "subset_manifests": manifests, "position_frame": "fixed ego heading, x longitudinal, y lateral",
                "selection": "raw score argmax for mlADE, mlFDE and all three MAEs",
                "aggregation": "equal sample weight after valid-timestep mean",
                "speed": "scalar backward position differences, observed origin, adjacent validity",
                "models": {}}
    rows, checks, sample_rows = [], [], []
    for variant, label, run in SPECS:
        start = time.perf_counter()
        checkpoint = root / run / "best_mat_cvae.pt"
        checkpoint_hash = digest(checkpoint)
        blob = torch.load(checkpoint, map_location="cpu", weights_only=False)
        epoch = int(blob["epoch"])
        del blob
        signature = {**shared, "checkpoint_sha256": checkpoint_hash}
        saved_path = output / "predictions" / f"{variant}.npz"
        sig_path = saved_path.with_suffix(".json")
        if not args.force and saved_path.exists() and sig_path.exists() and json.loads(sig_path.read_text()) == signature:
            print(f"{label}: reuse verified predictions", flush=True)
            with np.load(saved_path) as saved:
                pred, dist, scores = saved["pred"], saved["dist"], saved["scores"]
        else:
            print(f"{label}: epoch {epoch}, infer {len(ds):,} samples", flush=True)
            model = load_model_from_ckpt(checkpoint, device).eval()
            pred, dist, scores = infer(model, ds, device, args.batch_size)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            if digest(checkpoint) != checkpoint_hash:
                raise RuntimeError(f"checkpoint changed during evaluation: {checkpoint}")
            np.savez_compressed(saved_path, pred=pred, dist=dist, scores=scores)
            sig_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        if dist.shape[1] != 6:
            raise ValueError(f"{variant}: expected K=6")
        per_sample = sample_metrics(pred, dist, scores, gt, valid, 1 / fps, origin)
        if not all(np.isfinite(v).all() for v in per_sample.values()):
            raise ValueError(f"{variant}: non-finite metrics")
        for scenario, indices in subsets.items():
            row = {"scenario": scenario, "variant": variant, "model": label, "run": run,
                   "epoch": epoch, "n_samples": len(indices), "modes": dist.shape[1],
                   **{k: float(v[indices].mean()) for k, v in per_sample.items()}}
            rows.append(row)
            historical = historical_metrics(root, run, variant, scenario)
            for metric in METRICS[:4]:
                difference = row[metric] - float(historical[metric])
                checks.append({"variant": variant, "scenario": scenario, "metric": metric,
                               "historical": historical[metric], "recomputed": row[metric], "difference": difference})
                if abs(difference) > .01:
                    raise ValueError(f"{variant}/{scenario}/{metric}: historical discrepancy {difference}")
        for i in range(len(ds)):
            sample_rows.append({"variant": variant, "sample_index": i, "cache_index": int(ds.index[i]),
                                **{k: float(v[i]) for k, v in per_sample.items()}})
        protocol["models"][variant] = {"checkpoint": str(checkpoint), "epoch": epoch, **signature}
        save_results(output, rows, protocol, checks)
        print(f"{label}: full test " + json.dumps({k: rows[-3][k] for k in METRICS}) + f"; {time.perf_counter()-start:.1f}s", flush=True)
    protocol["completed_at"] = datetime.now().astimezone().isoformat()
    save_results(output, rows, protocol, checks)
    write_csv(output / "ablation_seven_metrics_by_sample.csv", sample_rows)
    print(f"Completed -> {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
