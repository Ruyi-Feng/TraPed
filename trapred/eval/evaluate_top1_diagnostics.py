"""Evaluate additional Top-1 metrics on the fixed paper test split."""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
import shutil
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from trapred.data.dataset import SceneDataset
from trapred.eval.evaluate_cv import ConstantVelocityModel
from trapred.models.attention import configure_attention_backend
from trapred.models.factory import load_model_from_ckpt
from trapred.eval.horizon_errors import SPECS, digest, manifest_indices


NDP_SPECS = (
    ("NDPNet", "baseline-ndpnet-8s6s", "ndpnet"),
    ("NDPNet-mini", "baseline-ndpnet-mini-8s6s", "ndpnet"),
)


def freeze_checkpoint(source, destination):
    """Copy a validation-selected checkpoint without racing a live save."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(".tmp")
    before = source.stat()
    shutil.copy2(source, temporary)
    after = source.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        temporary.unlink()
        raise RuntimeError(f"checkpoint changed while copying: {source}; rerun to capture its current best")
    blob = torch.load(temporary, map_location="cpu", weights_only=False)
    metadata = {"source": str(source), "epoch": int(blob["epoch"]),
                "checkpoint_metric": blob.get("checkpoint_metric"),
                "validation_checkpoint_score": blob.get("checkpoint_score"),
                "checkpoint_sha256": digest(temporary)}
    temporary.replace(destination)
    return metadata


def top1_metrics(pred, gt, valid, dt, origin):
    """Return per-scene metrics. Axes are fixed at the last observed heading.

    Speed is the scalar magnitude of backward position differences. The first
    interval starts at the shared observed position. Missing adjacent labels
    invalidate a velocity interval, so no differences bridge missing frames.
    """
    pred, gt, origin = (np.asarray(x, dtype=np.float64) for x in (pred, gt, origin))
    valid = np.asarray(valid) > .5
    if pred.shape != gt.shape or pred.ndim != 3 or pred.shape[-1] != 2:
        raise ValueError("expected matching prediction/ground-truth [N,T,2]")
    if valid.shape != gt.shape[:2] or origin.shape != (len(gt), 2):
        raise ValueError("invalid validity or observed-origin shape")
    if not np.isfinite(pred).all() or not np.isfinite(gt[valid]).all() or not np.isfinite(origin).all():
        raise ValueError("non-finite positions")
    if dt <= 0 or not np.isfinite(dt) or np.any(valid.sum(axis=1) == 0):
        raise ValueError("positive dt and at least one valid future point required")
    counts = valid.sum(axis=1)

    def avg(values, mask=valid):
        return np.divide(np.where(mask, values, 0).sum(axis=1), mask.sum(axis=1),
                         out=np.full(len(gt), np.nan), where=mask.sum(axis=1) > 0)

    delta = pred - gt
    dist = np.linalg.norm(delta, axis=-1)
    last = np.where(valid, np.arange(valid.shape[1]), -1).max(axis=1)
    pred_v = np.diff(np.concatenate([origin[:, None], pred], axis=1), axis=1) / dt
    gt_v = np.diff(np.concatenate([origin[:, None], gt], axis=1), axis=1) / dt
    velocity_valid = valid & np.concatenate([np.ones((len(gt), 1), bool), valid[:, :-1]], axis=1)
    return {
        "mlADE": avg(dist),
        "mlFDE": dist[np.arange(len(gt)), last],
        "top1MinDE": np.where(valid, dist, np.inf).min(axis=1),
        "top1MaxDE": np.where(valid, dist, -np.inf).max(axis=1),
        "lateralMAE": avg(np.abs(delta[..., 1])),
        "longitudinalMAE": avg(np.abs(delta[..., 0])),
        "speedMAE": avg(np.abs(np.linalg.norm(pred_v, axis=-1) - np.linalg.norm(gt_v, axis=-1)), velocity_valid),
        "velocityVectorError": avg(np.linalg.norm(pred_v - gt_v, axis=-1), velocity_valid),
        "validPoints": counts,
        "validSpeedIntervals": velocity_valid.sum(axis=1),
    }


@torch.no_grad()
def infer(model, ds, device, batch_size):
    selected, distances, scores = [], [], []
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    for step, batch in enumerate(loader, 1):
        inputs = {k: v.to(device) for k, v in batch.items() if k not in ("future", "future_valid")}
        out = model(inputs)
        pred = out["traj"].float().cpu().numpy()
        pi = out["pi"].float().cpu().numpy()
        if not np.isfinite(pred).all() or not np.isfinite(pi).all():
            raise ValueError("non-finite model outputs")
        selected.append(pred[np.arange(len(pred)), pi.argmax(axis=1)])
        distances.append(np.linalg.norm(pred - batch["future"].numpy()[:, None], axis=-1))
        scores.append(pi)
        if step == 1 or step % 150 == 0 or step == len(loader):
            print(f"  batch {step}/{len(loader)}", flush=True)
    return np.concatenate(selected), np.concatenate(distances), np.concatenate(scores)


def write_csv(path, rows):
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(output, rows, protocol):
    columns = ("model", "mlADE", "mlFDE", "top1MinDE", "top1MaxDE", "lateralMAE", "longitudinalMAE", "speedMAE")
    lines = ["# Top-1 supplementary evaluation", "",
             "All models use the same 10,964 test samples, 8 s observation and 6 s prediction at 10 Hz. "
             "Top-1 is selected by the raw maximum model score, without future labels or reranking. "
             "QCNet uses the fixed epoch-27 run-2 snapshot used in the existing figures.", "",
             "Position errors are in m and speed errors are in m/s. Each metric is computed per scene "
             "before averaging equally over scenes. Invalid future labels are excluded.", "",
             "- top1MinDE / top1MaxDE are the minimum / maximum Euclidean errors over valid predicted "
             "timestamps within each selected trajectory. The observed t=0 point is excluded.",
             "- lateralMAE / longitudinalMAE average absolute y / x errors in the fixed last-observation "
             "ego-heading frame. These are not lane-centerline Frenet errors.",
             "- speedMAE averages the absolute difference between scalar speeds derived from adjacent "
             "positions at dt=0.1 s. The first interval uses the shared last observed position. "
             "Both adjacent ground-truth positions must be valid. No interval bridges missing labels.",
             "- velocityVectorError additionally measures the Euclidean error of velocity vectors. "
             "This differs from scalar speed error and is included in the CSV.",
             "- mlFDE uses the last valid predicted timestamp per scene, matching the existing overall table. "
             "minADE / minFDE in the CSV are oracle metrics over all candidates, not temporal minimum errors.", ""]
    for scope in ("all", "merge", "congested"):
        selected = [r for r in rows if r["scenario"] == scope]
        lines += [f"## {scope} (n={selected[0]['n_samples']:,})", "",
                  "| " + " | ".join(columns) + " |",
                  "| " + " | ".join(["---"] + ["---:"] * (len(columns) - 1)) + " |"]
        for row in selected:
            lines.append("| " + " | ".join(str(row[c]) if c == "model" else f"{row[c]:.4f}" for c in columns) + " |")
        lines.append("")
    lines += ["## Interpretation", "",
              "These are descriptive test-set means, not a statistical significance test. "
              "Do not choose metrics solely based on the ranking observed on this test set. "
              "Temporal minimum error can be dominated by the beginning of a trajectory. "
              "Maximum error can overlap with FDE when error grows with prediction time.", "",
              "Protocol, selected epochs and checkpoint hashes are recorded in protocol.json. "
              "Historical prediction caches are checked when present. Missing historical caches "
              "do not prevent fresh inference and are explicitly recorded in historical_prediction_checks.csv. "
              "Distance-based ADE/FDE consistency checks are performed for every model.", ""]
    (output / "top1_metrics.md").write_text("\n".join(lines), encoding="utf-8")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("outputs/MultiSiteRenminluV4"))
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", default="cuda", choices=("cuda", "cpu"))
    parser.add_argument("--include-ndpnet", action="store_true", help="Add the current validation-selected NDPNet and NDPNet-mini checkpoints")
    parser.add_argument("--ndpnet-batch-size", type=int, default=4)
    parser.add_argument("--force", action="store_true", help="Recompute predictions even when verified diagnostics predictions exist")
    args = parser.parse_args(argv)
    root = args.root.resolve()
    output = (args.output_dir or root / f"top1_diagnostics_{datetime.now().strftime('%Y%m%d')}").resolve()
    output.mkdir(parents=True, exist_ok=True)
    (output / "predictions").mkdir(exist_ok=True)
    ds = SceneDataset(root / "cache", "test")
    valid = np.asarray(ds.future_valid[ds.index]) > .5
    gt = np.asarray(ds.future[ds.index])
    origin = np.stack([ds.agents[i, 0, -1, :2] for i in ds.index])
    fps = float(ds.meta["fps"])
    subsets = {"all": np.arange(len(ds))}
    manifests = {}
    for scenario in ("merge", "congested"):
        path = root / f"{scenario}_only_test" / f"{scenario}_cases.csv"
        subsets[scenario] = manifest_indices(ds, path)
        manifests[scenario] = {"path": str(path), "sha256": digest(path)}
        formal = root / f"{scenario}_only_test_formal_k6" / f"{scenario}_cases.csv"
        np.testing.assert_array_equal(subsets[scenario], manifest_indices(ds, formal))
    configure_attention_backend("math")
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(4)
    torch.manual_seed(42)
    device = torch.device(args.device)
    shared = {"cache_metadata": digest(root / "cache/meta.json"),
              "test_indices_sha256": hashlib.sha256(np.array(ds.index, dtype=np.int64).tobytes()).hexdigest(),
              "metric_source_sha256": digest(Path(__file__)), "batch_size": args.batch_size,
              "model_source_sha256": hashlib.sha256("".join(digest(p) for p in sorted((Path(__file__).resolve().parents[1] / "models").rglob("*.py"))).encode()).hexdigest(),
              "device": args.device, "torch": torch.__version__, "fp32": True, "mha_fastpath": False}
    protocol = {"split": "test", "fps": fps, "scenario_counts": {k: len(v) for k, v in subsets.items()},
                "missing_final_label_count": int((~valid[:, -1]).sum()),
                "position_frame": "fixed last-observation ego-heading frame, x longitudinal, y lateral",
                "aggregation": "equal-weight per-scene mean after valid-timestep mean/min/max",
                "speed": "backward position difference, shared observed origin, adjacent validity mask",
                "subset_manifests": manifests, "models": {}}
    specs = SPECS + NDP_SPECS if args.include_ndpnet else SPECS
    frozen = {}
    for name, run, arch in NDP_SPECS if args.include_ndpnet else ():
        destination = output / "checkpoints" / run / f"best_{arch}.pt"
        metadata = freeze_checkpoint(root / run / f"best_{arch}.pt", destination)
        frozen[name] = (destination, metadata)
        print(f"{name}: frozen validation-best epoch {metadata['epoch']}", flush=True)
    protocol["started_at"] = datetime.now().astimezone().isoformat()
    rows, checks, all_sample_rows, consistency_checks = [], [], [], []
    for name, run, arch in specs:
        start = time.perf_counter()
        checkpoint = root / run / f"best_{arch}.pt" if run else None
        checkpoint_metadata = {}
        if name in frozen:
            checkpoint, checkpoint_metadata = frozen[name]
        stem = {"Proposed K6": "proposed_k6", "NDPNet-mini": "ndpnet_mini"}.get(name, arch)
        old_dir = root / "horizon_error_figures/prediction_errors"
        old_signature = json.loads((old_dir / f"{stem}.json").read_text()) if (old_dir / f"{stem}.json").is_file() else None
        checkpoint_hash = digest(checkpoint) if checkpoint else "analytical CV"
        if old_signature is not None and (old_signature["checkpoint_sha256"] != checkpoint_hash or old_signature["cache_metadata"] != shared["cache_metadata"]):
            raise ValueError(f"{name}: checkpoint/cache differs from historical evaluation")
        if arch == "qcnet":
            metadata = json.loads((root / run / "snapshot_metadata.json").read_text())
            if checkpoint_hash != metadata["checkpoint_sha256"]:
                raise ValueError("QCNet snapshot hash mismatch")
        batch_size = args.ndpnet_batch_size if arch == "ndpnet" else args.batch_size
        signature = {**shared, "batch_size": batch_size, "checkpoint_sha256": checkpoint_hash}
        saved_path, sig_path = output / "predictions" / f"{stem}.npz", output / "predictions" / f"{stem}.json"
        if not args.force and saved_path.exists() and sig_path.exists() and json.loads(sig_path.read_text()) == signature:
            print(f"{name}: reuse verified diagnostics predictions", flush=True)
            with np.load(saved_path) as saved:
                pred, dist, scores = saved["pred"], saved["dist"], saved["scores"]
        else:
            print(f"{name}: infer {len(ds):,} samples", flush=True)
            model = ConstantVelocityModel(gt.shape[1], 1 / fps).to(device) if checkpoint is None else load_model_from_ckpt(checkpoint, device)
            model.eval()
            pred, dist, scores = infer(model, ds, device, batch_size)
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
            np.savez_compressed(saved_path, pred=pred, dist=dist, scores=scores)
            sig_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
        # Check every model/candidate/timestamp against the existing evaluation.
        check = {"model": name, "status": "historical_cache_unavailable", "max_abs_distance_difference": "", "top1_selection_agreement": ""}
        if old_signature is not None and (old_dir / f"{stem}.npz").is_file():
            with np.load(old_dir / f"{stem}.npz") as old:
                np.testing.assert_allclose(dist, old["dist"], atol=2e-4, rtol=2e-5)
                np.testing.assert_array_equal(scores.argmax(axis=1), old["scores"].argmax(axis=1))
                check.update(status="passed", max_abs_distance_difference=float(np.abs(dist - old["dist"]).max()), top1_selection_agreement=1.0)
        checks.append(check)
        per_sample = top1_metrics(pred, gt, valid, 1 / fps, origin)
        # Independent agreement check between vector-based and historical distance-based ADE/FDE.
        b = np.arange(len(ds))
        selected_dist = dist[b, scores.argmax(axis=1)]
        np.testing.assert_allclose(per_sample["mlADE"], np.where(valid, selected_dist, 0).sum(axis=1) / valid.sum(axis=1), atol=2e-5, rtol=2e-6)
        last = np.where(valid, np.arange(valid.shape[1]), -1).max(axis=1)
        np.testing.assert_allclose(per_sample["mlFDE"], selected_dist[b, last], atol=2e-5, rtol=2e-6)
        consistency_checks.append({"model": name, "ADE_FDE_consistency": "passed", "finite_metrics": bool(all(np.isfinite(v).all() for v in per_sample.values()))})
        ade_candidates = (np.where(valid[:, None], dist, 0).sum(axis=2) / valid.sum(axis=1)[:, None]).min(axis=1)
        fde_candidates = dist[b[:, None], np.arange(dist.shape[1])[None, :], last[:, None]].min(axis=1)
        for scope, indices in subsets.items():
            row = {"scenario": scope, "model": name, "n_samples": len(indices), "modes": dist.shape[1]}
            row.update({k: float(np.nanmean(v[indices])) for k, v in per_sample.items()})
            row.update({"minADE": float(ade_candidates[indices].mean()), "minFDE": float(fde_candidates[indices].mean()),
                        "p95SceneMaxDE": float(np.quantile(per_sample["top1MaxDE"][indices], .95))})
            rows.append(row)
        for i in range(len(ds)):
            meta = ds.rows[ds.index[i]]
            all_sample_rows.append({"model": name, "sample_index": i, "site": meta["site"],
                                    "csv": meta["csv"], "ego_id": meta["ego_id"],
                                    **{k: float(v[i]) for k, v in per_sample.items()}})
        protocol["models"][name] = {"checkpoint": str(checkpoint) if checkpoint else "analytical CV", **signature, **checkpoint_metadata}
        print(f"{name}: {json.dumps(rows[-3], ensure_ascii=False)}; seconds={time.perf_counter()-start:.1f}", flush=True)
        # Save completed results incrementally, so long inference is resumable.
        write_csv(output / "top1_metrics.csv", rows)
        write_csv(output / "historical_prediction_checks.csv", checks)
        write_csv(output / "metric_consistency_checks.csv", consistency_checks)
        (output / "protocol.json").write_text(json.dumps(protocol, indent=2), encoding="utf-8")
    write_csv(output / "top1_metrics_by_sample.csv", all_sample_rows)
    (output / "top1_metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    write_report(output, rows, protocol)
    for scope in subsets:
        write_csv(output / f"top1_metrics_{scope}.csv", [row for row in rows if row["scenario"] == scope])
    print(f"Completed -> {output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
