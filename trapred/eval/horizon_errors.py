"""Evaluate fixed-model trajectory predictions across horizons and test subsets."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from trapred.data.dataset import SceneDataset
from trapred.eval.evaluate_cv import ConstantVelocityModel
from trapred.models.attention import configure_attention_backend
from trapred.models.factory import load_model_from_ckpt


QCNET_SNAPSHOT = Path("qcnet_snapshot_tests/qcnet-interim-20261028-epoch27-run2")
RRB_ADAPTED_RUN = "baseline-rrb-adapted-wide-k2"

SPECS = (
    ("Proposed K6", "top3loss-full-cumulative6", "mat_cvae"),
    ("Transformer", "baseline-transformer-8s6s-v2", "transformer"),
    ("LSTM", "baseline-lstm-8s6s-v2", "lstm"),
    ("CVAE", "baseline-cvae-8s6s-v2", "cvae"),
    ("LaneGCN", "baseline-lanegcn-8s6s", "lanegcn"),
    ("HiVT", "baseline-hivt-8s6s", "hivt"),
    ("QCNet", str(QCNET_SNAPSHOT), "qcnet"),
    ("RRB-Adapted", RRB_ADAPTED_RUN, "rrb_adapted"),
    ("CV", "", "cv"),
)
METRICS = ("mlADE", "mlFDE", "minADE", "minFDE", "top3ADE", "top3FDE")


def read_csv(path: Path) -> list[dict]:
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def manifest_indices(ds: SceneDataset, path: Path) -> np.ndarray:
    """Validate the exact historical subset against the current test cache."""
    indices = []
    for row in read_csv(path):
        index = int(row["sample_index"])
        if not 0 <= index < len(ds):
            raise ValueError(f"out-of-range test index in {path}: {index}")
        actual = ds.rows[ds.index[index]]
        for key in ("site", "csv", "ego_id", "start_frame", "t_last"):
            if str(actual[key]) != row[key]:
                raise ValueError(f"{path}: test index {index} disagrees on {key}")
        indices.append(index)
    if not indices or len(set(indices)) != len(indices):
        raise ValueError(f"empty or duplicate subset in {path}")
    return np.array(indices, dtype=np.int64)


def horizon_metrics(dist: np.ndarray, scores: np.ndarray, valid: np.ndarray, *, last_valid_fde=False) -> dict:
    """Prefix ADE and exact-horizon FDE. Each ADE uses a single whole mode."""
    dist = np.asarray(dist, dtype=np.float64)
    valid = np.asarray(valid) > 0.5
    if dist.ndim != 3 or valid.shape != (dist.shape[0], dist.shape[2]):
        raise ValueError("expected distances [N,K,T] and validity [N,T]")
    if scores.shape != dist.shape[:2] or not np.isfinite(scores).all():
        raise ValueError("invalid mode scores")
    if not np.isfinite(dist).all():
        raise ValueError("non-finite prediction errors")
    counts = valid.cumsum(axis=1)
    ade = np.where(valid[:, None, :], dist, 0).cumsum(axis=2) / np.maximum(counts[:, None, :], 1)
    selected = np.argmax(scores, axis=1)
    ranked3 = np.argsort(-scores, axis=1)[:, :min(3, dist.shape[1])]
    b = np.arange(len(dist))
    ade_valid = counts > 0
    endpoint_dist = dist
    endpoint_valid = valid
    if last_valid_fde:
        last = np.maximum.accumulate(np.where(valid, np.arange(valid.shape[1]), 0), axis=1)
        endpoint_dist = np.take_along_axis(dist, last[:, None, :], axis=2)
        endpoint_valid = ade_valid

    def mean(values, mask):
        return np.divide(
            np.where(mask, values, 0).sum(axis=0), mask.sum(axis=0),
            out=np.full(values.shape[1], np.nan), where=mask.sum(axis=0) > 0,
        )

    return {
        "mlADE": mean(ade[b, selected], ade_valid),
        "mlFDE": mean(endpoint_dist[b, selected], endpoint_valid),
        "minADE": mean(ade.min(axis=1), ade_valid),
        "minFDE": mean(endpoint_dist.min(axis=1), endpoint_valid),
        "top3ADE": mean(np.take_along_axis(ade, ranked3[:, :, None], axis=1).min(axis=1), ade_valid),
        "top3FDE": mean(np.take_along_axis(endpoint_dist, ranked3[:, :, None], axis=1).min(axis=1), endpoint_valid),
        "n_ADE": ade_valid.sum(axis=0),
        "n_FDE": endpoint_valid.sum(axis=0),
    }


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@torch.no_grad()
def infer(model, ds, device, batch_size: int) -> tuple[np.ndarray, np.ndarray]:
    errors, scores = [], []
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)
    for step, batch in enumerate(loader, 1):
        # Labels are kept outside the predictor, including for CVAE models.
        inputs = {k: v.to(device) for k, v in batch.items() if k not in ("future", "future_valid")}
        out = model(inputs)
        pred = out["traj"].float().cpu().numpy()
        errors.append(np.linalg.norm(pred - batch["future"].numpy()[:, None], axis=-1))
        scores.append(out["pi"].float().cpu().numpy())
        if step == 1 or step % 100 == 0 or step == len(loader):
            print(f"  batch {step}/{len(loader)}", flush=True)
    return np.concatenate(errors), np.concatenate(scores)


def references(root: Path, scenario: str, name: str, run: str, arch: str) -> dict:
    if arch == "rrb_adapted" and scenario != "all":
        return json.loads((root / run / f"{scenario}_only_test" /
                           f"metrics_{scenario}_RRB-Adapted.json").read_text())["overall"]
    if arch == "qcnet":
        titles = {"all": "All scenarios", "merge": "Merge area", "congested": "Congested area"}
        return next(row for row in read_csv(root / run / "qcnet_three_scenarios.csv")
                    if row["scenario"] == titles[scenario])
    if scenario == "all":
        path = root / run / f"metrics_test_{arch}.json" if run else root / "metrics_test_cv.json"
        return json.loads(path.read_text(encoding="utf-8"))
    directory = f"{scenario}_only_test" + ("_formal_k6" if name == "Proposed K6" else "")
    source = json.loads((root / directory / f"{scenario}_only_report.json").read_text(encoding="utf-8"))
    return source["results"]["Ours-Top3Loss-K6" if name == "Proposed K6" else name]["overall"]


def evaluate_horizons(
    root: Path, output: Path, *, device_name: str, batch_size: int,
    qcnet_snapshot: Path | None = None, reuse_baseline_predictions: bool = False,
) -> tuple[list[dict], dict, list[dict]]:
    cache_dir = output / "prediction_errors"
    cache_dir.mkdir(exist_ok=True)
    ds = SceneDataset(root / "cache", "test")
    fps = float(ds.meta["fps"])
    subsets = {"all": np.arange(len(ds))}
    manifests = {}
    for scenario in ("merge", "congested"):
        path = root / f"{scenario}_only_test" / f"{scenario}_cases.csv"
        subsets[scenario] = manifest_indices(ds, path)
        manifests[scenario] = {"path": str(path), "sha256": digest(path)}
        formal = root / f"{scenario}_only_test_formal_k6" / f"{scenario}_cases.csv"
        if not np.array_equal(subsets[scenario], manifest_indices(ds, formal)):
            raise ValueError(f"formal K6 and baseline {scenario} subsets differ")
    valid = np.array(ds.future_valid[ds.index]) > 0.5
    configure_attention_backend("math")
    # Avoid the fused Windows inference path, using full fp32 evaluation.
    torch.backends.mha.set_fastpath_enabled(False)
    torch.set_num_threads(4)
    device = torch.device(device_name)
    source_hash = hashlib.sha256("".join(
        digest(p) for p in sorted((Path(__file__).resolve().parents[1] / "models").glob("*.py"))
    ).encode()).hexdigest()
    shared = {"cache_metadata": digest(root / "cache/meta.json"), "source": source_hash,
              "batch_size": batch_size, "device": device_name, "fp32": True,
              "mha_fastpath": False, "torch": torch.__version__}
    rows, checks, provenance = [], [], {}
    for name, run, arch in SPECS:
        if arch == "qcnet" and qcnet_snapshot:
            run = str(qcnet_snapshot.resolve())
        checkpoint = root / run / f"best_{arch}.pt" if run else None
        if arch == "qcnet":
            metadata = json.loads((root / run / "snapshot_metadata.json").read_text())
            if digest(checkpoint) != metadata["checkpoint_sha256"]:
                raise ValueError("QCNet snapshot differs from its recorded evaluation checkpoint")
        signature = {**shared, "checkpoint_sha256": digest(checkpoint) if checkpoint else "analytical CV"}
        stem = arch if name != "Proposed K6" else "proposed_k6"
        npz_path, signature_path = cache_dir / f"{stem}.npz", cache_dir / f"{stem}.json"
        saved_signature = json.loads(signature_path.read_text()) if signature_path.exists() else None
        reuse_original = (reuse_baseline_predictions and
                          saved_signature is not None and all(
                              saved_signature.get(key) == signature[key]
                              for key in ("cache_metadata", "checkpoint_sha256")))
        if npz_path.exists() and (saved_signature == signature or reuse_original):
            print(f"{name}: reuse verified predictions", flush=True)
            with np.load(npz_path) as saved:
                dist, scores = saved["dist"], saved["scores"]
            # Retain the actual source/runtime of the historical predictions.
            signature = saved_signature
        else:
            print(f"{name}: evaluate {len(ds):,} test samples", flush=True)
            model = ConstantVelocityModel(ds.future.shape[1], 1 / fps).to(device) if checkpoint is None else load_model_from_ckpt(checkpoint, device)
            model.eval()
            dist, scores = infer(model, ds, device, batch_size)
            np.savez_compressed(npz_path, dist=dist, scores=scores)
            signature_path.write_text(json.dumps(signature, indent=2), encoding="utf-8")
            del model
            if device.type == "cuda":
                torch.cuda.empty_cache()
        expected_modes = {"cv": 1, "rrb_adapted": 2}.get(arch, 6)
        if dist.shape != (len(ds), expected_modes, 60):
            raise ValueError(f"unexpected prediction shape for {name}: {dist.shape}")
        provenance[name] = {"checkpoint": str(checkpoint) if checkpoint else "analytical CV", **signature}
        for scenario, indices in subsets.items():
            result = horizon_metrics(dist[indices], scores[indices], valid[indices])
            historical = horizon_metrics(dist[indices], scores[indices], valid[indices], last_valid_fde=True)
            ref = references(root, scenario, name, run, arch)
            for metric in METRICS:
                reference_metric = metric.replace("top3", "min") if arch == "cv" else metric
                expected = float(ref[reference_metric])
                actual = float(historical[metric][-1])
                checks.append({"scenario": scenario, "model": name, "metric": metric,
                               "existing_6s": expected, "recomputed_6s": actual,
                               "abs_difference": abs(expected - actual),
                               "passed": bool(np.isclose(actual, expected, atol=0.005, rtol=0))})
            for t in range(dist.shape[2]):
                rows.append({"scenario": scenario, "model": name, "modes": dist.shape[1],
                             "n_samples": len(indices), "horizon_s": (t + 1) / fps,
                             "n_ADE": int(result["n_ADE"][t]), "n_FDE": int(result["n_FDE"][t]),
                             **{key: float(result[key][t]) for key in METRICS}})
    for filename, records in (("horizon_errors.csv", rows), ("verification_6s.csv", checks)):
        with (output / filename).open("w", newline="", encoding="utf-8-sig") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(records)
    report = {"split": "test", "fps": fps, "observation_s": 8, "prediction_s": 6,
              "scenario_counts": {key: len(value) for key, value in subsets.items()},
              "subset_manifests": manifests, "models": provenance,
              "ADE_policy": "Mean valid prefix positions per sample, then mean over samples with any valid prefix",
              "FDE_plot_policy": "Exact horizon endpoint, only samples valid at that horizon",
              "FDE_verification_policy": "Last valid endpoint within prefix, matching existing reports",
              "verification_absolute_tolerance_m": 0.005,
              "valid_endpoints_6s": {key: int(valid[value, -1].sum()) for key, value in subsets.items()},
              "verification_passed": all(row["passed"] for row in checks),
              "max_absolute_difference_6s": max(row["abs_difference"] for row in checks),
              "excluded": {}}
    return rows, report, checks
