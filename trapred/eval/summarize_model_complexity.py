"""Summarize current checkpoint sizes and plot parameters versus test minFDE."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch

from fig.comparison.metric_charts import plot_model_complexity as plot
from trapred.models.factory import load_model_from_ckpt


K6_MODEL_SPEC = (
    ("Ours-Simplified-K6", "proposed", 6,
     "top3loss-full-cumulative6/best_mat_cvae.pt",
     "top3loss-full-cumulative6/metrics_test_mat_cvae.json"),
)
K15_MODEL_SPEC = (
    ("Ours-Simplified-K15", "proposed", 15,
     "top3loss-full-cumulative15/best_mat_cvae.pt",
     "top3loss-full-cumulative15/metrics_test_mat_cvae.json"),
)
BASELINE_MODEL_SPECS = (
    ("Transformer", "baseline", 6,
     "baseline-transformer-8s6s-v2/best_transformer.pt",
     "baseline-transformer-8s6s-v2/metrics_test_transformer.json"),
    ("LSTM", "baseline", 6,
     "baseline-lstm-8s6s-v2/best_lstm.pt",
     "baseline-lstm-8s6s-v2/metrics_test_lstm.json"),
    ("CVAE", "baseline", 6,
     "baseline-cvae-8s6s-v2/best_cvae.pt",
     "baseline-cvae-8s6s-v2/metrics_test_cvae.json"),
    ("LaneGCN", "baseline", 6,
     "baseline-lanegcn-8s6s/best_lanegcn.pt",
     "baseline-lanegcn-8s6s/metrics_test_lanegcn.json"),
    ("HiVT", "baseline", 6,
     "baseline-hivt-8s6s/best_hivt.pt",
     "baseline-hivt-8s6s/metrics_test_hivt.json"),
    ("CV", "analytical", 1, None, "metrics_test_cv.json"),
)

METRIC_FIELDS = (
    "minADE", "minFDE", "top3ADE", "top3FDE", "top5ADE", "top5FDE",
    "mlADE", "mlFDE", "selectionGapADE", "selectionGapFDE",
    "oracleModeRate", "MR2", "MR5",
)


def collect(root: Path, include_k15: bool = False) -> list[dict]:
    rows = []
    specs = (
        K6_MODEL_SPEC
        + (K15_MODEL_SPEC if include_k15 else ())
        + BASELINE_MODEL_SPECS
    )
    if (root / "baseline-ndpnet-8s6s/metrics_test_ndpnet.json").is_file():
        specs += (("NDPNet", "baseline", 6,
                   "baseline-ndpnet-8s6s/best_ndpnet.pt",
                   "baseline-ndpnet-8s6s/metrics_test_ndpnet.json"),)
    if (root / "baseline-ndpnet-mini-8s6s/metrics_test_ndpnet.json").is_file():
        specs += (("NDPNet-mini", "baseline", 6,
                   "baseline-ndpnet-mini-8s6s/best_ndpnet.pt",
                   "baseline-ndpnet-mini-8s6s/metrics_test_ndpnet.json"),)
    if (root / "baseline-qcnet-8s6s/metrics_test_qcnet.json").is_file():
        specs += (("QCNet", "baseline", 6,
                   "baseline-qcnet-8s6s/best_qcnet.pt",
                   "baseline-qcnet-8s6s/metrics_test_qcnet.json"),)
    if (root / "baseline-rrb-adapted-wide-k2/metrics_test_rrb_adapted.json").is_file():
        specs += (("RRB-Adapted", "baseline", 2,
                   "baseline-rrb-adapted-wide-k2/best_rrb_adapted.pt",
                   "baseline-rrb-adapted-wide-k2/metrics_test_rrb_adapted.json"),)
    if (root / "baseline-edgevtp-8s6s/metrics_test_edgevtp.json").is_file():
        specs += (("EdgeVTP", "baseline", 1,
                   "baseline-edgevtp-8s6s/best_edgevtp.pt",
                   "baseline-edgevtp-8s6s/metrics_test_edgevtp.json"),)
    if (root / "baseline-tamba-adapted-8s6s/metrics_test_tamba_adapted.json").is_file():
        specs += (("Tamba-Adapted", "baseline", 6,
                   "baseline-tamba-adapted-8s6s/best_tamba_adapted.pt",
                   "baseline-tamba-adapted-8s6s/metrics_test_tamba_adapted.json"),)
    for name, family, modes, checkpoint_relative, metrics_relative in specs:
        metrics_path = root / metrics_relative
        if not metrics_path.is_file():
            raise FileNotFoundError(metrics_path)
        metrics = json.loads(metrics_path.read_text(encoding="utf-8"))
        if checkpoint_relative is None:
            checkpoint = "analytical constant velocity"
            architecture = "cv"
            total_parameters = 0
            trainable_parameters = 0
        else:
            checkpoint_path = root / checkpoint_relative
            if not checkpoint_path.is_file():
                raise FileNotFoundError(checkpoint_path)
            model = load_model_from_ckpt(checkpoint_path, torch.device("cpu"))
            total_parameters = sum(parameter.numel() for parameter in model.parameters())
            trainable_parameters = sum(
                parameter.numel() for parameter in model.parameters()
                if parameter.requires_grad
            )
            blob = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
            architecture = str(blob.get("arch", model.__class__.__name__))
            checkpoint = str(checkpoint_path)
            del model, blob
        rows.append({
            "model": name,
            "family": family,
            "architecture": architecture,
            "modes": modes,
            "total_parameters": total_parameters,
            "parameters_million": total_parameters / 1_000_000.0,
            "trainable_parameters": trainable_parameters,
            **{field: metrics.get(field, "") for field in METRIC_FIELDS},
            "checkpoint": checkpoint,
            "metrics_file": str(metrics_path),
        })
    return rows


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0])
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/MultiSiteRenminluV4")
    )
    parser.add_argument(
        "--output-dir", type=Path,
        default=Path("outputs/MultiSiteRenminluV4/model_complexity_current"),
    )
    parser.add_argument(
        "--include-k15", action="store_true",
        help="include the optional K=15 proposed model",
    )
    args = parser.parse_args(argv)
    rows = collect(args.root, include_k15=args.include_k15)
    output_csv = args.output_dir / "current_model_parameters_and_metrics.csv"
    output_png = args.output_dir / "parameters_vs_minFDE6.png"
    output_pdf = args.output_dir / "parameters_vs_minFDE6.pdf"
    write_csv(output_csv, rows)
    plot(rows, output_png, output_pdf)
    print(f"table -> {output_csv}")
    print(f"figure -> {output_png}")
    print(f"vector figure -> {output_pdf}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
