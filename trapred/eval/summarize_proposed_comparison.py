"""Compare the simplified K=6 model with completed 8 s -> 6 s baselines."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


K6_MODEL = (
    (
        "Ours-Simplified-K6", "proposed", "mat_cvae", 6,
        "top3loss-full-cumulative6/metrics_test_mat_cvae.json",
    ),
)
K15_MODEL = (
    (
        "Ours-Simplified-K15", "proposed", "mat_cvae", 15,
        "top3loss-full-cumulative15/metrics_test_mat_cvae.json",
    ),
)
BASELINES = (
    ("Transformer", "baseline", "transformer", 6,
     "baseline-transformer-8s6s-v2/metrics_test_transformer.json"),
    ("LSTM", "baseline", "lstm", 6,
     "baseline-lstm-8s6s-v2/metrics_test_lstm.json"),
    ("CVAE", "baseline", "cvae", 6,
     "baseline-cvae-8s6s-v2/metrics_test_cvae.json"),
    ("LaneGCN", "baseline", "lanegcn", 6,
     "baseline-lanegcn-8s6s/metrics_test_lanegcn.json"),
    ("HiVT", "baseline", "hivt", 6,
     "baseline-hivt-8s6s/metrics_test_hivt.json"),
    ("CV", "analytical", "cv", 1, "metrics_test_cv.json"),
)

FIELDS = (
    "minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE",
    "selectionGapADE", "selectionGapFDE", "oracleModeRate",
    "oracleFDEModeRate", "selectedFDERank", "MR2", "MR5",
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _value(data: dict, key: str):
    if key in data:
        return data[key]
    if key == "top3ADE":
        return data.get("minADE", "")
    if key == "top3FDE":
        return data.get("minFDE", "")
    if key in ("selectionGapADE", "selectionGapFDE"):
        return 0.0 if data.get("minADE") == data.get("mlADE") else ""
    if key in ("oracleModeRate", "oracleFDEModeRate"):
        return 1.0 if data.get("minADE") == data.get("mlADE") else ""
    if key == "selectedFDERank":
        return 1.0 if data.get("minADE") == data.get("mlADE") else ""
    return ""


def _row(
    name: str, family: str, architecture: str, modes: int,
    site: str, data: dict,
) -> dict:
    return {
        "model": name,
        "family": family,
        "architecture": architecture,
        "modes": modes,
        "site": site,
        **{field: _value(data, field) for field in FIELDS},
    }


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_markdown(path: Path, rows: list[dict]) -> None:
    columns = (
        "model", "modes", "minADE", "minFDE", "top3ADE", "top3FDE",
        "mlADE", "mlFDE", "MR2", "MR5",
    )
    lines = [
        "# Simplified proposed models versus baselines",
        "",
        "All results use the same four-site test split, 8 s observation, and "
        "6 s prediction horizon.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values = []
        for column in columns:
            value = row.get(column, "")
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/MultiSiteRenminluV4")
    )
    parser.add_argument("--output-stem", default="simplified_main_vs_baselines")
    parser.add_argument(
        "--include-k15", action="store_true",
        help="include the optional K=15 proposed model",
    )
    args = parser.parse_args(argv)

    overall: list[dict] = []
    by_site: list[dict] = []
    missing: list[Path] = []
    models = K6_MODEL + (K15_MODEL if args.include_k15 else ()) + BASELINES
    tamba_metrics = "baseline-tamba-adapted-8s6s/metrics_test_tamba_adapted.json"
    if (args.root / tamba_metrics).is_file():
        models += (("Tamba-Adapted", "baseline", "tamba_adapted", 6, tamba_metrics),)
    edgevtp_metrics = "baseline-edgevtp-8s6s/metrics_test_edgevtp.json"
    if (args.root / edgevtp_metrics).is_file():
        models += (("EdgeVTP", "baseline", "edgevtp", 1, edgevtp_metrics),)
    ndpnet_metrics = "baseline-ndpnet-8s6s/metrics_test_ndpnet.json"
    if (args.root / ndpnet_metrics).is_file():
        models += (("NDPNet", "baseline", "ndpnet", 6, ndpnet_metrics),)
    mini_metrics = "baseline-ndpnet-mini-8s6s/metrics_test_ndpnet.json"
    if (args.root / mini_metrics).is_file():
        models += (("NDPNet-mini", "baseline", "ndpnet", 6, mini_metrics),)
    qcnet_metrics = "baseline-qcnet-8s6s/metrics_test_qcnet.json"
    if (args.root / qcnet_metrics).is_file():
        models += (("QCNet", "baseline", "qcnet", 6, qcnet_metrics),)
    adapted_rrb_metrics = "baseline-rrb-adapted-wide-k2/metrics_test_rrb_adapted.json"
    if (args.root / adapted_rrb_metrics).is_file():
        models += (("RRB-Adapted", "baseline", "rrb_adapted", 2, adapted_rrb_metrics),)
    for name, family, architecture, modes, relative in models:
        path = args.root / relative
        if not path.exists():
            missing.append(path)
            continue
        data = _read(path)
        overall.append(_row(name, family, architecture, modes, "ALL", data))
        for site, values in data.get("by_site", {}).items():
            by_site.append(
                _row(name, family, architecture, modes, site, values)
            )

    if missing:
        joined = "\n  ".join(str(path) for path in missing)
        raise SystemExit(f"comparison is incomplete; missing:\n  {joined}")

    summary = args.root / f"{args.output_stem}_test_summary.csv"
    site_summary = args.root / f"{args.output_stem}_test_by_site.csv"
    markdown = args.root / f"{args.output_stem}_test_summary.md"
    _write_csv(summary, overall)
    _write_csv(site_summary, by_site)
    _write_markdown(markdown, overall)
    print("completed models:", ", ".join(row["model"] for row in overall))
    print("summary ->", summary)
    print("by-site ->", site_summary)
    print("markdown ->", markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
