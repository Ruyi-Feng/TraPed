"""Combine aligned 8 s -> 6 s model JSON files into UTF-8 CSV tables."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


MODELS = {
    "CV": ("metrics_test_cv.json", "cv"),
    "LSTM": ("baseline-lstm-8s6s-v2/metrics_test_lstm.json", "lstm"),
    "Transformer": (
        "baseline-transformer-8s6s-v2/metrics_test_transformer.json", "transformer"
    ),
    "CVAE": ("baseline-cvae-8s6s-v2/metrics_test_cvae.json", "cvae"),
    "LaneGCN": (
        "baseline-lanegcn-8s6s/metrics_test_lanegcn.json", "lanegcn"
    ),
    "HiVT": (
        "baseline-hivt-8s6s/metrics_test_hivt.json", "hivt"
    ),
}
FIELDS = (
    "minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE",
    "selectionGapADE", "selectionGapFDE", "oracleModeRate", "MR2", "MR5",
)


def _value(data: dict, key: str):
    """Fill deterministic-CV equivalents for multimodal-only columns."""
    if key in data:
        return data[key]
    cv_fallback = {
        "top3ADE": "minADE", "top3FDE": "minFDE",
        "selectionGapADE": None, "selectionGapFDE": None,
        "oracleModeRate": None,
    }
    source = cv_fallback.get(key)
    if source is not None:
        return data.get(source, "")
    if key in ("selectionGapADE", "selectionGapFDE"):
        return 0.0 if data.get("minADE") == data.get("mlADE") else ""
    if key == "oracleModeRate":
        return 1.0 if data.get("minADE") == data.get("mlADE") else ""
    return ""


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = ["model", "architecture", "site", *FIELDS]
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument(
        "--ours-run", default="v4-joint-prior-8s6s-renminlu",
        help="run directory containing the fixed v4 joint-prior metrics",
    )
    args = parser.parse_args(argv)
    models = dict(MODELS)
    if (args.root / "baseline-tamba-adapted-8s6s/metrics_test_tamba_adapted.json").is_file():
        models["Tamba-Adapted"] = ("baseline-tamba-adapted-8s6s/metrics_test_tamba_adapted.json", "tamba_adapted")
    if (args.root / "baseline-edgevtp-8s6s/metrics_test_edgevtp.json").is_file():
        models["EdgeVTP (K=1)"] = ("baseline-edgevtp-8s6s/metrics_test_edgevtp.json", "edgevtp")
    if (args.root / "baseline-ndpnet-8s6s/metrics_test_ndpnet.json").is_file():
        models["NDPNet"] = ("baseline-ndpnet-8s6s/metrics_test_ndpnet.json", "ndpnet")
    if (args.root / "baseline-ndpnet-mini-8s6s/metrics_test_ndpnet.json").is_file():
        models["NDPNet-mini"] = ("baseline-ndpnet-mini-8s6s/metrics_test_ndpnet.json", "ndpnet")
    if (args.root / "baseline-qcnet-8s6s/metrics_test_qcnet.json").is_file():
        models["QCNet"] = ("baseline-qcnet-8s6s/metrics_test_qcnet.json", "qcnet")
    if (args.root / "baseline-rrb-8s6s-k2/metrics_test_rrb.json").is_file():
        models["RRB_M (K=2)"] = ("baseline-rrb-8s6s-k2/metrics_test_rrb.json", "rrb")
    if (args.root / "baseline-rrb-adapted-wide-k2/metrics_test_rrb_adapted.json").is_file():
        models["RRB-Adapted (K=2)"] = ("baseline-rrb-adapted-wide-k2/metrics_test_rrb_adapted.json", "rrb_adapted")
    models["Ours-V4-Joint-Prior"] = (
        f"{args.ours_run}/metrics_test_mat_cvae.json", "mat_cvae"
    )
    overall, by_site = [], []
    missing = []
    for name, (relative, arch) in models.items():
        path = args.root / relative
        if not path.exists():
            missing.append(str(path))
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        overall.append({
            "model": name, "architecture": arch, "site": "ALL",
            **{key: _value(data, key) for key in FIELDS},
        })
        for site, values in data.get("by_site", {}).items():
            by_site.append({
                "model": name, "architecture": arch, "site": site,
                **{key: _value(values, key) for key in FIELDS},
            })
    if not overall:
        raise SystemExit("no completed baseline metric files found")
    _write(args.root / "baseline_8s6s_summary.csv", overall)
    _write(args.root / "baseline_8s6s_by_site.csv", by_site)
    _write(args.root / "model_comparison_8s6s_summary.csv", overall)
    _write(args.root / "model_comparison_8s6s_by_site.csv", by_site)
    print("completed models:", ", ".join(row["model"] for row in overall))
    if missing:
        print("not completed:")
        for path in missing:
            print(" -", path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
