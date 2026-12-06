"""Summarize independently retrained ablations of the proposed K=6 model."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


VARIANTS = {
    "no_map": ("architecture", "w/o map context"),
    "no_social_context": ("architecture", "w/o social context"),
    "no_cv_anchor": ("architecture", "w/o constant-velocity anchor"),
    "no_cumulative_residual": (
        "architecture", "w/o cumulative residual decoder",
    ),
    "simple_scorer": ("architecture", "w/o enhanced candidate scorer"),
    "all_candidates": ("objective", "all 6 candidates instead of top 3"),
    "no_oracle_top3": ("objective", "w/o oracle Top-3 regression"),
}

METRICS = (
    "minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE",
    "selectionGapADE", "selectionGapFDE", "oracleModeRate",
    "oracleFDEModeRate", "selectedFDERank", "MR2", "MR5",
    "feasibleModeRate", "selectedFeasibleRate",
)
DELTA_METRICS = (
    "minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE",
    "selectionGapADE", "selectionGapFDE", "MR2", "MR5",
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _best_epoch(run_dir: Path) -> int | str:
    path = run_dir / "history_mat_cvae.json"
    if not path.exists():
        return ""
    history = _read(path)
    if not history:
        return ""
    return min(
        history, key=lambda row: row.get("checkpoint_score", float("inf"))
    ).get("epoch", "")


def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _metric_fields(metrics: dict, reference: dict) -> dict:
    fields = {key: metrics.get(key, "") for key in METRICS}
    if metrics.get("mlADE") is not None and metrics.get("mlFDE") is not None:
        fields["reliableScore"] = (
            float(metrics["mlADE"]) + 0.25 * float(metrics["mlFDE"])
        )
    else:
        fields["reliableScore"] = ""
    for key in DELTA_METRICS:
        value = metrics.get(key)
        baseline = reference.get(key)
        fields[f"delta_{key}_vs_proposed"] = (
            float(value) - float(baseline)
            if value is not None and baseline is not None else ""
        )
    return fields


def _write_markdown(path: Path, rows: list[dict]) -> None:
    columns = (
        "variant", "label", "best_epoch", "minADE", "minFDE", "top3ADE",
        "top3FDE", "mlADE", "mlFDE", "oracleFDEModeRate",
        "selectedFDERank", "MR2", "MR5", "reliableScore",
    )
    lines = [
        "# Proposed K=6 ablation summary",
        "",
        "All ablations are independently retrained with the same data split, "
        "seed, optimization budget, and candidate count as the proposed model.",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join("---" for _ in columns) + " |",
    ]
    for row in rows:
        values: list[str] = []
        for column in columns:
            value = row.get(column, "")
            values.append(f"{value:.4f}" if isinstance(value, float) else str(value))
        lines.append("| " + " | ".join(values) + " |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prefix", default="k6-formal-ablation")
    parser.add_argument("--reference-run", default="top3loss-full-cumulative6")
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument("--variants", nargs="+", choices=tuple(VARIANTS), required=True)
    parser.add_argument("--output-stem", default="k6_formal_ablation")
    args = parser.parse_args(argv)

    reference_dir = args.root / args.reference_run
    reference_path = reference_dir / f"metrics_{args.split}_mat_cvae.json"
    if not reference_path.exists():
        raise SystemExit(f"missing proposed-model metrics: {reference_path}")
    reference = _read(reference_path)

    overall: list[dict] = [{
        "variant": "proposed_k6",
        "group": "reference",
        "label": "Proposed K6 (formal)",
        "run": args.reference_run,
        "split": args.split,
        "best_epoch": _best_epoch(reference_dir),
        **_metric_fields(reference, reference),
    }]
    by_site: list[dict] = []
    for site, metrics in reference.get("by_site", {}).items():
        by_site.append({
            "variant": "proposed_k6", "group": "reference",
            "label": "Proposed K6 (formal)", "run": args.reference_run,
            "split": args.split, "site": site,
            **_metric_fields(metrics, metrics),
        })

    missing: list[Path] = []
    for variant in args.variants:
        group, label = VARIANTS[variant]
        run = f"{args.prefix}-{variant.replace('_', '-')}"
        run_dir = args.root / run
        metric_path = run_dir / f"metrics_{args.split}_mat_cvae.json"
        if not metric_path.exists():
            missing.append(metric_path)
            continue
        metrics = _read(metric_path)
        overall.append({
            "variant": variant, "group": group, "label": label, "run": run,
            "split": args.split, "best_epoch": _best_epoch(run_dir),
            **_metric_fields(metrics, reference),
        })
        for site, site_metrics in metrics.get("by_site", {}).items():
            reference_site = reference.get("by_site", {}).get(site, {})
            by_site.append({
                "variant": variant, "group": group, "label": label, "run": run,
                "split": args.split, "site": site,
                **_metric_fields(site_metrics, reference_site),
            })

    if missing:
        joined = "\n  ".join(str(path) for path in missing)
        raise SystemExit(f"ablation suite is incomplete; missing:\n  {joined}")

    summary = args.root / f"{args.output_stem}_{args.split}_summary.csv"
    site_summary = args.root / f"{args.output_stem}_{args.split}_by_site.csv"
    markdown = args.root / f"{args.output_stem}_{args.split}_summary.md"
    _write_csv(summary, overall)
    _write_csv(site_summary, by_site)
    _write_markdown(markdown, overall)
    print("completed variants:", ", ".join(row["variant"] for row in overall))
    print("summary ->", summary)
    print("by-site ->", site_summary)
    print("markdown ->", markdown)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
