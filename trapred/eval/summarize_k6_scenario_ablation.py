"""Summarize six trajectory-error metrics for formal K6 scenario ablations."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path


METRICS = ("minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE")
LABELS = {
    "no_map": "w/o Map context",
    "no_social_context": "w/o Social context",
    "no_cv_anchor": "w/o CV anchor",
    "no_cumulative_residual": "w/o Cumulative residual",
    "simple_scorer": "w/o Enhanced scorer",
    "all_candidates": "All-6 candidate supervision",
    "no_oracle_top3": "w/o Oracle Top-3 regression",
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--root", type=Path, default=Path("outputs/MultiSiteRenminluV4")
    )
    args = parser.parse_args()
    rows = []
    lines = [
        "# Formal K6 ablation results by scenario", "",
        "Test checkpoints selected on validation Reliable score. "
        "Raw model scores without safety reranking. Errors are in metres.", "",
    ]
    for scenario, title, count_key, count in (
        ("merge", "Merge area", "merge_count", 86),
        ("congested", "Congested area", "congested_count", 2834),
    ):
        reference_dir = args.root / f"{scenario}_only_test_formal_k6"
        variant_dir = args.root / f"k6_formal_ablation_{scenario}_test"
        manifest = f"{scenario}_cases.csv"
        if (reference_dir / manifest).read_bytes() != (variant_dir / manifest).read_bytes():
            raise ValueError(f"{scenario}: case manifests differ")
        report = json.loads(
            (variant_dir / f"{scenario}_only_report.json").read_text(encoding="utf-8")
        )
        if report[count_key] != count:
            raise ValueError(f"{scenario}: unexpected sample count")
        reference = json.loads(
            (reference_dir / f"metrics_{scenario}_Ours-Top3Loss-K6.json").read_text(
                encoding="utf-8"
            )
        )["overall"]
        results = [("proposed_k6", "Proposed", reference)]
        for variant, label in LABELS.items():
            metrics = report["results"][variant]["overall"]
            results.append((variant, label, metrics))
        lines.extend([
            f"## {title} (n = {count:,})", "",
            "| Model | MinADE | MinFDE | Top3 ADE | Top3 FDE | MlADE | MlFDE |",
            "|---|---:|---:|---:|---:|---:|---:|",
        ])
        for variant, label, metrics in results:
            values = {key: float(metrics[key]) for key in METRICS}
            if not all(math.isfinite(value) for value in values.values()):
                raise ValueError(f"{scenario}/{variant}: non-finite metrics")
            rows.append({"scenario": scenario, "variant": variant, "model": label, **values})
            lines.append("| " + label + " | " + " | ".join(
                f"{values[key]:.3f}" for key in METRICS
            ) + " |")
        lines.append("")
        print(f"{scenario}: {count} identical cases, {len(results)} models")
    stem = args.root / "k6_formal_ablation_scenarios_six_metrics"
    with stem.with_suffix(".csv").open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    stem.with_suffix(".md").write_text("\n".join(lines), encoding="utf-8")
    print("summary ->", stem.with_suffix(".md"))


if __name__ == "__main__":
    main()
