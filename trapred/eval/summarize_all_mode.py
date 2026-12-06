"""Summarize the final cumulative K6 model overall and by site."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path


METRICS = (
    "minADE", "minFDE", "top3ADE", "top3FDE", "mlADE", "mlFDE",
    "selectionGapADE", "selectionGapFDE", "oracleModeRate", "MR2", "MR5",
)


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _best_epoch(path: Path) -> int | str:
    if not path.exists():
        return ""
    history = _read(path)
    if not history:
        return ""
    return min(
        history, key=lambda row: row.get("checkpoint_score", float("inf"))
    ).get("epoch", "")


def _write(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8-sig") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--prefix", required=True)
    parser.add_argument("--split", choices=("val", "test"), default="test")
    parser.add_argument(
        "--output-stem", default=None,
        help="optional filename stem; defaults to <prefix>_<split>",
    )
    args = parser.parse_args(argv)

    run = args.root / f"{args.prefix}-cumulative6"
    metrics_path = run / f"metrics_{args.split}_mat_cvae.json"
    if not metrics_path.is_file():
        raise SystemExit(f"Missing final-model metrics: {metrics_path}")
    metrics = _read(metrics_path)
    keys = {"variant": "cumulative6", "modes": 6, "split": args.split}
    rows = [{**keys, "best_epoch": _best_epoch(run / "history_mat_cvae.json"),
             **{key: metrics.get(key, "") for key in METRICS}}]
    by_site = [{**keys, "site": site, **{key: values.get(key, "") for key in METRICS}}
               for site, values in metrics.get("by_site", {}).items()]

    stem = args.output_stem or f"{args.prefix}_{args.split}"
    summary = args.root / f"{stem}_summary.csv"
    site_summary = args.root / f"{stem}_by_site.csv"
    _write(summary, rows)
    print("summary ->", summary)
    if by_site:
        _write(site_summary, by_site)
        print("by-site ->", site_summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
