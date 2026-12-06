"""Chunked compatibility and quality audit for Ozone trajectory CSV files."""
from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import sys
from typing import Iterable

import numpy as np

# Keep the same safe pandas import policy as the production trajectory loader.
from trapred.data import citysim as _citysim  # noqa: F401
import pandas as pd


def _configure_utf8_console() -> None:
    """Keep Chinese Windows paths readable in redirected console output."""
    for stream_name in ("stdout", "stderr"):
        stream = getattr(sys, stream_name, None)
        if stream is not None and hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="backslashreplace")


REQUIRED_COLUMNS = (
    "frameNum", "carId", "laneId", "carCenterX", "carCenterY",
    "boundingBox1X", "boundingBox1Y", "boundingBox2X", "boundingBox2Y",
    "boundingBox3X", "boundingBox3Y", "boundingBox4X", "boundingBox4Y",
    "carCenterXm", "carCenterYm",
    "boundingBox1Xm", "boundingBox1Ym", "boundingBox2Xm", "boundingBox2Ym",
    "boundingBox3Xm", "boundingBox3Ym", "boundingBox4Xm", "boundingBox4Ym",
)
OPTIONAL_COLUMNS = ("heading", "course", "speed", "objClass")
KEY_COLUMNS = ("frameNum", "carId", "laneId")
GEOMETRY_COLUMNS = tuple(c for c in REQUIRED_COLUMNS if c not in KEY_COLUMNS)


@dataclass
class CsvAudit:
    file: str
    rows: int = 0
    vehicles: int = 0
    frame_min: int | None = None
    frame_max: int | None = None
    lane_counts: dict[str, int] = field(default_factory=dict)
    class_counts: dict[str, int] = field(default_factory=dict)
    duplicate_keys: int = 0
    nonmonotonic_track_steps: int = 0
    frame_gaps: int = 0
    missing_values: int = 0
    nonfinite_geometry_rows: int = 0
    noninteger_key_rows: int = 0
    invalid_lane_rows: int = 0
    invalid_bbox_rows: int = 0
    ppm_median: float | None = None
    ppm_mad: float | None = None
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)


def _counter_dict(counter: Counter) -> dict[str, int]:
    def key(value: object) -> str:
        try:
            number = float(value)
            if np.isfinite(number) and number.is_integer():
                return str(int(number))
        except (TypeError, ValueError):
            pass
        return str(value)

    return {key(k): int(v) for k, v in sorted(counter.items(), key=lambda kv: str(kv[0]))}


def _bbox_invalid_count(chunk: pd.DataFrame) -> int:
    corners = np.stack(
        [
            chunk[f"boundingBox{i}{axis}m"].to_numpy(np.float64)
            for i in range(1, 5)
            for axis in ("X", "Y")
        ],
        axis=1,
    ).reshape(-1, 4, 2)
    edge_lengths = np.linalg.norm(np.roll(corners, -1, axis=1) - corners, axis=2)
    long_side = edge_lengths.max(axis=1)
    short_side = edge_lengths.min(axis=1)
    invalid = (
        ~np.isfinite(edge_lengths).all(axis=1)
        | (long_side < 0.5)
        | (long_side > 35.0)
        | (short_side < 0.25)
        | (short_side > 6.0)
    )
    return int(invalid.sum())


def audit_csv(
    path: str | Path,
    *,
    chunksize: int,
    expected_lanes: int,
    expected_ppm: float,
    ppm_tolerance: float,
) -> CsvAudit:
    path = Path(path)
    result = CsvAudit(file=str(path.resolve()))
    header = pd.read_csv(path, nrows=0)
    missing = [name for name in REQUIRED_COLUMNS if name not in header.columns]
    if missing:
        result.errors.append(f"missing required columns: {missing}")
        return result

    usecols = list(REQUIRED_COLUMNS) + [
        name for name in OPTIONAL_COLUMNS if name in header.columns
    ]
    vehicle_ids: set[int] = set()
    lane_counts: Counter = Counter()
    class_counts: Counter = Counter()
    last_frame: dict[int, int] = {}
    ppm_samples: list[np.ndarray] = []
    rng = np.random.default_rng(0)

    for chunk in pd.read_csv(path, usecols=usecols, chunksize=chunksize):
        result.rows += len(chunk)
        result.missing_values += int(chunk[usecols].isna().sum().sum())

        key_values = chunk[list(KEY_COLUMNS)].to_numpy(np.float64)
        finite_keys = np.isfinite(key_values).all(axis=1)
        integer_keys = finite_keys & np.isclose(key_values, np.rint(key_values)).all(axis=1)
        result.noninteger_key_rows += int((~integer_keys).sum())

        geometry = chunk[list(GEOMETRY_COLUMNS)].to_numpy(np.float64)
        finite_geometry = np.isfinite(geometry).all(axis=1)
        result.nonfinite_geometry_rows += int((~finite_geometry).sum())
        valid = integer_keys & finite_geometry
        if not np.any(valid):
            continue

        good = chunk.loc[valid]
        frames = np.rint(good["frameNum"].to_numpy(np.float64)).astype(np.int64)
        cars = np.rint(good["carId"].to_numpy(np.float64)).astype(np.int64)
        lanes = np.rint(good["laneId"].to_numpy(np.float64)).astype(np.int64)
        vehicle_ids.update(int(v) for v in np.unique(cars))
        lane_counts.update(int(v) for v in lanes)
        result.invalid_lane_rows += int(((lanes < 0) | (lanes >= expected_lanes)).sum())
        if "objClass" in good.columns:
            class_counts.update(float(v) for v in good["objClass"].to_numpy())

        chunk_min, chunk_max = int(frames.min()), int(frames.max())
        result.frame_min = chunk_min if result.frame_min is None else min(result.frame_min, chunk_min)
        result.frame_max = chunk_max if result.frame_max is None else max(result.frame_max, chunk_max)

        # Per-vehicle order checks work across chunk boundaries without keeping
        # every (frame, car) key in memory.
        order = np.argsort(cars, kind="stable")
        cars_o, frames_o = cars[order], frames[order]
        starts = np.r_[0, np.flatnonzero(np.diff(cars_o)) + 1]
        ends = np.r_[starts[1:], len(cars_o)]
        for start, end in zip(starts, ends):
            cid = int(cars_o[start])
            values = frames_o[start:end]
            if cid in last_frame:
                first_delta = int(values[0] - last_frame[cid])
                result.duplicate_keys += int(first_delta == 0)
                result.nonmonotonic_track_steps += int(first_delta < 0)
                result.frame_gaps += int(first_delta > 1)
            deltas = np.diff(values)
            result.duplicate_keys += int((deltas == 0).sum())
            result.nonmonotonic_track_steps += int((deltas < 0).sum())
            result.frame_gaps += int((deltas > 1).sum())
            last_frame[cid] = int(values[-1])

        result.invalid_bbox_rows += _bbox_invalid_count(good)

        px = good["carCenterX"].to_numpy(np.float64)
        xm = good["carCenterXm"].to_numpy(np.float64)
        ratio_valid = np.abs(xm) > 1.0
        ratios = np.abs(px[ratio_valid] / xm[ratio_valid])
        ratios = ratios[np.isfinite(ratios)]
        if ratios.size:
            take = min(4096, ratios.size)
            ppm_samples.append(rng.choice(ratios, size=take, replace=False))

    result.vehicles = len(vehicle_ids)
    result.lane_counts = _counter_dict(lane_counts)
    result.class_counts = _counter_dict(class_counts)
    if ppm_samples:
        ratios = np.concatenate(ppm_samples)
        median = float(np.median(ratios))
        result.ppm_median = median
        result.ppm_mad = float(np.median(np.abs(ratios - median)))

    if result.rows == 0:
        result.errors.append("CSV has no valid rows")
    if result.missing_values:
        result.errors.append(f"found {result.missing_values} missing values")
    if result.nonfinite_geometry_rows:
        result.errors.append(
            f"found {result.nonfinite_geometry_rows} rows with non-finite geometry"
        )
    if result.noninteger_key_rows:
        result.errors.append(f"found {result.noninteger_key_rows} non-integer key rows")
    if result.invalid_lane_rows:
        result.errors.append(
            f"found {result.invalid_lane_rows} lane ids outside [0, {expected_lanes - 1}]"
        )
    if result.duplicate_keys:
        result.errors.append(f"found {result.duplicate_keys} duplicate (frame, car) keys")
    if result.nonmonotonic_track_steps:
        result.errors.append(
            f"found {result.nonmonotonic_track_steps} non-monotonic track steps"
        )
    if result.invalid_bbox_rows:
        result.warnings.append(
            f"found {result.invalid_bbox_rows} unusually sized metric bounding boxes"
        )
    if result.frame_gaps:
        result.warnings.append(
            f"found {result.frame_gaps} within-track frame gaps; affected windows are skipped"
        )
    if result.ppm_median is None:
        result.errors.append("could not estimate pixels_per_meter")
    elif abs(result.ppm_median - expected_ppm) > ppm_tolerance:
        result.errors.append(
            f"pixels_per_meter {result.ppm_median:.6f} differs from expected "
            f"{expected_ppm:.6f} by more than {ppm_tolerance:g}"
        )
    return result


def audit_directory(
    csv_dir: str | Path,
    *,
    pattern: str = "*_ozone.csv",
    chunksize: int = 250_000,
    expected_lanes: int = 9,
    expected_ppm: float = 17.070062466340634,
    ppm_tolerance: float = 0.02,
) -> dict:
    csv_dir = Path(csv_dir)
    paths = sorted(p for p in csv_dir.glob(pattern) if p.is_file())
    if not paths:
        raise FileNotFoundError(f"no CSV matching {pattern!r} under {csv_dir}")
    files = [
        audit_csv(
            path,
            chunksize=chunksize,
            expected_lanes=expected_lanes,
            expected_ppm=expected_ppm,
            ppm_tolerance=ppm_tolerance,
        )
        for path in paths
    ]
    return {
        "csv_dir": str(csv_dir.resolve()),
        "pattern": pattern,
        "file_count": len(files),
        "expected_lanes": expected_lanes,
        "source_fps": 30.0,
        "expected_pixels_per_meter": expected_ppm,
        "rows": sum(item.rows for item in files),
        "vehicles_per_recording_sum": sum(item.vehicles for item in files),
        "files_with_errors": sum(bool(item.errors) for item in files),
        "files_with_warnings": sum(bool(item.warnings) for item in files),
        "compatible": not any(item.errors for item in files),
        "files": [asdict(item) for item in files],
    }


def main(argv: Iterable[str] | None = None) -> int:
    _configure_utf8_console()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*_ozone.csv")
    parser.add_argument("--chunksize", type=int, default=250_000)
    parser.add_argument("--expected-lanes", type=int, default=9)
    parser.add_argument("--pixel-per-meter", type=float, default=17.070062466340634)
    parser.add_argument("--ppm-tolerance", type=float, default=0.02)
    parser.add_argument("--report", type=Path, default=None)
    args = parser.parse_args(argv)

    report = audit_directory(
        args.csv_dir,
        pattern=args.pattern,
        chunksize=args.chunksize,
        expected_lanes=args.expected_lanes,
        expected_ppm=args.pixel_per_meter,
        ppm_tolerance=args.ppm_tolerance,
    )
    payload = json.dumps(report, ensure_ascii=False, indent=2)
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(payload, encoding="utf-8")
    print(
        f"Ozone audit: files={report['file_count']} rows={report['rows']} "
        f"errors={report['files_with_errors']} warnings={report['files_with_warnings']} "
        f"compatible={report['compatible']}"
    )
    if args.report:
        print(f"report: {args.report.resolve()}")
    return 0 if report["compatible"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
