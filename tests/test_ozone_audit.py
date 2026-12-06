from pathlib import Path

import numpy as np
import pandas as pd

from trapred.audit_ozone import audit_directory


def _row(frame: int, car: int, lane: int, ppm: float = 17.070062466340634):
    x_m = 10.0 + frame * 0.5
    y_m = 60.0 + lane * 3.6
    corners = [
        (x_m + 2.2, y_m + 0.9),
        (x_m - 2.2, y_m + 0.9),
        (x_m - 2.2, y_m - 0.9),
        (x_m + 2.2, y_m - 0.9),
    ]
    row = {
        "frameNum": frame,
        "carId": car,
        "laneId": lane,
        "carCenterX": x_m * ppm,
        "carCenterY": y_m * ppm,
        "carCenterXm": x_m,
        "carCenterYm": y_m,
        "heading": 0.0,
        "course": -1.0,
        "speed": 15.0,
        "objClass": 0,
    }
    for i, (x, y) in enumerate(corners, 1):
        row[f"boundingBox{i}X"] = x * ppm
        row[f"boundingBox{i}Y"] = y * ppm
        row[f"boundingBox{i}Xm"] = x
        row[f"boundingBox{i}Ym"] = y
    return row


def test_valid_ozone_csv_is_compatible(tmp_path: Path):
    frame = pd.DataFrame(
        [_row(t, car, car - 1) for car in (1, 2) for t in range(5)]
    )
    frame.to_csv(tmp_path / "sample_stable_ozone.csv", index=False)

    report = audit_directory(tmp_path, chunksize=3)

    assert report["compatible"]
    assert report["file_count"] == 1
    assert report["rows"] == 10
    assert report["files"][0]["vehicles"] == 2
    assert np.isclose(report["files"][0]["ppm_median"], 17.070062466340634)
