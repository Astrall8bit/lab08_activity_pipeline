"""Sliding-window segmentation and feature extraction per recording."""

import numpy as np
import pandas as pd

FEATURES = ["mag_mean", "mag_std", "mag_range", "ax_mean", "ay_mean", "az_mean"]
_OUTPUT_COLUMNS = ["recording_id", "subject_id", "activity", "start", *FEATURES]


def window_features(part: pd.DataFrame) -> dict[str, float]:
    """Compute summary features for a single window of accelerometer samples."""
    mag = np.sqrt(part["ax"] ** 2 + part["ay"] ** 2 + part["az"] ** 2)
    return {
        "mag_mean": float(mag.mean()),
        "mag_std": float(mag.std(ddof=1)),
        "mag_range": float(mag.max() - mag.min()),
        "ax_mean": float(part["ax"].mean()),
        "ay_mean": float(part["ay"].mean()),
        "az_mean": float(part["az"].mean()),
    }


def make_windows(
    df: pd.DataFrame, size: int = 100, step: int = 100
) -> pd.DataFrame:
    """Slice each recording independently into fixed-size windows."""
    if size <= 0 or step <= 0:
        raise ValueError("size and step must be positive integers")

    rows: list[dict] = []
    for rid in sorted(df["recording_id"].unique()):
        group = df[df["recording_id"] == rid]
        n_rows = len(group)
        for start in range(0, n_rows - size + 1, step):
            part = group.iloc[start : start + size]
            first = part.iloc[0]
            row = {
                "recording_id": rid,
                "subject_id": first["subject_id"],
                "activity": first["activity"],
                "start": start,
            }
            row.update(window_features(part))
            rows.append(row)

    return pd.DataFrame(rows, columns=_OUTPUT_COLUMNS)
