"""Data loading and preprocessing for accelerometer sensor recordings."""

from pathlib import Path
from typing import Union

import numpy as np
import pandas as pd

LABELS = ["sitting", "standing", "walking", "stairs"]

_SHORT_LABELS = {
    "walk": "walking",
    "sit": "sitting",
    "stand": "standing",
    "stair": "stairs",
}


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """Clean, normalize, and sort sensor rows without mutating the input DataFrame."""
    out = df.copy()
    out = out.drop_duplicates()
    out = out.sort_values(["recording_id", "t_ms"])
    out["activity"] = (
        out["activity"]
        .astype(str)
        .str.strip()
        .str.lower()
        .replace(_SHORT_LABELS)
    )
    out["acc_mag"] = np.sqrt(out["ax"] ** 2 + out["ay"] ** 2 + out["az"] ** 2)
    out = out[out["ax"].notna() & out["ay"].notna() & out["az"].notna()]
    out = out[out["acc_mag"] <= 50]
    return out.reset_index(drop=True)


def load(path: Union[str, Path]) -> pd.DataFrame:
    """Load a sensor CSV file and return the cleaned DataFrame."""
    return prepare(pd.read_csv(path))
