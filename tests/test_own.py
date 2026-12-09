# Your own tests (at least 2, besides the example). They must test real code.
import json

import numpy as np
import pandas as pd

from activity.data import LABELS, prepare
from activity.evaluate import make_model
from activity.export import export_model, model_to_dict
from activity.windows import FEATURES, make_windows, window_features
from tests.test_pipeline import rec


def test_example_one_short_recording_gives_no_window():
    assert len(make_windows(rec("R1", "S01", "walking", 99))) == 0


def test_prepare_maps_all_short_labels_and_keeps_exact_50_magnitude():
    raw = pd.concat(
        [
            rec("R1", "S01", " walk ", 1, ax=0.0),
            rec("R2", "S01", "SIT", 1, ax=0.0),
            rec("R3", "S01", " Stand", 1, ax=0.0),
            rec("R4", "S01", "stair ", 1, ax=0.0),
        ],
        ignore_index=True,
    )
    # Boundary sample: magnitude == 50.0 should be kept; > 50.0 should be dropped.
    raw.loc[len(raw)] = ["R5", "S01", "walk", "pocket", 0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0]
    raw.loc[len(raw)] = ["R5", "S01", "walk", "pocket", 20, 30.0, 40.1, 0.0, 0.0, 0.0, 0.0]

    cleaned = prepare(raw)
    assert set(cleaned["activity"]) == set(LABELS)
    assert len(cleaned) == 5
    assert np.isclose(cleaned["acc_mag"].max(), 50.0)


def test_window_features_does_not_require_acc_mag_column():
    part = pd.DataFrame(
        {
            "recording_id": ["R1", "R1"],
            "subject_id": ["S01", "S01"],
            "activity": ["walking", "walking"],
            "t_ms": [0, 20],
            "ax": [0.0, 3.0],
            "ay": [0.0, 4.0],
            "az": [0.0, 0.0],
        }
    )
    feats = window_features(part)
    assert list(feats.keys()) == FEATURES
    assert feats["mag_mean"] == 2.5
    assert feats["mag_range"] == 5.0


def test_export_model_roundtrip_json(tmp_path):
    df = pd.concat(
        [
            rec("R1", "S01", "walking", 120, ax=2.0),
            rec("R2", "S02", "sitting", 120, ax=0.0),
        ],
        ignore_index=True,
    )
    windows = make_windows(df, size=50, step=50)
    pipeline = make_model().fit(windows[FEATURES], windows["activity"])

    out_path = tmp_path / "exported_model.json"
    export_model(pipeline, out_path)

    loaded = json.loads(out_path.read_text(encoding="utf-8"))
    assert loaded == model_to_dict(pipeline)
    assert loaded["features"] == FEATURES
