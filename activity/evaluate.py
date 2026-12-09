"""Model construction, subject-grouped cross-validation, and bootstrap CI."""

from collections.abc import Sequence

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.model_selection import GroupKFold, cross_val_predict, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from activity.windows import FEATURES


def make_model() -> Pipeline:
    """Create a leakage-free Pipeline scaling features inside each fold."""
    return Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000)),
        ]
    )


def group_cv_scores(
    model: Pipeline, windows: pd.DataFrame, n_splits: int = 5
) -> np.ndarray:
    """Compute macro-F1 per fold using GroupKFold grouped by subject_id."""
    cv = GroupKFold(n_splits=n_splits)
    return cross_val_score(
        model,
        windows[FEATURES],
        windows["activity"],
        cv=cv,
        groups=windows["subject_id"],
        scoring="f1_macro",
    )


def out_of_fold(
    model: Pipeline, windows: pd.DataFrame, n_splits: int = 5
) -> np.ndarray:
    """Return out-of-fold predictions using the same subject-grouped folds."""
    cv = GroupKFold(n_splits=n_splits)
    return cross_val_predict(
        model,
        windows[FEATURES],
        windows["activity"],
        cv=cv,
        groups=windows["subject_id"],
    )


def bootstrap_ci(
    y_true: Sequence,
    y_pred: Sequence,
    groups: Sequence,
    n_boot: int = 1000,
    seed: int = 0,
    level: float = 0.95,
) -> tuple[float, float, float]:
    """Compute point macro-F1 and a percentile bootstrap CI resampled over subjects."""
    y_true_arr = np.asarray(y_true)
    y_pred_arr = np.asarray(y_pred)
    groups_arr = np.asarray(groups)

    point = float(f1_score(y_true_arr, y_pred_arr, average="macro"))

    unique_groups = np.unique(groups_arr)
    idx_by_group = [np.flatnonzero(groups_arr == g) for g in unique_groups]
    n_groups = len(unique_groups)

    rng = np.random.default_rng(seed)
    boot_scores = np.empty(n_boot, dtype=float)
    for i in range(n_boot):
        drawn = rng.integers(0, n_groups, size=n_groups)
        idx = np.concatenate([idx_by_group[g] for g in drawn])
        boot_scores[i] = f1_score(
            y_true_arr[idx], y_pred_arr[idx], average="macro"
        )

    alpha = (1.0 - level) / 2.0
    low = float(np.quantile(boot_scores, alpha))
    high = float(np.quantile(boot_scores, 1.0 - alpha))
    return (point, low, high)
