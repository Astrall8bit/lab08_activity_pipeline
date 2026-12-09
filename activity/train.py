"""Command-line interface to evaluate, train, and export the activity classifier."""

import argparse
from collections.abc import Sequence
from typing import Any

from activity.data import load
from activity.evaluate import bootstrap_ci, group_cv_scores, make_model, out_of_fold
from activity.export import export_model
from activity.windows import FEATURES, make_windows


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    """Run group CV, compute subject bootstrap CI, fit on all windows, and export JSON."""
    parser = argparse.ArgumentParser(
        description="Evaluate and train the activity classifier pipeline."
    )
    parser.add_argument("csv", help="Path to sensor CSV file")
    parser.add_argument(
        "--out",
        default="model.json",
        help="Output path for exported model JSON (default: model.json)",
    )
    parser.add_argument(
        "--step",
        type=int,
        default=100,
        help="Window step size in samples (default: 100)",
    )
    args = parser.parse_args(argv)

    df = load(args.csv)
    windows = make_windows(df, step=args.step)

    n_splits = min(5, int(windows["subject_id"].nunique()))
    scores = group_cv_scores(make_model(), windows, n_splits=n_splits)
    preds = out_of_fold(make_model(), windows, n_splits=n_splits)
    point, low, high = bootstrap_ci(
        windows["activity"], preds, windows["subject_id"]
    )

    cv_mean = float(scores.mean())
    cv_std = float(scores.std())

    print(f"Group {n_splits}-fold macro-F1: {cv_mean:.4f} ± {cv_std:.4f}")
    print(f"95% bootstrap CI over subjects: [{low:.4f}, {high:.4f}] (point={point:.4f})")

    fitted = make_model().fit(windows[FEATURES], windows["activity"])
    export_model(fitted, args.out)

    return {"cv_mean": cv_mean, "cv_std": cv_std, "ci": (low, high)}


if __name__ == "__main__":
    main()
