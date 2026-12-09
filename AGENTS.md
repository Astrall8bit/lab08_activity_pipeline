# AGENTS.md

## Project
This repository contains the `activity` Python package for COMP 205 Lab 8, refactored from `messy_pipeline.py`. It cleans wearable accelerometer sensor recordings, extracts sliding-window features per recording, evaluates a logistic regression classifier with subject-grouped 5-fold cross-validation (`GroupKFold` over `subject_id`) and a 95% subject-level bootstrap confidence interval, and exports the fitted model to JSON for downstream inference.

## Commands
Run all commands from the repository root inside the virtual environment (`.venv`):
- Install package and dev dependencies: `pip install -e ".[dev]"`
- Run the test suite: `python -m pytest -q`
- Train, evaluate, and export a model from a CSV dataset: `python -m activity.train <csv> --out model.json --step 100`
- Inspect repository state and diffs: `git status` and `git diff`

## Structure
- `activity/data.py`: `LABELS`, `prepare(df)`, and `load(path)` for cleaning and sorting sensor rows without mutating input DataFrames.
- `activity/windows.py`: `FEATURES`, `window_features(part)`, and `make_windows(df, size=100, step=100)` for per-recording windowing.
- `activity/evaluate.py`: `make_model()`, `group_cv_scores(...)`, `out_of_fold(...)`, and `bootstrap_ci(...)` for leakage-free evaluation.
- `activity/export.py`: `model_to_dict(pipeline)` and `export_model(pipeline, path)` for JSON serialization.
- `activity/train.py`: CLI entry point `main(argv=None)` invoked via `python -m activity.train`.
- `tests/`: Provided tests (`test_pipeline.py`, `test_repo.py`, `fixtures/`) and student tests (`test_own.py`).
- `docs/adr/`: Architecture Decision Records documenting key design choices and evaluation fixes.

## Rules
- Never modify `tests/test_pipeline.py`, `tests/test_repo.py`, or `tests/fixtures/`.
- Never commit raw datasets (`data/`, `*.csv` outside `tests/fixtures/`), trained models (`model.json`), or personal data/secrets.
- Always scale features inside a scikit-learn `Pipeline` (`StandardScaler` followed by `LogisticRegression(max_iter=1000)`) and split folds with `GroupKFold` by `subject_id` to prevent data leakage.
- Implement one module per focused commit on the `refactor` branch, review every diff, and verify with `python -m pytest -q` before committing.
- Merge into `main` via a GitHub Pull Request with green CI using a merge commit (never squash or rebase).
