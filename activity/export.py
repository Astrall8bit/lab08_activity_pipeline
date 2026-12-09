"""Serialize a fitted activity classification Pipeline to JSON."""

import json
from pathlib import Path
from typing import Any, Union

from sklearn.pipeline import Pipeline

from activity.windows import FEATURES


def model_to_dict(pipeline: Pipeline) -> dict[str, Any]:
    """Extract scaler and logistic regression parameters in Lab 7 JSON format."""
    scaler = pipeline[0]
    clf = pipeline[-1]
    return {
        "features": list(FEATURES),
        "mean": scaler.mean_.tolist(),
        "scale": scaler.scale_.tolist(),
        "classes": clf.classes_.tolist(),
        "coef": clf.coef_.tolist(),
        "intercept": clf.intercept_.tolist(),
    }


def export_model(pipeline: Pipeline, path: Union[str, Path]) -> None:
    """Write the serialized model dictionary to a JSON file."""
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", encoding="utf-8") as handle:
        json.dump(model_to_dict(pipeline), handle, indent=2)
