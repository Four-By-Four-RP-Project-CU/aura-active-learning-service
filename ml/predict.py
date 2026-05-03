"""Run inference on a single case JSON."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

import joblib
import numpy as np
import pandas as pd

from .feature_builder import extract_features
from .versioning import resolve_current_dir


def _load_json(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _load_feature_columns(model_dir: Path) -> list[str]:
    return json.loads((model_dir / "feature_columns.json").read_text(encoding="utf-8"))


def _load_label_encoder(model_dir: Path) -> list[str]:
    payload = json.loads((model_dir / "label_encoder.json").read_text(encoding="utf-8"))
    return payload["classes"]


def _predict_from_dir(case: Dict[str, Any], model_dir: Path) -> Dict[str, Any]:
    model = joblib.load(model_dir / "model.joblib")
    feature_columns = _load_feature_columns(model_dir)
    label_classes = _load_label_encoder(model_dir)

    features = extract_features(case)
    row = pd.DataFrame([[features.get(col) for col in feature_columns]], columns=feature_columns)

    probabilities = model.predict_proba(row)[0]
    best_index = int(np.argmax(probabilities))
    label = label_classes[best_index]
    predicted_drug, predicted_step = label.split("|", 1)

    return {
        "predictedDrug": predicted_drug,
        "predictedStep": predicted_step,
        "confidence": float(probabilities[best_index]),
    }


def predict_case(case: Dict[str, Any], models_dir: Path) -> Dict[str, Any]:
    model_dir = resolve_current_dir(models_dir)
    if model_dir is None:
        raise FileNotFoundError("No trained model found in models/")
    return _predict_from_dir(case, model_dir)


def predict_case_from_version(case: Dict[str, Any], version: str, models_dir: Path) -> Dict[str, Any]:
    version_dir = models_dir / f"v{version}"
    if not (version_dir / "model.joblib").exists():
        raise FileNotFoundError(f"Model version {version} not found in {models_dir}")
    return _predict_from_dir(case, version_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Predict drug and step")
    parser.add_argument("--case", type=Path, required=True, help="Case JSON")
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Models directory",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    case = _load_json(args.case)
    result = predict_case(case, args.models_dir)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
