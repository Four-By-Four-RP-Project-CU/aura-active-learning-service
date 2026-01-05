"""Export admin-reviewed cases into a training dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict, List

import pandas as pd

from .feature_builder import build_feature_frame

ALLOWED_DECISIONS = {"ACCEPTED", "CORRECTED"}


def _normalize_decision(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    return value.strip().upper()


def _extract_label(case: Dict[str, Any]) -> Dict[str, Any] | None:
    decision = _normalize_decision(case.get("adminDecision"))
    if decision not in ALLOWED_DECISIONS:
        return None

    predicted_drug = case.get("predictedDrug")
    predicted_step = case.get("predictedStep")
    corrected_drug = case.get("correctedDrug")
    corrected_step = case.get("correctedStep")

    if decision == "ACCEPTED":
        final_drug = predicted_drug
        final_step = predicted_step
    else:
        final_drug = corrected_drug or predicted_drug
        final_step = corrected_step or predicted_step

    if final_drug is None or final_step is None:
        return None

    return {
        "finalDrug": final_drug,
        "finalStep": final_step,
        "combined_label": f"{final_drug}|{final_step}",
    }


def _load_cases(input_path: Path) -> List[Dict[str, Any]]:
    if input_path.suffix.lower() == ".json":
        with input_path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict) and "data" in payload:
            return payload["data"]
        return [payload]

    df = pd.read_csv(input_path)
    return df.to_dict(orient="records")


def export_dataset_from_cases(cases: List[Dict[str, Any]], output_path: Path) -> pd.DataFrame:
    labeled_cases = []
    label_rows = []

    for case in cases:
        label = _extract_label(case)
        if label is None:
            continue
        labeled_cases.append(case)
        label_rows.append(label)

    features = build_feature_frame(labeled_cases)
    labels_df = pd.DataFrame(label_rows)
    dataset = pd.concat([features, labels_df], axis=1)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    dataset.to_csv(output_path, index=False)
    return dataset


def export_dataset(input_path: Path, output_path: Path) -> pd.DataFrame:
    cases = _load_cases(input_path)
    return export_dataset_from_cases(cases, output_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export admin-reviewed dataset")
    parser.add_argument("--input", type=Path, required=True, help="JSON or CSV input")
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("ml/processed/admin_reviewed.csv"),
        help="Output CSV path",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    export_dataset(args.input, args.output)
    print(f"Exported dataset to {args.output}")


if __name__ == "__main__":
    main()
