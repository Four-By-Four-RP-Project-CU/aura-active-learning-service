"""Feature extraction for admin-reviewed cases."""

from __future__ import annotations

import re
from typing import Any, Dict, Iterable


def _safe_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _norm_name(value: Any) -> str:
    if not isinstance(value, str):
        return ""
    cleaned = re.sub(r"\s+", "_", value.strip().lower())
    cleaned = re.sub(r"[^a-z0-9_]+", "", cleaned)
    return cleaned


def _risk_stats(risks: Any) -> Dict[str, float | None]:
    if not isinstance(risks, list):
        return {"risk_count": 0.0, "risk_max": None, "risk_avg": None}

    scores = []
    for item in risks:
        if not isinstance(item, dict):
            continue
        score = _safe_float(item.get("riskScore"))
        if score is not None:
            scores.append(score)

    if not scores:
        return {"risk_count": float(len(risks)), "risk_max": None, "risk_avg": None}

    return {
        "risk_count": float(len(risks)),
        "risk_max": max(scores),
        "risk_avg": sum(scores) / len(scores),
    }


def extract_features(case: Dict[str, Any]) -> Dict[str, float | None]:
    features: Dict[str, float | None] = {}

    features["patient_age"] = _safe_float(case.get("patientAge"))
    features["gender_male"] = 1.0 if str(case.get("gender", "")).lower() in {"m", "male"} else 0.0

    uct = case.get("uct", {})
    aect = case.get("aect", {})
    if isinstance(uct, dict):
        features["uct_total_score"] = _safe_float(uct.get("totalScore"))
    else:
        features["uct_total_score"] = _safe_float(case.get("uct.totalScore"))

    if isinstance(aect, dict):
        features["aect_total_score"] = _safe_float(aect.get("totalScore"))
    else:
        features["aect_total_score"] = _safe_float(case.get("aect.totalScore"))

    features["confidence_predicted_drug_step"] = _safe_float(
        case.get("confidencePredictedDrugStep")
    )

    shap_scores = case.get("shapScores") or case.get("shap_scores")
    if isinstance(shap_scores, list):
        for item in shap_scores:
            if not isinstance(item, dict):
                continue
            name = item.get("feature") or item.get("name")
            contribution = item.get("contribution")
            if name:
                key = f"shap_{_norm_name(name)}"
                features[key] = _safe_float(contribution)

    features.update(_risk_stats(case.get("risks")))

    return features


def build_feature_frame(cases: Iterable[Dict[str, Any]]):
    import pandas as pd

    rows = [extract_features(case) for case in cases]
    return pd.DataFrame(rows)
