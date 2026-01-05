#!/usr/bin/env python3
import argparse
import json
import re
from dataclasses import dataclass
from typing import List, Optional, Tuple

import numpy as np
import pandas as pd


UCT_Q_COLS = [
    '1. How much have you suffered from the physical symptoms...0- very much\n1- Much\n2- Somewhat\n3- A little\n4- Not at all',
    '2. How much was your quality of life affected by the urt...0- very much\n1- Much\n2- Somewhat\n3- A little\n4- Not at all',
    '3. How often was the treatment for your urticaria in the...s?\n0- Very Often\n1-Often\n2-Sometimes\n3-Seldom\n4-Very Well',
    '4. Overall, how well have you had your urticaria under c... Not at all\n1- A little\n2- Somewhat\n3- Seldom\n4- Very well',
]

AECT_Q_COLS = [
    '1. In the last four weeks, how often have you had angioe...- Very Often\n1- Often\n2- Sometimes\n3- Seldom\n4- Not at all',
    '2. How much was your quality of life affected by the urt... very much\n1- Much\n2- Somewhat\n3- A little\n4- Not at all.1',
    '3. In the last 4 weeks, how much has the unpredictabilit...0- very much\n1- Much\n2- Somewhat\n3- A little\n4- Not at all',
    '4. In the last 4 weeks, how well was your angioedema bee...- Not at all\n1- A little\n2- Somewhat\n3- Well\n4- Very Well',
]

DEFAULT_FEATURES = [
    # demographics
    "age_years",
    # labs
    "IgE",
    "CRP",
    "VitD",
    # symptom signals
    "Itching score",
    " Duration of angioedema",
    # derived
    "uct_total",
    "aect_total",
]

CATEGORICAL_COLS = [
    "sex",
    "hospital",
    "Type of Urticaria",
]


def _safe_numeric(s: pd.Series) -> pd.Series:
    """Convert to numeric; coerce errors to NaN."""
    return pd.to_numeric(s, errors="coerce")


def _add_uct_aect(df: pd.DataFrame) -> pd.DataFrame:
    missing = [c for c in UCT_Q_COLS + AECT_Q_COLS if c not in df.columns]
    if missing:
        # Don't hard-fail; allow feature-only preprocessing
        return df

    uct = df[UCT_Q_COLS].apply(_safe_numeric)
    aect = df[AECT_Q_COLS].apply(_safe_numeric)

    df["uct_total"] = uct.sum(axis=1, skipna=True)
    df["aect_total"] = aect.sum(axis=1, skipna=True)

    # Keep individual items too (sometimes useful)
    for i, c in enumerate(UCT_Q_COLS, start=1):
        df[f"uct_q{i}"] = _safe_numeric(df[c])
    for i, c in enumerate(AECT_Q_COLS, start=1):
        df[f"aect_q{i}"] = _safe_numeric(df[c])

    return df


def _binary_label(series: pd.Series, positive_labels: List[str]) -> pd.Series:
    s = series.astype(str).str.strip().str.upper()
    pos = {x.strip().upper() for x in positive_labels if x.strip()}
    return s.apply(lambda v: 1 if v in pos else 0)


def build_features(
    df: pd.DataFrame,
    label_col: Optional[str] = None,
    positive_labels: Optional[List[str]] = None,
) -> Tuple[pd.DataFrame, Optional[pd.Series], dict]:
    """
    Returns:
      X: features dataframe (numeric + one-hot categoricals)
      y: optional label series (if label_col present)
      meta: dict with feature list and preprocessing notes
    """
    df = df.copy()
    df = _add_uct_aect(df)

    # Ensure numeric for expected numeric features
    for col in ["age_years", "IgE", "CRP", "VitD", "Itching score", " Duration of angioedema"]:
        if col in df.columns:
            df[col] = _safe_numeric(df[col])

    # Start with default features that exist
    numeric_features = [c for c in DEFAULT_FEATURES if c in df.columns]

    # Add derived question-level cols if present
    for extra in ["uct_q1", "uct_q2", "uct_q3", "uct_q4", "aect_q1", "aect_q2", "aect_q3", "aect_q4"]:
        if extra in df.columns:
            numeric_features.append(extra)

    # Add some extra stable columns if present
    for maybe in ["Body weight", "Height", "BMI", " Duration of wheal"]:
        if maybe in df.columns:
            df[maybe] = _safe_numeric(df[maybe])
            numeric_features.append(maybe)

    # Categorical one-hot
    cat_features = [c for c in CATEGORICAL_COLS if c in df.columns]
    X_num = df[numeric_features].copy() if numeric_features else pd.DataFrame(index=df.index)
    X_cat = pd.get_dummies(df[cat_features].astype(str), dummy_na=True) if cat_features else pd.DataFrame(index=df.index)

    # Missing value impute (median for numeric)
    if not X_num.empty:
        med = X_num.median(numeric_only=True)
        X_num = X_num.fillna(med)

    X = pd.concat([X_num, X_cat], axis=1)

    y = None
    if label_col and label_col in df.columns:
        if not positive_labels:
            positive_labels = ["NEED_REVIEW", "REJECTED"]
        y = _binary_label(df[label_col], positive_labels)
        # Write label back for convenience
        df[label_col + "_bin"] = y

    meta = {
        "createdAt": pd.Timestamp.utcnow().isoformat(),
        "numeric_features": numeric_features,
        "categorical_base_cols": cat_features,
        "final_feature_columns": list(X.columns),
        "label_source_col": label_col,
        "positive_labels": positive_labels,
        "notes": {
            "uct_cols_present": all(c in df.columns for c in UCT_Q_COLS),
            "aect_cols_present": all(c in df.columns for c in AECT_Q_COLS),
        },
    }
    return X, y, meta, df


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--output_csv", required=True, help="Processed CSV output (features + optional label)")
    ap.add_argument("--meta_out", default=None, help="Optional preprocessing metadata JSON output")
    ap.add_argument("--label_col", default=None, help="Optional label column, e.g. clinicianFinalStatus")
    ap.add_argument("--positive_labels", default="NEED_REVIEW,REJECTED", help="Comma-separated labels treated as 1")
    args = ap.parse_args()

    df = pd.read_csv(args.input_csv)
    pos = [x.strip() for x in args.positive_labels.split(",")] if args.positive_labels else None

    X, y, meta, df2 = build_features(df, args.label_col, pos)

    # Write processed dataset: include features + label bin if present
    out = X.copy()
    if args.label_col and args.label_col in df2.columns and (args.label_col + "_bin") in df2.columns:
        out[args.label_col + "_bin"] = df2[args.label_col + "_bin"].astype(int)

    out.to_csv(args.output_csv, index=False)

    if args.meta_out:
        with open(args.meta_out, "w") as f:
            json.dump(meta, f, indent=2)

    print(f"✅ Wrote: {args.output_csv} (rows={len(out)}, cols={out.shape[1]})")
    if args.label_col and args.label_col not in df.columns:
        print(f"⚠️ label_col '{args.label_col}' not found in input; wrote features only.")


if __name__ == "__main__":
    main()
