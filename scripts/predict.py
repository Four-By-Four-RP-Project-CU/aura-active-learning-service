#!/usr/bin/env python3
import argparse
import json
import joblib
import pandas as pd
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model_path", required=True)
    ap.add_argument("--meta_path", required=True)
    ap.add_argument("--input_csv", required=True)
    ap.add_argument("--row_index", type=int, default=0)
    args = ap.parse_args()

    model = joblib.load(args.model_path)
    meta = json.load(open(args.meta_path))

    df = pd.read_csv(args.input_csv)

    features = meta["feature_columns"]
    missing = [c for c in features if c not in df.columns]
    if missing:
        raise ValueError(f"Input CSV is missing feature columns: {missing[:10]}{'...' if len(missing)>10 else ''}")

    x = df.loc[args.row_index, features].to_frame().T

    proba = model.predict_proba(x)[0, 1]
    pred = int(proba >= meta.get("threshold", 0.75))

    print(json.dumps({
        "row_index": args.row_index,
        "predicted_label": pred,
        "confidence_need_review": float(proba),
        "threshold": float(meta.get("threshold", 0.75)),
        "decision": "NEED_REVIEW" if pred == 1 else "ACCEPTED"
    }, indent=2))


if __name__ == "__main__":
    main()
