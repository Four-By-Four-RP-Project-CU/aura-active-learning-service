#!/usr/bin/env python3
import argparse
import json
import joblib
from pathlib import Path

import pandas as pd
import lightgbm as lgb
import optuna
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix
from sklearn.model_selection import train_test_split
from lightgbm import LGBMClassifier


def eval_model(model, X_val, y_val):
    proba = model.predict_proba(X_val)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "f1": float(f1_score(y_val, pred, zero_division=0)),
        "recall": float(recall_score(y_val, pred, zero_division=0)),
        "precision": float(precision_score(y_val, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_val, pred).tolist(),
        "val_rows": int(len(y_val))
    }


def _default_params() -> dict:
    return {
        "n_estimators": 700,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": 42,
        "n_jobs": -1,
        "verbosity": -1,
    }


def _tune_params(X_train, y_train, X_val, y_val, n_trials: int) -> dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1200),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 128),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
            "random_state": 42,
            "n_jobs": -1,
            "verbosity": -1,
        }
        model = LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        return eval_model(model, X_val, y_val)["f1"]

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base_train_csv", required=True)
    ap.add_argument("--feedback_csv", required=True)
    ap.add_argument("--label_col", required=True)
    ap.add_argument("--current_model_meta", required=True)
    ap.add_argument("--model_out", required=True)
    ap.add_argument("--meta_out", required=True)
    ap.add_argument("--new_model_version", default="v2.0.0")
    ap.add_argument("--min_new_rows", type=int, default=50)
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()

    base_df = pd.read_csv(args.base_train_csv)
    fb_df = pd.read_csv(args.feedback_csv)

    if args.label_col not in base_df.columns:
        raise ValueError(f"Label '{args.label_col}' not found in base_train_csv.")
    if args.label_col not in fb_df.columns:
        raise ValueError(f"Label '{args.label_col}' not found in feedback_csv.")

    if len(fb_df) < args.min_new_rows:
        raise SystemExit(f"Not enough new labeled rows to retrain. Have {len(fb_df)} need {args.min_new_rows}.")

    df = pd.concat([base_df, fb_df], ignore_index=True)

    y = df[args.label_col].astype(int)
    X = df.drop(columns=[args.label_col])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y if y.nunique() > 1 else None
    )

    if args.tune:
        hyperparams = _tune_params(X_train, y_train, X_val, y_val, args.trials)
    else:
        hyperparams = _default_params()

    model = LGBMClassifier(**hyperparams)
    model.fit(X_train, y_train)

    new_metrics = eval_model(model, X_val, y_val)

    current_meta = json.load(open(args.current_model_meta))
    current_metrics = current_meta.get("metrics", {})
    current_recall = float(current_metrics.get("recall", 0.0))
    current_f1 = float(current_metrics.get("f1", 0.0))

    promote = (new_metrics["recall"] >= current_recall) and (new_metrics["f1"] >= current_f1)

    meta = {
        "modelVersion": args.new_model_version,
        "trainedAt": pd.Timestamp.utcnow().isoformat(),
        "base_train_csv": args.base_train_csv,
        "feedback_csv": args.feedback_csv,
        "label_col": args.label_col,
        "feature_columns": list(X.columns),
        "metrics": new_metrics,
        "hyperparams": hyperparams,
        "promotion": {
            "current_model_version": current_meta.get("modelVersion"),
            "current_recall": current_recall,
            "current_f1": current_f1,
            "promote": promote
        },
        "threshold": float(current_meta.get("threshold", 0.75)),
        "notes": "Promotion rule: new recall >= current recall AND new F1 >= current F1."
    }

    Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)
    with open(args.meta_out, "w") as f:
        json.dump(meta, f, indent=2)

    if promote:
        Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
        joblib.dump(model, args.model_out)
        print(f"✅ PROMOTED. Saved model: {args.model_out}")
    else:
        print("❌ NOT PROMOTED. New model did not beat current model on recall+F1.")
        print("Meta written so you can inspect results anyway.")

    print(json.dumps(meta["promotion"], indent=2))
    print("New metrics:", json.dumps(new_metrics, indent=2))


if __name__ == "__main__":
    main()
