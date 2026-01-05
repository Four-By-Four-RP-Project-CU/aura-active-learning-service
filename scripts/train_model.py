#!/usr/bin/env python3
import argparse
import json
import joblib
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, recall_score, precision_score, confusion_matrix, classification_report
from sklearn.model_selection import train_test_split

import lightgbm as lgb
from lightgbm import LGBMClassifier
import optuna


def _default_params(random_state: int) -> Dict:
    return {
        "n_estimators": 500,
        "learning_rate": 0.03,
        "num_leaves": 31,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "random_state": random_state,
        "n_jobs": -1,
        "verbosity": -1,
    }


def _tune_params(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    random_state: int,
    n_trials: int,
) -> Dict:
    def objective(trial: optuna.Trial) -> float:
        params = {
            "n_estimators": trial.suggest_int("n_estimators", 200, 1000),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.2, log=True),
            "num_leaves": trial.suggest_int("num_leaves", 16, 128),
            "max_depth": trial.suggest_int("max_depth", 3, 12),
            "min_child_samples": trial.suggest_int("min_child_samples", 5, 100),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 0.0, 1.0),
            "reg_lambda": trial.suggest_float("reg_lambda", 0.0, 5.0),
            "random_state": random_state,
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
        proba = model.predict_proba(X_val)[:, 1]
        pred = (proba >= 0.5).astype(int)
        return float(f1_score(y_val, pred, zero_division=0))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def train_eval(
    df: pd.DataFrame,
    label_col: str,
    test_size: float = 0.2,
    random_state: int = 42,
    tune: bool = False,
    n_trials: int = 50,
) -> Tuple[LGBMClassifier, Dict, Dict]:
    if label_col not in df.columns:
        raise ValueError(f"Label column '{label_col}' not found in training CSV.")

    y = df[label_col].astype(int)
    X = df.drop(columns=[label_col])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y,
        test_size=test_size,
        random_state=random_state,
        stratify=y if y.nunique() > 1 else None
    )

    if tune:
        best_params = _tune_params(X_train, y_train, X_val, y_val, random_state, n_trials)
    else:
        best_params = _default_params(random_state)

    model = LGBMClassifier(**best_params)

    model.fit(X_train, y_train)

    proba = model.predict_proba(X_val)[:, 1] if hasattr(model, "predict_proba") else None
    pred = (proba >= 0.5).astype(int) if proba is not None else model.predict(X_val)

    metrics = {
        "rows": int(len(df)),
        "features": int(X.shape[1]),
        "label_col": label_col,
        "positive_class": 1,
        "tuned": bool(tune),
        "f1": float(f1_score(y_val, pred, zero_division=0)),
        "recall": float(recall_score(y_val, pred, zero_division=0)),
        "precision": float(precision_score(y_val, pred, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_val, pred).tolist(),
        "report": classification_report(y_val, pred, zero_division=0, output_dict=True),
    }

    return model, metrics, best_params


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train_csv", required=True)
    ap.add_argument("--label_col", required=True, help="e.g. clinicianFinalStatus_bin")
    ap.add_argument("--model_out", required=True)
    ap.add_argument("--meta_out", required=True)
    ap.add_argument("--model_version", default="v1.0.0")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--trials", type=int, default=50)
    args = ap.parse_args()

    df = pd.read_csv(args.train_csv)
    model, metrics, hyperparams = train_eval(
        df,
        args.label_col,
        tune=args.tune,
        n_trials=args.trials,
    )

    Path(args.model_out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.meta_out).parent.mkdir(parents=True, exist_ok=True)

    joblib.dump(model, args.model_out)

    meta = {
        "modelVersion": args.model_version,
        "trainedAt": pd.Timestamp.utcnow().isoformat(),
        "train_csv": args.train_csv,
        "label_col": args.label_col,
        "feature_columns": [c for c in df.columns if c != args.label_col],
        "metrics": metrics,
        "hyperparams": hyperparams,
        "threshold": 0.75,  # default routing threshold; tune later
        "notes": "Binary classifier: 1 means NEED_REVIEW/REJECTED, 0 means ACCEPTED."
    }

    with open(args.meta_out, "w") as f:
        json.dump(meta, f, indent=2)

    print(f"✅ Model saved: {args.model_out}")
    print(f"✅ Meta saved:  {args.meta_out}")
    print(f"F1={metrics['f1']:.3f} Recall={metrics['recall']:.3f} Precision={metrics['precision']:.3f}")
    print(f"Confusion matrix [ [tn, fp], [fn, tp] ] = {metrics['confusion_matrix']}")


if __name__ == "__main__":
    main()
