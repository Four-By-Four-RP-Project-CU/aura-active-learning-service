"""Train a multiclass model on admin-reviewed cases."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Dict

import json
import joblib
import lightgbm as lgb
import optuna
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

from .versioning import update_current_pointer


def _build_metadata(row_count: int, tuned: bool, hyperparams: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "train_row_count": row_count,
        "tuned": tuned,
        "hyperparams": hyperparams,
    }


def _split_step(label: str) -> str:
    if "|" not in label:
        return ""
    return label.split("|", 1)[1]


def _step_accuracy(y_true: list[str], y_pred: list[str]) -> float:
    true_steps = [_split_step(label) for label in y_true]
    pred_steps = [_split_step(label) for label in y_pred]
    return accuracy_score(true_steps, pred_steps)


def _default_params(seed: int, class_count: int) -> Dict[str, Any]:
    return {
        "random_state": seed,
        "n_estimators": 400,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "objective": "multiclass",
        "num_class": class_count,
        "verbosity": -1,
    }


def _tune_params(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    seed: int,
    class_count: int,
    n_trials: int,
) -> Dict[str, Any]:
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
            "random_state": seed,
            "objective": "multiclass",
            "num_class": class_count,
            "verbosity": -1,
        }
        model = LGBMClassifier(**params)
        model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            callbacks=[lgb.early_stopping(50, verbose=False)],
        )
        preds = model.predict(X_val)
        return float(f1_score(y_val, preds, average="macro"))

    study = optuna.create_study(direction="maximize")
    study.optimize(objective, n_trials=n_trials)
    return study.best_params


def train_model(
    data_path: Path,
    output_dir: Path,
    seed: int = 42,
    tune: bool = False,
    trials: int = 50,
) -> Dict[str, Any]:
    df = pd.read_csv(data_path)

    if "combined_label" not in df.columns:
        raise ValueError("Missing combined_label in training data")

    label_encoder = LabelEncoder()
    labels = df["combined_label"].astype(str)
    class_count = labels.nunique()
    if class_count < 2:
        raise ValueError("Need at least 2 unique combined_label classes to train")
    y = label_encoder.fit_transform(labels)

    feature_columns = [
        col for col in df.columns if col not in {"finalDrug", "finalStep", "combined_label"}
    ]

    X = df[feature_columns]

    if len(df) < 5 or pd.Series(y).value_counts().min() < 2:
        # Too few samples to create a reliable split; train on full data.
        X_train, y_train = X, y
        X_test, y_test = X, y
    else:
        stratify = y
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=seed, stratify=stratify
        )

    if tune:
        hyperparams = _tune_params(X_train, y_train, X_test, y_test, seed, class_count, trials)
    else:
        hyperparams = _default_params(seed, class_count)

    model = LGBMClassifier(**hyperparams)
    model.fit(X_train, y_train)

    preds = model.predict(X_test)
    decoded_preds = label_encoder.inverse_transform(preds)
    decoded_true = label_encoder.inverse_transform(y_test)

    metrics = {
        "accuracy": accuracy_score(y_test, preds),
        "macro_f1": f1_score(y_test, preds, average="macro"),
        "step_accuracy": _step_accuracy(decoded_true.tolist(), decoded_preds.tolist()),
    }

    output_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, output_dir / "model.joblib")
    (output_dir / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2), encoding="utf-8"
    )
    label_payload = {"classes": label_encoder.classes_.tolist()}
    (output_dir / "label_encoder.json").write_text(
        json.dumps(label_payload, indent=2), encoding="utf-8"
    )
    (output_dir / "metrics.json").write_text(
        json.dumps(metrics, indent=2), encoding="utf-8"
    )
    (output_dir / "metadata.json").write_text(
        json.dumps(_build_metadata(len(df), tune, hyperparams), indent=2), encoding="utf-8"
    )

    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train admin-reviewed model")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("ml/processed/admin_reviewed.csv"),
        help="Admin-reviewed dataset",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path("models/v1.0.0"),
        help="Output model directory",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--tune", action="store_true")
    parser.add_argument("--trials", type=int, default=50)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics = train_model(
        args.data,
        args.output,
        seed=args.seed,
        tune=args.tune,
        trials=args.trials,
    )
    if args.output.name.startswith("v"):
        try:
            from packaging.version import Version

            version = Version(args.output.name[1:])
            update_current_pointer(args.output.parent, version)
        except Exception:
            pass
    print("Training complete")
    for key, value in metrics.items():
        print(f"{key}: {value:.4f}")


if __name__ == "__main__":
    main()
