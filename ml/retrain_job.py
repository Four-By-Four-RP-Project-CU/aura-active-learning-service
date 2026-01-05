"""Retrain model if enough new admin-reviewed samples are available."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any, Dict

from packaging.version import Version

from .train import train_model
from .versioning import list_versions, next_patch_version, resolve_current_dir, update_current_pointer


def _read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _should_retrain(data_path: Path, current_dir: Path, min_new: int) -> bool:
    row_count = sum(1 for _ in data_path.open("r", encoding="utf-8")) - 1
    current_meta = _read_json(current_dir / "metadata.json")
    prior_count = int(current_meta.get("train_row_count", 0))
    return row_count - prior_count >= min_new


def _better_model(new_metrics: Dict[str, Any], current_metrics: Dict[str, Any]) -> bool:
    if new_metrics.get("macro_f1", 0) > current_metrics.get("macro_f1", 0):
        return True
    return new_metrics.get("step_accuracy", 0) > current_metrics.get("step_accuracy", 0)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Retrain job")
    parser.add_argument(
        "--data",
        type=Path,
        default=Path("ml/processed/admin_reviewed.csv"),
        help="Admin-reviewed dataset",
    )
    parser.add_argument(
        "--models-dir",
        type=Path,
        default=Path("models"),
        help="Models directory",
    )
    parser.add_argument("--min-new", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def run_retrain(
    data_path: Path,
    models_dir: Path,
    min_new: int = 50,
    seed: int = 42,
    force: bool = False,
) -> Dict[str, Any]:
    current_dir = resolve_current_dir(models_dir)

    if current_dir is None:
        version = Version("1.0.0")
        output_dir = models_dir / f"v{version}"
        metrics = train_model(data_path, output_dir, seed=seed)
        update_current_pointer(models_dir, version)
        return {"status": "trained_initial", "version": str(version), "metrics": metrics}

    if not force and not _should_retrain(data_path, current_dir, min_new):
        return {"status": "skipped", "reason": "not_enough_new_samples"}

    versions = list_versions(models_dir)
    version = next_patch_version(versions[-1]) if versions else Version("1.0.0")
    output_dir = models_dir / f"v{version}"

    new_metrics = train_model(data_path, output_dir, seed=seed)
    current_metrics = _read_json(current_dir / "metrics.json")

    if _better_model(new_metrics, current_metrics):
        update_current_pointer(models_dir, version)
        return {"status": "promoted", "version": str(version), "metrics": new_metrics}

    return {"status": "not_promoted", "version": str(version), "metrics": new_metrics}


def main() -> None:
    args = parse_args()
    result = run_retrain(args.data, args.models_dir, min_new=args.min_new, seed=args.seed)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
