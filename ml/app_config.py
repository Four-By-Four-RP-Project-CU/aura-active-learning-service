"""Configuration helpers for plug-and-play service mode."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
from typing import Any, Dict

import yaml


def _env_int(name: str, default: int) -> int:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return int(value)
    except ValueError:
        return default


def _env_float(name: str, default: float) -> float:
    value = os.getenv(name)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    normalized = value.strip().lower()
    if normalized in {"1", "true", "yes", "y", "on"}:
        return True
    if normalized in {"0", "false", "no", "n", "off"}:
        return False
    return default


@dataclass(frozen=True)
class ServiceConfig:
    models_dir: Path
    processed_csv: Path
    reviewed_cases_json: Path
    review_queue_json: Path
    min_new_samples: int
    seed: int
    default_force: bool
    callback_url: str | None
    callback_auth: str | None
    default_sample_size: int
    random_fraction: float
    hf_repo_id: str | None
    hf_token: str | None


def _read_yaml(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    return yaml.safe_load(path.read_text(encoding="utf-8")) or {}


def load_service_config(path: Path = Path("configs/service.yaml")) -> ServiceConfig:
    payload = _read_yaml(path)
    paths = payload.get("paths", {}) if isinstance(payload, dict) else {}
    training = payload.get("training", {}) if isinstance(payload, dict) else {}
    callback = payload.get("callback", {}) if isinstance(payload, dict) else {}
    sampling = payload.get("sampling", {}) if isinstance(payload, dict) else {}
    hf = payload.get("hf", {}) if isinstance(payload, dict) else {}

    models_dir = Path(os.getenv("MODELS_DIR", paths.get("models_dir", "models")))
    processed_csv = Path(os.getenv("PROCESSED_CSV", paths.get("processed_csv", "ml/processed/admin_reviewed.csv")))
    reviewed_cases_json = Path(
        os.getenv("REVIEWED_CASES_JSON", paths.get("reviewed_cases_json", "ml/processed/reviewed_cases.json"))
    )
    review_queue_json = Path(
        os.getenv("REVIEW_QUEUE_JSON", paths.get("review_queue_json", "ml/processed/review_queue.json"))
    )

    min_new_samples = _env_int("MIN_NEW_SAMPLES", int(training.get("min_new_samples", 50)))
    seed = _env_int("TRAIN_SEED", int(training.get("seed", 42)))
    default_force = _env_bool("TRAIN_FORCE", bool(training.get("force", False)))

    callback_url = os.getenv("CALLBACK_URL", callback.get("url"))
    callback_auth = os.getenv("CALLBACK_AUTH", callback.get("auth"))

    default_sample_size = _env_int("SAMPLE_SIZE", int(sampling.get("default_sample_size", 25)))
    random_fraction = _env_float("SAMPLE_RANDOM_FRACTION", float(sampling.get("random_fraction", 0.2)))
    random_fraction = max(0.0, min(1.0, random_fraction))

    hf_repo_id = os.getenv("HF_REPO_ID") or hf.get("repo_id") or None
    hf_token = os.getenv("HF_TOKEN") or hf.get("token") or None

    return ServiceConfig(
        models_dir=models_dir,
        processed_csv=processed_csv,
        reviewed_cases_json=reviewed_cases_json,
        review_queue_json=review_queue_json,
        min_new_samples=min_new_samples,
        seed=seed,
        default_force=default_force,
        callback_url=callback_url,
        callback_auth=callback_auth,
        default_sample_size=default_sample_size,
        random_fraction=random_fraction,
        hf_repo_id=hf_repo_id if hf_repo_id else None,
        hf_token=hf_token if hf_token else None,
    )
