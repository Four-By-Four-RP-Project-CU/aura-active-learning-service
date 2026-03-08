"""FastAPI service for active-learning style retrain and prediction APIs."""

from __future__ import annotations

from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Union
from urllib import request as urllib_request

from fastapi import BackgroundTasks, FastAPI

from .app_config import ServiceConfig, load_service_config
from .export_reviewed_dataset import export_dataset_from_cases
from .predict import predict_case
from .retrain_job import run_retrain
from .review_store import create_review_tasks, load_review_queue, load_reviewed_cases, submit_reviews
from .versioning import list_versions, next_patch_version, resolve_current_dir

app = FastAPI(title="Admin Review Training Service")


def _post_callback(callback_url: str, payload: Dict[str, Any], auth_header: Optional[str]) -> None:
    data = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if auth_header:
        headers["Authorization"] = auth_header
    req = urllib_request.Request(
        callback_url,
        data=data,
        headers=headers,
        method="POST",
    )
    with urllib_request.urlopen(req, timeout=15) as response:
        response.read()


def _write_retrain_status(models_dir: Path, payload: Dict[str, Any]) -> None:
    status_path = models_dir / "retrain_status.json"
    payload_with_time = {
        **payload,
        "recorded_at": datetime.now(timezone.utc).isoformat(),
    }
    status_path.parent.mkdir(parents=True, exist_ok=True)
    status_path.write_text(json.dumps(payload_with_time, indent=2), encoding="utf-8")


def _planned_version(models_dir: Path) -> str:
    versions = list_versions(models_dir)
    if versions:
        return str(next_patch_version(versions[-1]))
    return "1.0.0"


def _extract_cases(payload: Union[List[Dict[str, Any]], Dict[str, Any]]) -> List[Dict[str, Any]]:
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]

    if not isinstance(payload, dict):
        return []

    if isinstance(payload.get("cases"), list):
        return [item for item in payload["cases"] if isinstance(item, dict)]
    if isinstance(payload.get("case"), dict):
        return [payload["case"]]
    return [payload]


def _uncertainty_score(case: Dict[str, Any], cfg: ServiceConfig) -> float:
    confidence = case.get("confidencePredictedDrugStep")
    try:
        if confidence is not None:
            score = 1.0 - float(confidence)
            return max(0.0, min(1.0, score))
    except (TypeError, ValueError):
        pass

    try:
        score = 1.0 - float(predict_case(case, cfg.models_dir).get("confidence", 0.5))
        return max(0.0, min(1.0, score))
    except Exception:
        return 0.5


def _sample_cases(
    cases: List[Dict[str, Any]],
    sample_size: int,
    random_fraction: float,
    cfg: ServiceConfig,
) -> List[Dict[str, Any]]:
    if not cases or sample_size <= 0:
        return []

    scored = [{"case": case, "uncertaintyScore": _uncertainty_score(case, cfg)} for case in cases]
    scored.sort(key=lambda item: item["uncertaintyScore"], reverse=True)

    sample_size = min(sample_size, len(scored))
    random_fraction = max(0.0, min(1.0, random_fraction))
    random_count = min(int(round(sample_size * random_fraction)), sample_size)
    top_count = sample_size - random_count

    selected = scored[:top_count]
    leftovers = scored[top_count:]

    if random_count > 0 and leftovers:
        rng = random.Random(42)
        selected.extend(rng.sample(leftovers, k=min(random_count, len(leftovers))))
    return selected


def _run_retrain_and_callback(
    cfg: ServiceConfig,
    cases: List[Dict[str, Any]],
    min_new: int,
    force: bool,
    callback_url: Optional[str],
    callback_auth: Optional[str],
) -> None:
    export_dataset_from_cases(cases, cfg.processed_csv)

    try:
        result = run_retrain(
            cfg.processed_csv,
            models_dir=cfg.models_dir,
            min_new=min_new,
            seed=cfg.seed,
            force=force,
        )
        result_payload = {
            "status": result.get("status", "unknown"),
            "version": result.get("version"),
            "message": "training_complete",
            "metrics": result.get("metrics"),
            "reason": result.get("reason"),
        }
    except ValueError as exc:
        result_payload = {
            "status": "error",
            "message": "training_failed",
            "reason": str(exc),
        }

    _write_retrain_status(cfg.models_dir, result_payload)

    if callback_url:
        try:
            _post_callback(callback_url, result_payload, callback_auth)
        except Exception as exc:
            print(f"Callback failed: {exc}")


@app.get("/health")
def health() -> Dict[str, Any]:
    cfg = load_service_config()
    current_dir = resolve_current_dir(cfg.models_dir)
    return {
        "status": "ok",
        "service": "active-learning-ml",
        "current_model": current_dir.name if current_dir else None,
    }


@app.get("/model/status")
def model_status() -> Dict[str, Any]:
    cfg = load_service_config()
    current_dir = resolve_current_dir(cfg.models_dir)
    versions = [str(v) for v in list_versions(cfg.models_dir)]
    queue = load_review_queue(cfg.review_queue_json)
    reviewed = load_reviewed_cases(cfg.reviewed_cases_json)

    retrain_status_path = cfg.models_dir / "retrain_status.json"
    retrain_status = {}
    if retrain_status_path.exists():
        retrain_status = json.loads(retrain_status_path.read_text(encoding="utf-8"))

    return {
        "current_model_version": current_dir.name[1:] if current_dir else None,
        "available_versions": versions,
        "queue_size": len(queue),
        "reviewed_case_count": len(reviewed),
        "retrain_status": retrain_status,
    }


@app.post("/predict")
def predict(payload: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Dict[str, Any]:
    cfg = load_service_config()
    cases = _extract_cases(payload)
    if not cases:
        return {"status": "error", "message": "No case payload provided"}

    predictions = [predict_case(case, cfg.models_dir) for case in cases]
    current_dir = resolve_current_dir(cfg.models_dir)
    return {
        "status": "ok",
        "model_version": current_dir.name[1:] if current_dir else None,
        "predictions": predictions,
    }


@app.post("/sample-for-review")
def sample_for_review(payload: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Dict[str, Any]:
    cfg = load_service_config()
    if isinstance(payload, dict):
        sample_size = int(payload.get("sample_size", cfg.default_sample_size))
        random_fraction = float(payload.get("random_fraction", cfg.random_fraction))
    else:
        sample_size = cfg.default_sample_size
        random_fraction = cfg.random_fraction

    cases = _extract_cases(payload)
    sampled = _sample_cases(cases, sample_size, random_fraction, cfg)
    tasks = create_review_tasks(cfg.review_queue_json, sampled)
    return {
        "status": "ok",
        "requested": len(cases),
        "sampled": len(tasks),
        "tasks": tasks,
    }


@app.post("/submit-review")
def submit_review(payload: Union[Dict[str, Any], List[Dict[str, Any]]]) -> Dict[str, Any]:
    cfg = load_service_config()
    if isinstance(payload, dict) and isinstance(payload.get("reviews"), list):
        reviews = [item for item in payload["reviews"] if isinstance(item, dict)]
    elif isinstance(payload, list):
        reviews = [item for item in payload if isinstance(item, dict)]
    elif isinstance(payload, dict):
        reviews = [payload]
    else:
        reviews = []

    result = submit_reviews(cfg.review_queue_json, cfg.reviewed_cases_json, reviews)
    reviewed_cases = load_reviewed_cases(cfg.reviewed_cases_json)
    export_dataset_from_cases(reviewed_cases, cfg.processed_csv)
    return {"status": "ok", **result, "dataset_path": str(cfg.processed_csv)}


@app.post("/retrain")
def retrain(
    payload: Union[List[Dict[str, Any]], Dict[str, Any]],
    background_tasks: BackgroundTasks,
) -> Dict[str, Any]:
    cfg = load_service_config()
    if isinstance(payload, dict):
        cases = [item for item in payload.get("cases", []) if isinstance(item, dict)]
        min_new = int(payload.get("min_new", cfg.min_new_samples))
        force = bool(payload.get("force", cfg.default_force))
        callback_url = payload.get("callback_url") or payload.get("callbackUrl")
    else:
        cases = [item for item in payload if isinstance(item, dict)]
        min_new = cfg.min_new_samples
        force = cfg.default_force
        callback_url = None

    callback_url = callback_url or cfg.callback_url
    callback_auth = cfg.callback_auth

    background_tasks.add_task(
        _run_retrain_and_callback,
        cfg,
        cases,
        min_new,
        force,
        callback_url,
        callback_auth,
    )
    return {
        "status": "STARTED",
        "version": _planned_version(cfg.models_dir),
        "message": "training_started",
    }
