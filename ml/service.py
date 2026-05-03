"""FastAPI service for active-learning style retrain and prediction APIs."""

from __future__ import annotations

from contextlib import asynccontextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import random
from typing import Any, Dict, List, Optional, Union
from urllib import request as urllib_request

from fastapi import BackgroundTasks, FastAPI
from packaging.version import Version

from .app_config import ServiceConfig, load_service_config
from .export_reviewed_dataset import export_dataset_from_cases
from .predict import predict_case, predict_case_from_version
from .retrain_job import run_retrain
from .review_store import create_review_tasks, load_review_queue, load_reviewed_cases, submit_reviews
from .versioning import list_versions, next_patch_version, resolve_current_dir, update_current_pointer  # noqa: F401

@asynccontextmanager
async def _lifespan(app: FastAPI):
    cfg = load_service_config()
    if cfg.hf_repo_id:
        try:
            from .hf_store import sync_current_model
            version = sync_current_model(cfg.models_dir, cfg.hf_repo_id, cfg.hf_token)
            if version:
                print(f"HF Hub: synced model v{version}")
        except Exception as exc:
            print(f"HF Hub sync warning (continuing with local model): {exc}")
    yield


app = FastAPI(title="Admin Review Training Service", lifespan=_lifespan)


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
            hf_repo_id=cfg.hf_repo_id,
            hf_token=cfg.hf_token,
        )
        result_payload = {
            "status": result.get("status", "unknown"),
            "version": result.get("version"),
            "previous_version": result.get("previous_version"),
            "message": "training_complete",
            "metrics": result.get("metrics"),
            "previous_metrics": result.get("previous_metrics"),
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


@app.post("/model/promote")
def promote_model(payload: Dict[str, Any]) -> Dict[str, Any]:
    cfg = load_service_config()
    version_str = payload.get("version")
    if not version_str:
        return {"status": "error", "message": "version is required"}

    if version_str == "latest":
        versions = list_versions(cfg.models_dir)
        if not versions:
            return {"status": "error", "message": "No model versions available"}
        version = versions[-1]
    else:
        try:
            version = Version(version_str.lstrip("v"))
        except Exception:
            return {"status": "error", "message": f"Invalid version format: {version_str}"}

    version_dir = cfg.models_dir / f"v{version}"
    if not version_dir.exists():
        return {"status": "error", "message": f"Version {version} not found"}

    if not (version_dir / "model.joblib").exists():
        return {"status": "error", "message": f"model.joblib not found for version {version}"}

    current_dir = resolve_current_dir(cfg.models_dir)
    previous_version = current_dir.name[1:] if current_dir else None

    update_current_pointer(cfg.models_dir, version)

    if cfg.hf_repo_id:
        try:
            from .hf_store import upload_model_version
            upload_model_version(str(version), version_dir, cfg.hf_repo_id, cfg.hf_token, set_as_current=True)
        except Exception as exc:
            print(f"HF Hub upload failed (model promoted locally): {exc}")

    return {
        "status": "promoted",
        "version": str(version),
        "previous_version": previous_version,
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


@app.get("/retrain/status")
def retrain_status() -> Dict[str, Any]:
    """Return the result of the most recent retrain job, including promotion outcome."""
    cfg = load_service_config()
    status_path = cfg.models_dir / "retrain_status.json"
    if not status_path.exists():
        return {"status": "no_retrain_recorded"}
    return json.loads(status_path.read_text(encoding="utf-8"))


@app.post("/model/compare")
def compare_models(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Run cases through the current model and a chosen version side by side.

    Body:
      cases           – list of case objects (or single case)
      compare_version – version string to compare against, e.g. "1.0.0"
                        defaults to the version before the latest if omitted
    """
    cfg = load_service_config()
    cases = _extract_cases(payload.get("cases", payload))
    if not cases:
        return {"status": "error", "message": "No cases provided"}

    current_dir = resolve_current_dir(cfg.models_dir)
    if current_dir is None:
        return {"status": "error", "message": "No current model available"}

    current_version = current_dir.name[1:]

    # Default compare_version to the version just before current
    compare_version: Optional[str] = payload.get("compare_version")
    if not compare_version:
        all_versions = list_versions(cfg.models_dir)
        if len(all_versions) >= 2:
            compare_version = str(all_versions[-2])

    predictions = []
    for case in cases:
        current_pred = predict_case(case, cfg.models_dir)
        row: Dict[str, Any] = {
            "case_id": case.get("id") or case.get("patientId") or case.get("caseId"),
            "current": {"version": current_version, **current_pred},
        }
        if compare_version:
            try:
                compare_pred = predict_case_from_version(case, compare_version, cfg.models_dir)
                row["compare"] = {"version": compare_version, **compare_pred}
                row["agreement"] = (
                    current_pred["predictedDrug"] == compare_pred["predictedDrug"]
                    and current_pred["predictedStep"] == compare_pred["predictedStep"]
                )
            except FileNotFoundError:
                row["compare"] = {"version": compare_version, "error": "version not found locally"}
        predictions.append(row)

    # Metrics diff
    metrics_diff: Optional[Dict[str, Any]] = None
    if compare_version:
        compare_dir = cfg.models_dir / f"v{compare_version}"
        cur_m_path = current_dir / "metrics.json"
        cmp_m_path = compare_dir / "metrics.json"
        if cur_m_path.exists() and cmp_m_path.exists():
            cur_m = json.loads(cur_m_path.read_text(encoding="utf-8"))
            cmp_m = json.loads(cmp_m_path.read_text(encoding="utf-8"))
            metrics_diff = {
                "current": {"version": current_version, **cur_m},
                "compare": {"version": compare_version, **cmp_m},
                "delta": {k: round(cur_m.get(k, 0) - cmp_m.get(k, 0), 4) for k in cur_m},
            }

    agreement_rate: Optional[float] = None
    if compare_version:
        agreed = sum(1 for p in predictions if p.get("agreement") is True)
        agreement_rate = round(agreed / len(predictions), 4) if predictions else None

    return {
        "status": "ok",
        "current_version": current_version,
        "compare_version": compare_version,
        "case_count": len(predictions),
        "agreement_rate": agreement_rate,
        "metrics_diff": metrics_diff,
        "predictions": predictions,
    }
