"""FastAPI service to trigger retraining from admin backend."""

from __future__ import annotations

from datetime import datetime, timezone
import os
from pathlib import Path
import json
from typing import Any, Dict, List, Optional, Union
from urllib import request as urllib_request

from fastapi import BackgroundTasks, FastAPI
import yaml

from .export_reviewed_dataset import export_dataset_from_cases
from .retrain_job import run_retrain
from .versioning import list_versions, next_patch_version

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
    status_path.write_text(json.dumps(payload_with_time, indent=2), encoding="utf-8")


def _load_config() -> Dict[str, Any]:
    config_path = Path("configs/config.yaml")
    if not config_path.exists():
        return {}
    return yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}


def _planned_version(models_dir: Path) -> str:
    versions = list_versions(models_dir)
    if versions:
        return str(next_patch_version(versions[-1]))
    return "1.0.0"


def _run_retrain_and_callback(
    cases: List[Dict[str, Any]],
    min_new: int,
    force: bool,
    callback_url: Optional[str],
    callback_auth: Optional[str],
) -> None:
    output_path = Path("ml/processed/admin_reviewed.csv")
    export_dataset_from_cases(cases, output_path)

    try:
        result = run_retrain(
            output_path,
            models_dir=Path("models"),
            min_new=min_new,
            seed=42,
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

    _write_retrain_status(Path("models"), result_payload)

    if callback_url:
        try:
            _post_callback(callback_url, result_payload, callback_auth)
        except Exception as exc:
            print(f"Callback failed: {exc}")


@app.post("/retrain")
def retrain(
    payload: Union[List[Dict[str, Any]], Dict[str, Any]],
    background_tasks: BackgroundTasks,
) -> Dict[str, Any]:
    if isinstance(payload, dict):
        cases = payload.get("cases", [])
        min_new = int(payload.get("min_new", 50))
        force = bool(payload.get("force", False))
        callback_url = payload.get("callback_url") or payload.get("callbackUrl")
    else:
        cases = payload
        min_new = 50
        force = False
        callback_url = None

    config = _load_config()
    callback_config = config.get("callback", {}) if isinstance(config, dict) else {}
    config_callback_url = callback_config.get("url")
    config_callback_auth = callback_config.get("auth")

    env_callback_url = os.getenv("CALLBACK_URL")
    env_callback_auth = os.getenv("CALLBACK_AUTH")

    callback_url = callback_url or config_callback_url or env_callback_url
    callback_auth = config_callback_auth or env_callback_auth

    background_tasks.add_task(
        _run_retrain_and_callback,
        cases,
        min_new,
        force,
        callback_url,
        callback_auth,
    )
    return {
        "status": "STARTED",
        "version": _planned_version(Path("models")),
        "message": "training_started",
    }
