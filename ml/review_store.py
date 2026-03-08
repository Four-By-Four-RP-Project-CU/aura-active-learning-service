"""File-backed review queue and reviewed-case storage."""

from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
from typing import Any, Dict, List


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _stable_case_id(case: Dict[str, Any]) -> str:
    raw = json.dumps(case, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def _read_json_array(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, list):
        return [item for item in payload if isinstance(item, dict)]
    return []


def _write_json_array(path: Path, data: List[Dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2), encoding="utf-8")


def create_review_tasks(
    queue_path: Path,
    sampled_cases: List[Dict[str, Any]],
) -> List[Dict[str, Any]]:
    queue = _read_json_array(queue_path)
    created: List[Dict[str, Any]] = []

    for item in sampled_cases:
        case = item["case"]
        case_id = str(case.get("caseId") or _stable_case_id(case))
        review_task_id = f"task_{case_id}_{len(queue) + len(created) + 1}"
        task = {
            "reviewTaskId": review_task_id,
            "caseId": case_id,
            "status": "NEW",
            "uncertaintyScore": float(item["uncertaintyScore"]),
            "sampledAt": _now_iso(),
            "case": case,
        }
        created.append(task)

    queue.extend(created)
    _write_json_array(queue_path, queue)
    return created


def submit_reviews(
    queue_path: Path,
    reviewed_cases_path: Path,
    reviews: List[Dict[str, Any]],
) -> Dict[str, Any]:
    queue = _read_json_array(queue_path)
    reviewed_cases = _read_json_array(reviewed_cases_path)
    by_task_id = {item.get("reviewTaskId"): item for item in queue}

    accepted_count = 0
    for review in reviews:
        review_task_id = review.get("reviewTaskId")
        case = review.get("case") if isinstance(review.get("case"), dict) else review
        if not isinstance(case, dict):
            continue

        if review_task_id in by_task_id:
            by_task_id[review_task_id]["status"] = "REVIEWED"
            by_task_id[review_task_id]["reviewedAt"] = _now_iso()
            by_task_id[review_task_id]["review"] = review

        reviewed_cases.append(case)
        accepted_count += 1

    _write_json_array(queue_path, list(by_task_id.values()))
    _write_json_array(reviewed_cases_path, reviewed_cases)

    return {
        "acceptedReviews": accepted_count,
        "totalReviewedCases": len(reviewed_cases),
        "queueSize": len(by_task_id),
    }


def load_review_queue(queue_path: Path) -> List[Dict[str, Any]]:
    return _read_json_array(queue_path)


def load_reviewed_cases(reviewed_cases_path: Path) -> List[Dict[str, Any]]:
    return _read_json_array(reviewed_cases_path)
