"""Hugging Face Hub model registry helpers."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from huggingface_hub import HfApi, hf_hub_download, snapshot_download


def _token(override: Optional[str]) -> Optional[str]:
    return override or os.getenv("HF_TOKEN")


def upload_model_version(
    version: str,
    version_dir: Path,
    repo_id: str,
    token: Optional[str] = None,
    set_as_current: bool = True,
) -> None:
    """Upload a trained model version folder to the HF Hub repo."""
    tok = _token(token)
    api = HfApi(token=tok)

    api.upload_folder(
        folder_path=str(version_dir),
        repo_id=repo_id,
        path_in_repo=f"v{version}",
        repo_type="model",
        commit_message=f"Add model v{version}",
    )

    if set_as_current:
        api.upload_file(
            path_or_fileobj=version.encode("utf-8"),
            path_in_repo="current",
            repo_id=repo_id,
            repo_type="model",
            commit_message=f"Promote model v{version}",
        )


def download_model_version(
    version: str,
    models_dir: Path,
    repo_id: str,
    token: Optional[str] = None,
) -> None:
    """Download all artifacts for a specific version into models_dir/v{version}/."""
    snapshot_download(
        repo_id=repo_id,
        repo_type="model",
        allow_patterns=[f"v{version}/*"],
        local_dir=str(models_dir),
        token=_token(token),
    )


def get_current_version_from_hub(
    repo_id: str,
    token: Optional[str] = None,
) -> Optional[str]:
    """Return the version string stored in the 'current' file on HF Hub."""
    try:
        cached = hf_hub_download(
            repo_id=repo_id,
            filename="current",
            repo_type="model",
            token=_token(token),
        )
        return Path(cached).read_text(encoding="utf-8").strip()
    except Exception:
        return None


def sync_current_model(
    models_dir: Path,
    repo_id: str,
    token: Optional[str] = None,
) -> Optional[str]:
    """Ensure the current promoted model is available locally.

    Downloads from HF Hub only when the version directory is missing.
    Updates the local 'current' pointer file.
    Returns the version string, or None if the hub has no model yet.
    """
    version = get_current_version_from_hub(repo_id, token)
    if version is None:
        return None

    version_dir = models_dir / f"v{version}"
    if not (version_dir / "model.joblib").exists():
        download_model_version(version, models_dir, repo_id, token)

    (models_dir / "current").write_text(version, encoding="utf-8")
    return version
