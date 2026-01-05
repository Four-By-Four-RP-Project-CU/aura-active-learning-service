"""Model versioning helpers."""

from __future__ import annotations

from pathlib import Path
from typing import List, Optional

from packaging.version import Version


def list_versions(models_dir: Path) -> List[Version]:
    versions: List[Version] = []
    if not models_dir.exists():
        return versions
    for child in models_dir.iterdir():
        if child.is_dir() and child.name.startswith("v"):
            try:
                versions.append(Version(child.name[1:]))
            except ValueError:
                continue
    return sorted(versions)


def next_patch_version(current: Version) -> Version:
    return Version(f"{current.major}.{current.minor}.{current.micro + 1}")


def resolve_current_dir(models_dir: Path) -> Optional[Path]:
    pointer = models_dir / "current"
    if pointer.is_file():
        content = pointer.read_text(encoding="utf-8").strip()
        if content:
            candidate = models_dir / f"v{content}"
            if candidate.exists():
                return candidate
    versions = list_versions(models_dir)
    if not versions:
        return None
    return models_dir / f"v{versions[-1]}"


def update_current_pointer(models_dir: Path, version: Version) -> None:
    pointer = models_dir / "current"
    pointer.write_text(str(version), encoding="utf-8")
