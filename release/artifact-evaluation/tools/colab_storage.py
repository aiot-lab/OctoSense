"""Atomic run records and explicitly owned disposable Colab directories."""

from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path
from uuid import uuid4


OWNER_FILE = ".octosense-cache-owner.json"
OWNER = "octosense_colab_ae"


def atomic_json(path: Path, payload: object) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".pending-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            json.dump(payload, stream, indent=2, ensure_ascii=False, default=str)
            stream.write("\n")
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


def owned_cache(path: Path) -> bool:
    path = Path(path)
    if path.is_symlink() or not path.is_dir():
        return False
    try:
        marker = json.loads((path / OWNER_FILE).read_text())
        return marker.get("owner") == OWNER and marker.get("path") == str(path.resolve())
    except (OSError, ValueError, AttributeError):
        return False


def new_cache(preferred: Path) -> Path:
    """Allocate a fresh directory without adopting or deleting existing contents."""
    preferred = Path(preferred)
    preferred.parent.mkdir(parents=True, exist_ok=True)
    if preferred.exists() or preferred.is_symlink():
        path = Path(tempfile.mkdtemp(prefix=f"{preferred.name}-", dir=preferred.parent))
    else:
        try:
            preferred.mkdir()
            path = preferred
        except FileExistsError:
            path = Path(tempfile.mkdtemp(prefix=f"{preferred.name}-", dir=preferred.parent))
    atomic_json(path / OWNER_FILE, {"owner": OWNER, "path": str(path.resolve())})
    return path


def remove_owned_cache(path: Path) -> bool:
    if not owned_cache(path):
        return False
    shutil.rmtree(path)
    return True


def save_run_summary(directory: Path, filename: str, payload: dict) -> Path:
    """Keep an immutable snapshot and update the compatible latest report atomically."""
    run_id = str(payload.get("run_id") or uuid4().hex)
    if Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("run_id must be a single directory name")
    payload["run_id"] = run_id
    path = Path(directory) / "runs" / run_id / filename
    # Repeated interactive cell execution within one batch keeps both reports.
    if path.exists():
        path = path.parent / f"{path.stem}-{uuid4().hex}{path.suffix}"
    atomic_json(path, payload)
    atomic_json(Path(directory) / filename, payload)
    return path


def indexed_path(directory: Path, group: str, identity: str, filename: str) -> Path:
    """Select an exact run record, falling back only when no such record exists."""
    if not identity or Path(identity).name != identity or identity in {".", ".."}:
        raise ValueError("Invalid record identity")
    archived = Path(directory) / group / identity / filename
    return archived if archived.exists() else Path(directory) / filename


def atomic_text(path: Path, content: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                     prefix=".pending-", delete=False) as stream:
        pending = Path(stream.name)
        try:
            stream.write(content)
            stream.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)
