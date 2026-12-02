"""Acquire and load the pinned OctoNet FMCW teaching population from its official source.

Expected sizes and SHA-256 digests ship with the package under sources/ and
originate from Git LFS pointers at the fixed source revision. Cached indexes
never authorize pickle decoding: the packaged manifest remains the authority
for each read.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.parse
import urllib.request
from functools import lru_cache
from pathlib import Path

from .labels import tutorial_activities
from .release_dataset import ReleaseDataset
from .release_index import SCHEMA_VERSION, ManifestEntry, ReleaseManifest, parse_release_file

REPOSITORY = "hku-aiot/OctoNet"
REVISION = "4f2d253596bd06274575b481021cba4007759922"
TUTORIAL_USERS: dict[str, str] = {"1": "train", "10": "val", "5": "test"}

_SOURCES_DIR = Path(__file__).resolve().parents[1] / "sources"


def tutorial_manifest() -> ReleaseManifest:
    """Read the immutable, packaged source inventory without network access."""
    payload: ReleaseManifest = json.loads(
        (_SOURCES_DIR / "tutorial_manifest.json").read_text(encoding="utf-8")
    )
    if (
        payload.get("schema_version") != SCHEMA_VERSION
        or payload.get("repository") != REPOSITORY
        or payload.get("revision") != REVISION
        or len(payload.get("files", [])) != 150
    ):
        raise ValueError("Invalid packaged OctoNet tutorial manifest")
    selection = payload.get("selection")
    if selection is None or selection.get("activities") != list(tutorial_activities()):
        raise ValueError("OctoNet tutorial manifest activities disagree with tutorial-label.yaml")
    return payload


_DEFAULT_TUTORIAL_MANIFEST = tutorial_manifest


@lru_cache(maxsize=1)
def _default_tutorial_manifest_sha256() -> str:
    payload = _DEFAULT_TUTORIAL_MANIFEST()
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def tutorial_root(path: Path | None) -> Path:
    """Resolve an explicit root or the revision-scoped user cache directory."""
    if path is not None:
        return Path(path).expanduser().resolve()
    datasets_root = os.environ.get("OCTOSENSE_DATASETS_ROOT")
    if datasets_root:
        return (Path(datasets_root).expanduser() / "octonet" / REVISION / "tutorial").resolve()
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache")).expanduser()
    return (cache_root / "octosense" / "datasets" / "octonet" / REVISION / "tutorial").resolve()


def _verify_file(path: Path, entry: ManifestEntry) -> None:
    if not path.is_file() or path.stat().st_size != entry["size_bytes"]:
        raise ValueError(f"OctoNet file size mismatch: {entry['path']}")
    with path.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != entry["sha256"]:
        raise ValueError(f"OctoNet file SHA-256 mismatch: {entry['path']}")


def _download_file(root: Path, entry: ManifestEntry, *, force: bool = False) -> None:
    """Verify cached bytes or atomically publish one verified official file."""
    resolved_root = Path(root).expanduser().resolve()
    item = parse_release_file(entry["path"], entry["size_bytes"])
    target = resolved_root / item.path
    if not target.resolve().is_relative_to(resolved_root):
        raise ValueError("OctoNet source path escapes dataset root")
    if target.exists() and not force:
        _verify_file(target, entry)
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/datasets/{REPOSITORY}/resolve/{REVISION}/" + urllib.parse.quote(
        item.path
    )
    request = urllib.request.Request(url, headers={"User-Agent": "OctoSense/0.1"})
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=target.name + ".", suffix=".partial", delete=False
        ) as stream:
            temporary = Path(stream.name)
            checksum = hashlib.sha256()
            size = 0
            with urllib.request.urlopen(request, timeout=120) as response:
                while chunk := response.read(1024 * 1024):
                    size += len(chunk)
                    if size > entry["size_bytes"]:
                        raise ValueError(f"OctoNet download exceeds expected size: {item.path}")
                    stream.write(chunk)
                    checksum.update(chunk)
            if size != entry["size_bytes"] or checksum.hexdigest() != entry["sha256"]:
                raise ValueError(f"OctoNet download failed size/SHA-256 verification: {item.path}")
        if target.exists() and not force:
            _verify_file(target, entry)
        else:
            temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def build_tutorial_dataset(
    dataset_root: Path,
    *,
    task: str = "activity",
) -> ReleaseDataset:
    """Construct the official tutorial ReleaseDataset without writing to dataset_root."""
    payload = tutorial_manifest()
    dataset = ReleaseDataset(
        dataset_root,
        None,
        True,
        _index_payload=payload,
    )
    manifest_sha256 = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()
    dataset._dataset_metadata.extra.update(
        variant="tutorial",
        sensor="fmcw",
        representation="point_cloud",
        task=task,
        source_revision=REVISION,
        source_repository=REPOSITORY,
        source_manifest_sha256=manifest_sha256,
    )
    return dataset


__all__ = [
    "REPOSITORY",
    "REVISION",
    "TUTORIAL_USERS",
    "_download_file",
    "_verify_file",
    "build_tutorial_dataset",
    "tutorial_manifest",
    "tutorial_root",
]
