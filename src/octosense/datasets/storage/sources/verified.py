"""Install public HTTP files only after validating their release metadata."""

from __future__ import annotations

import hashlib
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from octosense.datasets.storage.sources.http import download_from_http


def matches_verified_file(path: Path, source: Mapping[str, Any]) -> bool:
    """Check published size, optional checksum and the expected binary format.

    Args:
        path (Path): Existing file to inspect.
        source (Mapping[str, Any]): Published ``size`` and optional ``md5``,
            ``sha1`` or ``sha256``. ``filename`` selects ZIP format validation.

    Returns:
        bool: Whether all configured checks passed.
    """
    if not path.is_file() or path.stat().st_size != source["size"]:
        return False
    with path.open("rb") as stream:
        header = stream.read(512)
        if header.lstrip().lower().startswith((b"<!doctype html", b"<html")):
            return False
        if str(source.get("filename", path.name)).lower().endswith(
            ".zip"
        ) and not header.startswith((b"PK\x03\x04", b"PK\x05\x06", b"PK\x07\x08")):
            return False
        for algorithm in ("sha256", "sha1", "md5"):
            if source.get(algorithm):
                stream.seek(0)
                if hashlib.file_digest(stream, algorithm).hexdigest() != source[algorithm]:
                    return False
    return True


def download_verified_file(source: Mapping[str, Any], target: Path, *, force: bool = False) -> Path:
    """Fetch a published binary file and atomically install a verified result.

    Args:
        source (Mapping[str, Any]): Public ``url``, positive byte ``size``, optional
            original ``filename`` and publisher checksum.
        target (Path): Destination file. Its parent is created when needed.
        force (bool): Fetch again even when the existing destination verifies.

    Returns:
        Path: Verified destination file.

    Raises:
        ValueError: Release metadata is invalid or received bytes fail validation.

    Note:
        A failed transfer preserves an existing destination and removes its
        temporary partial file. This function does not extract archives.
    """
    if type(source.get("size")) is not int or source["size"] <= 0:
        raise ValueError("A verified download requires a positive published byte size.")
    if not force and matches_verified_file(target, source):
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
    os.close(fd)
    staging = Path(temporary)
    try:
        download_from_http(source["url"], staging)
        if not matches_verified_file(
            staging, {**source, "filename": source.get("filename", target.name)}
        ):
            raise ValueError(
                f"Downloaded {target.name} failed published size, checksum or format checks."
            )
        os.replace(staging, target)
    finally:
        staging.unlink(missing_ok=True)
    return target
