"""WidarGait source acquisition for dataset cards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath
from typing import Any

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage.sources.verified import download_verified_file

_ARCHIVE_NAME_PATTERN = re.compile(r"2019\d{4}(?:_sup)?\.zip")
_DATE_PATTERN = re.compile(r"2019\d{4}")
_MEMBER_PATTERN = re.compile(r"user(\d+)-(\d+)-(\d+)-r(\d+)\.dat")


def _extract_archive(archive_path: Path, dataset_root: Path, *, date: str) -> list[dict[str, Any]]:
    """Merge supplemental paths by date, preserve empty sources, and reject conflicts."""
    if not _DATE_PATTERN.fullmatch(date):
        raise ValueError("Invalid WidarGait archive date.")
    rows: list[dict[str, Any]] = []
    seen: set[str] = set()
    root = Path(dataset_root).resolve()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            name = PurePosixPath(info.filename)
            if (
                name.is_absolute()
                or ".." in name.parts
                or "\\" in info.filename
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise ValueError("Unsafe member in WidarGait source archive.")
            if info.is_dir() or name.suffix != ".dat":
                continue
            match = _MEMBER_PATTERN.fullmatch(name.name)
            if match is None or len(name.parts) < 2 or name.parts[-2] != f"user{match[1]}":
                raise ValueError(f"Invalid WidarGait source member: {info.filename}")
            dated = [part[:8] for part in name.parts if re.fullmatch(r"2019\d{4}(?:_sup)?", part)]
            if any(value != date for value in dated):
                raise ValueError("WidarGait member date conflicts with its archive.")
            relative = Path("CSI") / date / name.parts[-2] / name.name
            if relative.as_posix() in seen:
                raise ValueError(f"Duplicate WidarGait archive identity: {relative}")
            seen.add(relative.as_posix())
            target = root / relative
            if not target.resolve().is_relative_to(root):
                raise ValueError("WidarGait extraction escapes its destination.")
            data = archive.read(info)
            digest = hashlib.sha256(data).hexdigest()
            if target.exists():
                if (
                    target.is_symlink()
                    or not target.is_file()
                    or hashlib.sha256(target.read_bytes()).hexdigest() != digest
                ):
                    raise ValueError(f"Conflicting existing WidarGait source: {relative}")
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                fd, temporary = tempfile.mkstemp(prefix=f".{target.name}.", dir=target.parent)
                staging = Path(temporary)
                try:
                    with os.fdopen(fd, "wb") as stream:
                        stream.write(data)
                    os.replace(staging, target)
                finally:
                    staging.unlink(missing_ok=True)
            rows.append({"path": relative.as_posix(), "bytes": len(data), "sha256": digest})
    if not rows:
        raise ValueError("WidarGait archive contains no original DAT recordings.")
    return rows


def _source_ready(dataset_root: Path, receipt_path: Path) -> bool:
    if not receipt_path.is_file():
        return False
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
        files = payload.get("files")
        if not isinstance(files, list) or not files:
            return False
        for entry in files:
            path = dataset_root / str(entry["path"])
            if not path.is_file() or path.stat().st_size != int(entry["bytes"]):
                return False
        return True
    except (OSError, KeyError, TypeError, ValueError):
        return False


def _other_receipt_paths(receipts_root: Path, *, exclude_source_id: str) -> set[str]:
    paths: set[str] = set()
    if not receipts_root.is_dir():
        return paths
    for candidate in receipts_root.glob("*.json"):
        if candidate.stem == exclude_source_id:
            continue
        try:
            payload = json.loads(candidate.read_text(encoding="utf-8"))
            for entry in payload.get("files", ()):
                if isinstance(entry, dict) and entry.get("path"):
                    paths.add(str(entry["path"]))
        except (OSError, TypeError, ValueError):
            continue
    return paths


def _write_receipt_atomically(receipt_path: Path, payload: dict[str, Any]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{receipt_path.name}.", dir=receipt_path.parent)
    staging = Path(temporary)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, sort_keys=True)
            handle.write("\n")
        os.replace(staging, receipt_path)
    finally:
        staging.unlink(missing_ok=True)


def acquire_sources(
    sources: tuple[SourceFile, ...],
    root: Path,
    *,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Download, verify, and idempotently extract WidarGait sources into a cache root.

    Each source is tracked by an individual receipt under ``root/_receipts/<source_id>.json``.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    downloads_root = dataset_root / "_downloads"
    receipts_root = dataset_root / "_receipts"
    downloads_root.mkdir(parents=True, exist_ok=True)
    receipts_root.mkdir(parents=True, exist_ok=True)

    for source in sources:
        filename = source.filename
        if Path(filename).name != filename or not _ARCHIVE_NAME_PATTERN.fullmatch(filename):
            raise ValueError("Invalid WidarGait source archive filename.")
        date = str(source.extra.get("date") or filename[:8]).strip()
        if not _DATE_PATTERN.fullmatch(date):
            raise ValueError(f"WidarGait source {source.source_id!r} has invalid date {date!r}")

        receipt_path = receipts_root / f"{source.source_id}.json"
        if not force and _source_ready(dataset_root, receipt_path):
            continue

        announce(f"widargait https: {filename} <= {source.url}")
        archive_path = download_verified_file(
            source.to_download_dict(),
            downloads_root / filename,
            force=force,
        )
        rows = _extract_archive(archive_path, dataset_root, date=date)
        other_paths = _other_receipt_paths(receipts_root, exclude_source_id=source.source_id)
        if any(row["path"] in other_paths for row in rows):
            raise ValueError("Duplicate WidarGait source identity across archives.")

        _write_receipt_atomically(
            receipt_path,
            {
                "source_id": source.source_id,
                "filename": source.filename,
                "size": source.size,
                "url": source.url,
                "transport": "http_archive",
                "date": date,
                "files": rows,
            },
        )

    return dataset_root


def download_widargait_dataset(
    dataset_root: Path,
    *,
    variant: str = "full",
    representation: str = "raw_csi",
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one WidarGait (variant, representation) pair."""
    card = get_dataset_card("widargait")
    if card is None:
        raise RuntimeError("WidarGait card is unavailable")
    sources = resolve_sources(
        card,
        variant=variant,
        modality="wifi",
        representation=representation,
    )
    return acquire_sources(
        sources,
        dataset_root,
        force=force,
        announce_download=announce_download,
    )


__all__ = [
    "acquire_sources",
    "download_widargait_dataset",
]
