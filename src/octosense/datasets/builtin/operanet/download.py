"""OPERAnet source acquisition for dataset cards."""

from __future__ import annotations

import hashlib
import json
import os
import re
import stat
import tempfile
import time
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage.sources.verified import download_verified_file

from .ingest import DATASET_ID, WIFI_SYSTEMS, require_wifi_decoder


def _extract_original_archive(
    archive_path: Path,
    root: Path,
    system_id: str,
    *,
    force: bool = False,
) -> list[dict[str, object]]:
    """Stream original CSV/MAT members safely and return verified file metadata."""
    root = root.resolve()
    suffix = "csv" if system_id.startswith("uwb") else "mat"
    rows: list[dict[str, object]] = []
    seen: set[str] = set()
    with zipfile.ZipFile(archive_path) as archive:
        for info in archive.infolist():
            member = PurePosixPath(info.filename)
            if (
                member.is_absolute()
                or ".." in member.parts
                or "\\" in info.filename
                or stat.S_ISLNK(info.external_attr >> 16)
            ):
                raise ValueError("Unsafe OPERAnet archive member")
            if info.is_dir() or not re.fullmatch(
                rf"{re.escape(system_id)}_exp[0-9]+\.{suffix}", member.name
            ):
                continue
            target = root / system_id / member.name
            if not target.resolve().is_relative_to(root) or member.name in seen:
                raise ValueError("Duplicate or escaping OPERAnet source path")
            seen.add(member.name)
            target.parent.mkdir(parents=True, exist_ok=True)
            descriptor, name = tempfile.mkstemp(dir=target.parent, prefix=".extract-")
            staging = Path(name)
            try:
                digest = hashlib.sha256()
                with os.fdopen(descriptor, "wb") as output, archive.open(info) as source:
                    while block := source.read(1024 * 1024):
                        output.write(block)
                        digest.update(block)
                if staging.stat().st_size != info.file_size:
                    raise ValueError("OPERAnet extracted member size mismatch")
                if target.exists() and not force:
                    with target.open("rb") as existing:
                        if (
                            hashlib.file_digest(existing, "sha256").hexdigest()
                            != digest.hexdigest()
                        ):
                            raise ValueError("Conflicting existing OPERAnet source file")
                else:
                    os.replace(staging, target)
                rows.append(
                    {
                        "path": target.relative_to(root).as_posix(),
                        "size": info.file_size,
                        "sha256": digest.hexdigest(),
                    }
                )
            finally:
                staging.unlink(missing_ok=True)
    if not rows:
        raise ValueError("OPERAnet archive contains no original experiment files")
    return sorted(rows, key=lambda item: str(item["path"]))


def _source_ready(dataset_root: Path, receipt_path: Path) -> bool:
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
        files = payload.get("files")
        if not isinstance(files, list) or not files:
            return False
        return all(
            isinstance(entry, dict)
            and isinstance(entry.get("path"), str)
            and isinstance(entry.get("size"), int)
            and (dataset_root / entry["path"]).is_file()
            and (dataset_root / entry["path"]).stat().st_size == entry["size"]
            for entry in files
        )
    except (OSError, ValueError, TypeError):
        return False


def _write_receipt(receipt_path: Path, payload: dict[str, object]) -> None:
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    fd, name = tempfile.mkstemp(dir=receipt_path.parent, prefix=f".{receipt_path.stem}-")
    os.close(fd)
    staging = Path(name)
    try:
        staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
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
    """Download, verify, and idempotently extract OPERAnet sources into a cache root.

    Each source is tracked by an individual receipt under ``root/_receipts/<source_id>.json``
    so repeated calls reuse verified extracted files without duplicate transfers.
    """
    if any(source.source_id in WIFI_SYSTEMS for source in sources):
        require_wifi_decoder()

    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    downloads_root = dataset_root / "_downloads"
    receipts_root = dataset_root / "_receipts"
    downloads_root.mkdir(parents=True, exist_ok=True)
    receipts_root.mkdir(parents=True, exist_ok=True)

    for source in sources:
        receipt_path = receipts_root / f"{source.source_id}.json"
        if not force and receipt_path.is_file() and _source_ready(dataset_root, receipt_path):
            continue

        name = source.filename
        if Path(name).name != name or not name.endswith(".zip"):
            raise ValueError("OPERAnet archive filename must be a plain ZIP filename.")

        announce(f"OPERAnet {source.source_id}: {name} ({source.size} bytes)")
        transfer_source = source.to_download_dict()
        # Figshare redirects may be cached beyond the signed S3 URL's expiry.
        separator = "&" if "?" in source.url else "?"
        transfer_source["url"] = f"{source.url}{separator}octosense_download={time.time_ns()}"
        archive_path = download_verified_file(
            transfer_source,
            downloads_root / name,
            force=force,
        )
        extracted_files = _extract_original_archive(
            archive_path,
            dataset_root,
            source.source_id,
            force=force,
        )
        _write_receipt(
            receipt_path,
            {
                "source_id": source.source_id,
                "filename": source.filename,
                "size": source.size,
                "md5": source.md5,
                "url": source.url,
                "transport": source.kind,
                "files": extracted_files,
            },
        )

    return dataset_root


def download_operanet_dataset(
    dataset_root: Path,
    *,
    variant: str = "full",
    modality: str = "uwb",
    representation: str | None = None,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one OPERAnet (variant, modality, representation) stream."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("OPERAnet card is unavailable")
    if modality not in card.modalities:
        raise ValueError(
            f"Unsupported OPERAnet modality {modality!r}. Available: {sorted(card.modalities)}."
        )
    resolved_rep = representation or next(iter(card.modalities[modality].representations))
    sources = resolve_sources(
        card,
        variant=variant,
        modality=modality,
        representation=resolved_rep,
    )
    return acquire_sources(
        sources,
        dataset_root,
        force=force,
        announce_download=announce_download,
    )


__all__ = [
    "acquire_sources",
    "download_operanet_dataset",
]
