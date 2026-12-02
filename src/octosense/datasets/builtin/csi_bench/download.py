"""CSI-Bench source acquisition for dataset cards."""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage._download_transaction import download_lock, recover_overlay
from octosense.datasets.storage.sources.kaggle import download_from_kaggle, public_download_url

from .ingest import DATASET_ID


def _installed_members(root: Path, members: object) -> bool:
    if not isinstance(members, list) or not members:
        return False
    for member in members:
        if not isinstance(member, dict):
            return False
        name, size = member.get("path"), member.get("size")
        if not isinstance(name, str) or type(size) is not int or size < 0:
            return False
        relative = PurePosixPath(name)
        target = root / name
        if (
            not relative.parts
            or relative.is_absolute()
            or ".." in relative.parts
            or "\\" in name
            or not target.resolve().is_relative_to(root)
            or not target.is_file()
            or target.stat().st_size != size
        ):
            return False
    return True


def _archive_members(archive: Path) -> list[dict[str, object]]:
    with zipfile.ZipFile(archive) as bundle:
        return [
            {"path": member.filename, "size": member.file_size}
            for member in bundle.infolist()
            if not member.is_dir()
        ]


def _write_receipt(receipt_path: Path, payload: dict[str, object]) -> None:
    fd, temporary = tempfile.mkstemp(prefix=f".{receipt_path.name}.", dir=receipt_path.parent)
    os.close(fd)
    staging = Path(temporary)
    try:
        staging.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        staging.replace(receipt_path)
    finally:
        staging.unlink(missing_ok=True)


def acquire_sources(
    sources: tuple[SourceFile, ...],
    root: Path,
    *,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Download and idempotently extract CSI-Bench Kaggle sources into a cache root.

    Each source is tracked by an individual receipt under ``root/_receipts/<source_id>.json``
    with each extracted member path and byte size. Complete caches skip transfers;
    missing or truncated members are restored from the cached ZIP when available.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    receipts_root = dataset_root / "_receipts"
    dataset_root.mkdir(parents=True, exist_ok=True)
    receipts_root.mkdir(parents=True, exist_ok=True)

    with download_lock(dataset_root):
        recover_overlay(dataset_root)
        for source in sources:
            if source.kind != "kaggle":
                raise ValueError(
                    f"Unsupported CSI-Bench source kind {source.kind!r} for {source.source_id!r}"
                )
            receipt_path = receipts_root / f"{source.source_id}.json"
            identity = {
                "source_id": source.source_id,
                "filename": source.filename,
                "size": source.size,
                "url": source.url,
                "transport": "kaggle",
            }
            slug = public_download_url(source.url).rsplit("/", 1)[-1]
            archive = dataset_root / "_downloads" / f"{slug}.zip"
            if not force:
                try:
                    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    receipt = {}
                if (
                    isinstance(receipt, dict)
                    and all(receipt.get(key) == value for key, value in identity.items())
                    and _installed_members(dataset_root, receipt.get("members"))
                ):
                    continue
                # Old receipts lack a file inventory; recover it from the cached ZIP.
                if archive.is_file():
                    members = _archive_members(archive)
                    if _installed_members(dataset_root, members):
                        _write_receipt(receipt_path, {**identity, "members": members})
                        continue
            announce(f"csi_bench kaggle: {source.filename} <= {source.url}")
            download_from_kaggle(source.url, dataset_root, force=force, unzip=True)
            members = _archive_members(archive)
            if not _installed_members(dataset_root, members):
                raise ValueError(
                    f"CSI-Bench source {source.source_id!r} has missing or incomplete "
                    "extracted files."
                )
            _write_receipt(receipt_path, {**identity, "members": members})

    return dataset_root


def download_csi_bench_dataset(
    dataset_root: Path,
    *,
    variant: str = "full",
    representation: str = "csi_amp",
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one CSI-Bench (variant, representation) pair."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("CSI-Bench card is unavailable")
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
    "download_csi_bench_dataset",
]
