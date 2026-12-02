"""SignFi source acquisition for dataset cards."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Callable
from pathlib import Path

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage._download_transaction import download_lock
from octosense.datasets.storage.sources.verified import (
    download_verified_file,
    matches_verified_file,
)


def _write_receipt_atomic(receipt_path: Path, payload: dict[str, object]) -> None:
    receipt_path.parent.mkdir(parents=True, exist_ok=True)
    fd, temporary = tempfile.mkstemp(prefix=f".{receipt_path.name}.", dir=receipt_path.parent)
    os.close(fd)
    staging = Path(temporary)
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
    """Download, verify, and idempotently install SignFi MAT files under ``csi/``.

    Each source writes a receipt to ``root/_receipts/<source_id>.json`` so shared
    sources across representations or repeated calls reuse the verified MAT file
    without duplicate transfers.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    csi_root = dataset_root / "csi"
    receipts_root = dataset_root / "_receipts"
    dataset_root.mkdir(parents=True, exist_ok=True)

    with download_lock(dataset_root):
        csi_root.mkdir(parents=True, exist_ok=True)
        receipts_root.mkdir(parents=True, exist_ok=True)

        for source in sources:
            name = source.filename
            if Path(name).name != name or not name.endswith(".mat"):
                raise ValueError("SignFi filename must be a plain MAT filename.")

            target = csi_root / name
            receipt_path = receipts_root / f"{source.source_id}.json"
            source_payload = source.to_download_dict()

            if (
                not force
                and receipt_path.is_file()
                and matches_verified_file(target, source_payload)
            ):
                continue

            announce(f"SignFi {source.source_id}: {name} ({source.size} bytes)")
            download_verified_file(source_payload, target, force=force)
            _write_receipt_atomic(
                receipt_path,
                {
                    "source_id": source.source_id,
                    "filename": source.filename,
                    "size": source.size,
                    **({"sha1": source.sha1} if source.sha1 else {}),
                    "url": source.url,
                    "transport": source.kind,
                },
            )

    return dataset_root


def download_signfi_dataset(
    dataset_root: Path,
    *,
    variant: str = "home",
    representation: str = "downlink_csi",
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one SignFi (variant, representation) pair."""
    card = get_dataset_card("signfi")
    if card is None:
        raise RuntimeError("SignFi card is unavailable")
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
    "download_signfi_dataset",
]
