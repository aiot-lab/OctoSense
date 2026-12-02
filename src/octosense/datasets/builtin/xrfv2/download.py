"""XRF V2 source acquisition for dataset cards."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage.sources.kaggle import download_from_kaggle


def _source_ready(root: Path) -> bool:
    candidates = (
        root,
        root / "XRFV2_processed" / "WWADL",
        root / "WWADL_open",
        root / "WWADL",
    )
    return any(
        (candidate / "wifi").is_dir() and any((candidate / "wifi").glob("*.h5"))
        for candidate in candidates
    )


def acquire_sources(
    sources: tuple[SourceFile, ...],
    root: Path,
    *,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Download and idempotently extract XRF V2 Kaggle sources into a cache root.

    Each source is tracked by an individual receipt under
    ``root/_receipts/<source_id>.json``.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    receipts_root = dataset_root / "_receipts"
    dataset_root.mkdir(parents=True, exist_ok=True)
    receipts_root.mkdir(parents=True, exist_ok=True)

    for source in sources:
        if source.kind != "kaggle":
            raise ValueError(
                f"XRF V2 source {source.source_id!r} uses unsupported kind {source.kind!r}"
            )
        receipt_path = receipts_root / f"{source.source_id}.json"
        if not force and receipt_path.is_file() and _source_ready(dataset_root):
            continue

        announce(f"xrfv2 kaggle: {source.source_id} <= {source.url}")
        download_from_kaggle(source.url, dataset_root, force=force, unzip=True)
        if not _source_ready(dataset_root):
            raise ValueError(
                f"XRF V2 Kaggle archive for {source.source_id!r} did not contain wifi/*.h5 "
                f"under {dataset_root}"
            )

        receipt_path.write_text(
            json.dumps(
                {
                    "source_id": source.source_id,
                    "filename": source.filename,
                    "size": source.size,
                    "url": source.url,
                    "transport": "kaggle",
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return dataset_root


def download_xrfv2_dataset(
    dataset_root: Path,
    *,
    variant: str = "full",
    representation: str = "csi_amp",
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one XRF V2 (variant, representation) stream."""
    card = get_dataset_card("xrfv2")
    if card is None:
        raise RuntimeError("XRF V2 card is unavailable")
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
    "download_xrfv2_dataset",
]
