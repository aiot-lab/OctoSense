"""XRF55 source acquisition for dataset cards."""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage.sources.kaggle import download_from_kaggle

_VOLUME1_SCENES = ("Scene1", "Scene2", "Scene3", "Scene4")
_VOLUME2_SCENES = ("Scene1_part2", "Scene1-part2")


def _source_ready(root: Path, source: SourceFile) -> bool:
    if source.source_id == "volume1":
        for base in (root, root / "volume1", root / "data"):
            if any(
                (base / scene).is_dir() and any((base / scene).rglob("*.npy"))
                for scene in _VOLUME1_SCENES
            ):
                return True
        return False
    if source.source_id == "volume2":
        for base in (root, root / "volume2", root / "data"):
            if any(
                (base / scene).is_dir() and any((base / scene).rglob("*.npy"))
                for scene in _VOLUME2_SCENES
            ):
                return True
        return False
    if source.source_id == "raw":
        for base in (root, root / "raw", root / "data"):
            wifi_dir = base / "WiFi"
            if wifi_dir.is_dir() and any(
                path.is_file() and path.suffix.lower() in {".dat", ".mat"}
                for path in wifi_dir.rglob("*")
            ):
                return True
        return False
    return False


def acquire_sources(
    sources: tuple[SourceFile, ...],
    root: Path,
    *,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Download and idempotently extract XRF55 Kaggle sources into a cache root.

    Each source is tracked by an individual receipt under
    ``root/_receipts/<source_id>.json`` so streams share the same extracted tree
    without duplicate transfers.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    receipts_root = dataset_root / "_receipts"
    dataset_root.mkdir(parents=True, exist_ok=True)
    receipts_root.mkdir(parents=True, exist_ok=True)

    for source in sources:
        if source.kind != "kaggle":
            raise ValueError(
                f"XRF55 source {source.source_id!r} uses unsupported kind {source.kind!r}"
            )
        receipt_path = receipts_root / f"{source.source_id}.json"
        if not force and receipt_path.is_file() and _source_ready(dataset_root, source):
            continue

        announce(f"xrf55 kaggle: {source.source_id} <= {source.url}")
        download_from_kaggle(source.url, dataset_root, force=force, unzip=True)
        if not _source_ready(dataset_root, source):
            raise ValueError(
                f"XRF55 Kaggle archive for {source.source_id!r} did not populate expected files "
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


def download_xrf55_dataset(
    dataset_root: Path,
    *,
    variant: str = "full",
    modality: str = "wifi",
    representation: str = "preprocessed",
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one XRF55 (variant, modality, representation) stream."""
    card = get_dataset_card("xrf55")
    if card is None:
        raise RuntimeError("XRF55 card is unavailable")
    sources = resolve_sources(
        card,
        variant=variant,
        modality=modality,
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
    "download_xrf55_dataset",
]
