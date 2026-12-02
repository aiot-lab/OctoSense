"""OctoNet source acquisition for dataset cards."""

from __future__ import annotations

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card

from .ingest import full_release, tutorial
from .ingest.release_index import ManifestEntry

LAZY_VARIANTS: tuple[str, ...] = ("full",)


def _manifest_entries_for_source(source: SourceFile) -> list[ManifestEntry]:
    if source.kind != "huggingface_files":
        raise ValueError(
            f"Unsupported OctoNet source kind {source.kind!r} for {source.source_id!r}; "
            "expected 'huggingface_files'."
        )
    filename = source.filename
    if filename.endswith("tutorial_manifest.json"):
        payload = tutorial.tutorial_manifest()
        return list(payload["files"])
    if filename.endswith("full_manifest.json.gz"):
        payload = full_release.full_manifest()
        sensor = source.extra.get("sensor")
        if sensor is not None:
            entries, _, _ = full_release.sensor_entries(payload, str(sensor))
            return entries
        return sorted(
            (entry for entry in payload["files"] if entry.get("size_bytes", 0) > 0),
            key=lambda entry: entry["path"],
        )
    raise ValueError(
        f"OctoNet source {source.source_id!r} references unsupported manifest {filename!r}."
    )


def _source_ready(dataset_root: Path, entries: list[ManifestEntry]) -> bool:
    for entry in entries:
        target = dataset_root / entry["path"]
        if not target.is_file():
            return False
    for entry in entries:
        tutorial._verify_file(dataset_root / entry["path"], entry)
    return True


def acquire_sources(
    sources: tuple[SourceFile, ...],
    root: Path,
    *,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Download, verify, and idempotently cache OctoNet Hugging Face sources.

    Each source writes a receipt under ``root/_receipts/<source_id>.json`` so
    repeated calls reuse verified local files without duplicate transfers.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    receipts_root = dataset_root / "_receipts"
    dataset_root.mkdir(parents=True, exist_ok=True)
    receipts_root.mkdir(parents=True, exist_ok=True)

    for source in sources:
        entries = _manifest_entries_for_source(source)
        receipt_path = receipts_root / f"{source.source_id}.json"
        if not force and receipt_path.is_file() and _source_ready(dataset_root, entries):
            continue

        announce(
            f"octonet huggingface_files: {source.source_id} ({len(entries)} files) <= {source.url}"
        )
        with ThreadPoolExecutor(max_workers=4) as pool:
            list(
                pool.map(
                    lambda entry: tutorial._download_file(dataset_root, entry, force=force),
                    entries,
                )
            )

        receipt_payload: dict[str, object] = {
            "source_id": source.source_id,
            "filename": source.filename,
            "size": source.size,
            "url": source.url,
            "transport": "huggingface_files",
            "file_count": len(entries),
        }
        for key in ("repository", "revision", "sensor"):
            if source.extra.get(key) is not None:
                receipt_payload[key] = source.extra[key]
        receipt_path.write_text(json.dumps(receipt_payload, indent=2) + "\n", encoding="utf-8")

    return dataset_root


def download_octonet_dataset(
    dataset_root: Path,
    *,
    variant: str = "tutorial",
    modality: str = "mmwave",
    sensor: str | None = "fmcw",
    representation: str = "point_cloud",
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one OctoNet (variant, modality, [sensor,] representation) stream."""
    card = get_dataset_card("octonet")
    if card is None:
        raise RuntimeError("OctoNet card is unavailable")
    sources = resolve_sources(
        card,
        variant=variant,
        modality=modality,
        representation=representation,
        sensor=sensor,
    )
    return acquire_sources(
        sources,
        dataset_root,
        force=force,
        announce_download=announce_download,
    )


__all__ = [
    "LAZY_VARIANTS",
    "acquire_sources",
    "download_octonet_dataset",
]
