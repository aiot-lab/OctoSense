"""Download receipt helpers for dataset storage."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

DATASET_RECEIPT_NAME = "octosense.dataset.json"
DATASET_RECEIPT_SCHEMA_VERSION = 1


@dataclass(frozen=True)
class DatasetDownloadReceipt:
    """Record local download provenance, access policy, and optional source checksums.

    Attributes:
        dataset_id (str): Registered dataset identifier.
        display_name (str | None): Human-readable dataset name.
        resolved_root (str | None): Resolved local dataset storage directory.
        license (dict[str, object]): License declaration copied from the catalog.
        access (dict[str, object]): Dataset access declaration.
        download_policy (dict[str, object]): Download and staging policy.
        selected_part (str | None): Downloaded source-part identifier.
        selected_source_url (str | None): URL selected for this download.
        transport (str | None): Transport or downloader identifier.
        downloaded_at (str | None): Recorded download timestamp.
        downloads_dir (str | None): Directory holding downloaded source files.
        source_root (str | None): Directory holding the unpacked source payload.
        force_download (bool): Whether replacement was explicitly requested.
        note (str | None): Optional user-supplied provenance note.
        checksums (list[dict[str, object]]): Digest records for downloaded files.
        sources (list[dict[str, object]]): Selected source descriptors.
        schema_version (int): Receipt format version.
    """

    dataset_id: str
    display_name: str | None = None
    resolved_root: str | None = None
    license: dict[str, object] = field(default_factory=dict)
    access: dict[str, object] = field(default_factory=dict)
    download_policy: dict[str, object] = field(default_factory=dict)
    selected_part: str | None = None
    selected_source_url: str | None = None
    transport: str | None = None
    downloaded_at: str | None = None
    downloads_dir: str | None = None
    source_root: str | None = None
    force_download: bool = False
    note: str | None = None
    checksums: list[dict[str, object]] = field(default_factory=list)
    sources: list[dict[str, object]] = field(default_factory=list)
    schema_version: int = DATASET_RECEIPT_SCHEMA_VERSION

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> DatasetDownloadReceipt:
        """Normalize serialized receipt fields and copy nested metadata mappings.

        Args:
            payload (dict[str, Any]): Serialized field mapping to reconstruct or persist.
        """
        return cls(
            dataset_id=str(payload["dataset_id"]),
            display_name=(
                str(payload["display_name"]) if payload.get("display_name") is not None else None
            ),
            resolved_root=(
                str(payload["resolved_root"]) if payload.get("resolved_root") is not None else None
            ),
            license=dict(payload.get("license", {})),
            access=dict(payload.get("access", {})),
            download_policy=dict(payload.get("download_policy", {})),
            selected_part=(
                str(payload["selected_part"]) if payload.get("selected_part") is not None else None
            ),
            selected_source_url=(
                str(payload["selected_source_url"])
                if payload.get("selected_source_url") is not None
                else None
            ),
            transport=(str(payload["transport"]) if payload.get("transport") is not None else None),
            downloaded_at=(
                str(payload["downloaded_at"]) if payload.get("downloaded_at") is not None else None
            ),
            downloads_dir=(
                str(payload["downloads_dir"]) if payload.get("downloads_dir") is not None else None
            ),
            source_root=(
                str(payload["source_root"]) if payload.get("source_root") is not None else None
            ),
            force_download=bool(payload.get("force_download", False)),
            note=str(payload["note"]) if payload.get("note") is not None else None,
            checksums=[dict(item) for item in payload.get("checksums", [])],
            sources=[dict(item) for item in payload.get("sources", [])],
            schema_version=int(payload.get("schema_version", DATASET_RECEIPT_SCHEMA_VERSION)),
        )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "display_name": self.display_name,
            "resolved_root": self.resolved_root,
            "license": dict(self.license),
            "access": dict(self.access),
            "download_policy": dict(self.download_policy),
            "selected_part": self.selected_part,
            "selected_source_url": self.selected_source_url,
            "transport": self.transport,
            "downloaded_at": self.downloaded_at,
            "downloads_dir": self.downloads_dir,
            "source_root": self.source_root,
            "force_download": self.force_download,
            "note": self.note,
            "checksums": [dict(item) for item in self.checksums],
            "sources": [dict(item) for item in self.sources],
        }


def receipt_path(dataset_root: str | Path) -> Path:
    """Return the canonical receipt path inside a dataset root without creating it.

    Args:
        dataset_root (str | Path): Explicit dataset root override for artifact construction.
    """
    return Path(dataset_root) / DATASET_RECEIPT_NAME


def load_receipt(dataset_root: str | Path) -> DatasetDownloadReceipt | None:
    """Read a dataset receipt, returning ``None`` only when the receipt file is absent.

    Args:
        dataset_root (str | Path): Explicit dataset root override for artifact construction.

    Raises:
        ValueError: The existing receipt file contains corrupt JSON or an invalid schema.
        OSError: The existing receipt file cannot be read.
    """
    path = receipt_path(dataset_root)
    try:
        raw_text = path.read_text(encoding="utf-8")
    except FileNotFoundError:
        return None
    try:
        payload = json.loads(raw_text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Corrupt dataset receipt JSON at {path}: {exc}") from exc
    if not isinstance(payload, dict):
        raise ValueError(
            f"Invalid dataset receipt schema at {path}: expected JSON object, "
            f"got {type(payload).__name__}"
        )
    try:
        return DatasetDownloadReceipt.from_dict(payload)
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid dataset receipt schema at {path}: {exc}") from exc


def write_dataset_receipt(
    dataset_root: str | Path,
    receipt: DatasetDownloadReceipt | dict[str, Any],
) -> Path:
    """Write or replace the canonical JSON receipt inside an existing dataset directory.

    Args:
        dataset_root (str | Path): Explicit dataset root override for artifact construction.
        receipt (DatasetDownloadReceipt | dict[str, Any]): Download receipt object or equivalent
            mapping to write.
    """
    payload = receipt.to_dict() if isinstance(receipt, DatasetDownloadReceipt) else dict(receipt)
    path = receipt_path(dataset_root)
    path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    return path


__all__ = [
    "DATASET_RECEIPT_NAME",
    "DATASET_RECEIPT_SCHEMA_VERSION",
    "DatasetDownloadReceipt",
    "load_receipt",
    "receipt_path",
    "write_dataset_receipt",
]
