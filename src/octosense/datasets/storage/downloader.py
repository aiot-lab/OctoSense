"""Dataset download helpers and CLI."""

from __future__ import annotations

import argparse
import importlib
import os
from pathlib import Path
from typing import Any

from octosense.datasets.base import resolve_dataset_root
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage._download_transaction import (
    download_lock,
)
from octosense.datasets.storage.receipts import (
    DATASET_RECEIPT_NAME as DATASET_RECEIPT_NAME,
)
from octosense.datasets.storage.receipts import (
    load_receipt,
    receipt_path,
)


def _announce_download(message: str) -> None:
    print(message, flush=True)


def _receipt_path(dataset_root: Path) -> Path:
    return receipt_path(dataset_root)


def _load_dataset_receipt(dataset_root: Path) -> dict[str, Any] | None:
    receipt = load_receipt(dataset_root)
    if receipt is None:
        return None
    return receipt.to_dict()


def _format_download_blocker(card: Any) -> str:
    reasons: list[str] = []
    if card.access.kind == "application_required":
        reasons.append(
            f"Dataset '{card.dataset_id}' requires an application-approved download flow."
        )
    elif card.access.kind == "manual_only":
        reasons.append(f"Dataset '{card.dataset_id}' must be prepared manually.")
    elif card.access.kind != "public_download":
        reasons.append(
            f"Dataset '{card.dataset_id}' declares unsupported access kind {card.access.kind!r}."
        )

    if not card.download.allow_automated_download:
        reasons.append(
            "OctoSense download policy for this dataset does not allow automated downloads."
        )

    if card.access.application_url:
        reasons.append(f"Apply via: {card.access.application_url}")
    elif card.access.public_urls:
        reasons.append(f"Public entry points: {', '.join(card.access.public_urls)}")

    for note in (card.access.note, card.download.note):
        normalized = str(note).strip()
        if normalized:
            reasons.append(normalized)

    return " ".join(dict.fromkeys(reasons))


def download_dataset(
    dataset_id: str,
    *,
    root: str | Path | None = None,
    force: bool = False,
    part: str | None = None,
) -> Path:
    """Download one dataset into its configured OctoSense storage root."""
    card = get_dataset_card(dataset_id)
    if card.access.kind != "public_download":
        raise ValueError(_format_download_blocker(card))
    if part is None and len(card.variants) > 1:
        choices = ", ".join(sorted(card.variants))
        raise ValueError(
            f"Dataset '{dataset_id}' requires an explicit part; choose --part: {choices}"
        )
    selected_variant = part or card.default.variant
    if selected_variant not in card.variants:
        raise ValueError(
            f"Unsupported part/variant {selected_variant!r} for dataset '{dataset_id}'. "
            f"Supported variants: {sorted(card.variants)}"
        )
    seen_ids: set[str] = set()
    sources = []
    for source_ids in card.variants[selected_variant].sources.values():
        for sid in source_ids:
            if sid not in seen_ids:
                seen_ids.add(sid)
                sources.append(card.sources[sid])
    if not sources:
        raise ValueError(_format_download_blocker(card))
    dataset_root = resolve_dataset_root(dataset_id, override=root)
    dataset_root.mkdir(parents=True, exist_ok=True)
    download_mod = importlib.import_module(f"octosense.datasets.builtin.{dataset_id}.download")
    with download_lock(dataset_root):
        acquired = download_mod.acquire_sources(
            tuple(sources),
            dataset_root,
            force=force,
            announce_download=_announce_download,
        )
        if not isinstance(acquired, Path):
            raise TypeError("Dataset acquisition must return its local Path")
        return acquired


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Download a OctoSense dataset into its storage root"
    )
    parser.add_argument(
        "dataset_id",
        help="Canonical dataset id declared by octosense.datasets builtin sidecars",
    )
    parser.add_argument("--root", default=None, help="Override target dataset root")
    parser.add_argument(
        "--part",
        default=None,
        help="Optional dataset-specific download part such as 'full' or 'sample'",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if files already exist",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """Parse download CLI arguments, prepare the requested source, and return exit status zero.

    Args:
        argv (list[str] | None): Command-line arguments, or ``None`` to read the process arguments.
    """
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    path = download_dataset(
        args.dataset_id,
        root=args.root,
        force=args.force,
        part=args.part,
    )
    print(os.fspath(path))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
