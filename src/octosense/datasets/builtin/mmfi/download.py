"""MM-Fi source acquisition for dataset cards."""

from __future__ import annotations

import json
import os
import stat
import tempfile
import zipfile
from collections.abc import Callable
from pathlib import Path, PurePosixPath

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage._download_transaction import download_lock
from octosense.datasets.storage.sources.verified import download_verified_file


def _environment_for(source: SourceFile) -> str:
    environment = str(source.extra.get("environment") or Path(source.filename).stem).strip().upper()
    if not environment or not environment.startswith("E") or not environment[1:].isdigit():
        raise ValueError(
            f"MM-Fi source {source.source_id!r} must declare an environment such as 'E01'; "
            f"got {environment!r}."
        )
    return environment


def _extract_environment(
    archive_path: Path,
    dataset_root: Path,
    environment: str,
) -> list[tuple[str, int]]:
    """Validate every member and extract only the declared MM-Fi environment."""
    resolved_root = Path(dataset_root).expanduser().resolve()
    env_dir = environment.upper()
    files: list[tuple[str, int]] = []
    with zipfile.ZipFile(archive_path) as archive:
        members = archive.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            if (
                not path.parts
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in member.filename
                or path.parts[0] != env_dir
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError("MM-Fi archive contains an unsafe or unexpected environment path.")
        if not any(not member.is_dir() for member in members):
            raise ValueError("MM-Fi environment archive contains no files.")
        with tempfile.TemporaryDirectory(prefix=".mmfi-extract-", dir=resolved_root) as staging:
            archive.extractall(staging)
            for member in members:
                if member.is_dir():
                    continue
                relative = Path(member.filename)
                target = resolved_root / relative
                current = target
                while True:
                    if current.is_symlink():
                        raise ValueError("MM-Fi extraction destination contains a symbolic link.")
                    if current == resolved_root or current.parent == current:
                        break
                    current = current.parent
                target.parent.mkdir(parents=True, exist_ok=True)
                os.replace(Path(staging) / relative, target)
                files.append((relative.as_posix(), member.file_size))
    return files


def _receipt_ready(dataset_root: Path, receipt_path: Path, environment: str) -> bool:
    """Verify that a per-source receipt and all its extracted files are intact."""
    if not receipt_path.is_file():
        return False
    env_dir = environment.upper()
    try:
        payload = json.loads(receipt_path.read_text(encoding="utf-8"))
        files = payload.get("files")
        if not isinstance(files, list) or not files:
            return False
        for entry in files:
            if not isinstance(entry, list) or len(entry) != 2:
                return False
            name, size = entry
            if not isinstance(name, str) or type(size) is not int:
                return False
            rel_path = Path(name)
            if (
                rel_path.is_absolute()
                or ".." in rel_path.parts
                or not rel_path.parts
                or rel_path.parts[0] != env_dir
            ):
                return False
            extracted = dataset_root / rel_path
            if not extracted.is_file() or extracted.stat().st_size != size:
                return False
        return True
    except (OSError, ValueError, TypeError):
        return False


def acquire_sources(
    sources: tuple[SourceFile, ...],
    root: Path,
    *,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Download, verify, and idempotently extract MM-Fi environment archives.

    Each archive writes a per-source receipt under ``root/_receipts/<source_id>.json``
    so Wi-Fi and mmWave loads share the same extracted tree without duplicate transfers.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    dataset_root.mkdir(parents=True, exist_ok=True)

    with download_lock(dataset_root):
        downloads_root = dataset_root / "_downloads"
        receipts_root = dataset_root / "_receipts"
        downloads_root.mkdir(parents=True, exist_ok=True)
        receipts_root.mkdir(parents=True, exist_ok=True)

        for source in sources:
            if source.kind != "http_archive":
                raise ValueError(
                    f"MM-Fi source {source.source_id!r} requires kind='http_archive', "
                    f"got {source.kind!r}."
                )
            filename = source.filename
            if Path(filename).name != filename or not filename.lower().endswith(".zip"):
                raise ValueError("MM-Fi archive filename must be a plain ZIP filename.")
            environment = _environment_for(source)
            receipt_path = receipts_root / f"{source.source_id}.json"
            if not force and _receipt_ready(dataset_root, receipt_path, environment):
                continue

            archive_path = downloads_root / filename
            announce(f"mmfi https: {filename} <= {source.url}")
            try:
                download_verified_file(
                    source.to_download_dict(),
                    archive_path,
                    force=force,
                )
            except ValueError as error:
                raise ValueError(
                    f"MM-Fi {filename} could not be verified as the official ZIP. "
                    "Google Drive may return an HTML quota or access page instead of data. "
                    "Retry the same load call later; completed environment archives are reused. "
                    "Alternatively use the publisher's release links at "
                    "https://github.com/ybhbingo/MMFi_dataset and pass path= to the "
                    "extracted dataset root. No unverified archive was installed."
                ) from error

            extracted_files = _extract_environment(archive_path, dataset_root, environment)
            receipt_payload = {
                "source_id": source.source_id,
                "filename": filename,
                "size": source.size,
                "url": source.url,
                "transport": "http_archive",
                "environment": environment,
                "files": [[name, size] for name, size in extracted_files],
            }
            temporary = receipt_path.with_suffix(".tmp")
            temporary.write_text(json.dumps(receipt_payload, indent=2) + "\n", encoding="utf-8")
            temporary.replace(receipt_path)

    return dataset_root


def download_mmfi_dataset(
    dataset_root: Path,
    *,
    variant: str = "full",
    modality: str = "wifi",
    representation: str | None = None,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one MM-Fi (variant, modality, representation) selection."""
    card = get_dataset_card("mmfi")
    if card is None:
        raise RuntimeError("MM-Fi card is unavailable")
    mod_spec = card.modalities.get(modality)
    if mod_spec is None:
        raise ValueError(
            f"Unsupported MM-Fi modality {modality!r}; available: {sorted(card.modalities)}"
        )
    resolved_rep = representation or next(iter(mod_spec.representations))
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
    "download_mmfi_dataset",
]
