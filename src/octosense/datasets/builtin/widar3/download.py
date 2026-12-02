"""Widar3 source acquisition for dataset cards."""

from __future__ import annotations

import json
import os
import shutil
import stat
import subprocess
import zipfile
from collections.abc import Callable, Mapping
from pathlib import Path, PurePosixPath
from typing import Any
from urllib.parse import urlparse

from octosense.datasets.card import SourceFile, resolve_sources
from octosense.datasets.catalog import get_dataset_card
from octosense.datasets.storage.sources.verified import download_verified_file

_FTP_USERNAME_ENV = "OCTOSENSE_WIDAR3_FTP_USERNAME"
_FTP_PASSWORD_ENV = "OCTOSENSE_WIDAR3_FTP_PASSWORD"


def _resolve_source_url(source_payload: Mapping[str, Any]) -> str:
    url = str(source_payload.get("url") or "").strip()
    if not url:
        raise ValueError(f"Widar3 download source is missing url: {source_payload!r}")
    return url


def _resolve_credential(env_name: str, label: str) -> str:
    env_value = os.environ.get(env_name)
    if env_value is not None and env_value.strip():
        return env_value.strip()
    raise ValueError(f"Widar3 FTP source is missing {label} (env: {env_name}).")


def _download_ftp_archive(
    url: str,
    *,
    downloads_root: Path,
    force: bool,
    announce_download: Callable[[str], None],
) -> Path:
    filename = Path(urlparse(url).path).name
    if not filename:
        raise ValueError(f"Widar3 FTP source URL does not point to a file: {url}")
    target = downloads_root / filename
    if target.exists() and not force:
        return target
    if force and target.exists():
        target.unlink()

    username = _resolve_credential(_FTP_USERNAME_ENV, "username")
    password = _resolve_credential(_FTP_PASSWORD_ENV, "password")
    curl_bin = shutil.which("curl")
    if curl_bin is None:
        raise ValueError("Widar3 FTP download requires curl to be installed.")
    command = [
        curl_bin,
        "--fail",
        "--location",
        "--disable-epsv",
        "--connect-timeout",
        "30",
        "--retry",
        "3",
        "--retry-delay",
        "2",
        "--continue-at",
        "-",
        "--user",
        f"{username}:{password}",
        "--output",
        os.fspath(target),
        url,
    ]
    announce_download(f"widar3 ftp: {filename} <= {url}")
    try:
        subprocess.run(command, check=True)
    except subprocess.CalledProcessError as exc:
        raise ValueError(f"Widar3 FTP download failed for {url}") from exc
    return target


def _extract_archive(archive_path: Path, *, dataset_root: Path, date: str) -> None:
    destination = dataset_root / "CSI" / date
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in member.filename
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError("Widar3 archive contains an unsafe member path.")
            parts = path.parts
            if date in parts:
                parts = parts[parts.index(date) + 1 :]
            if not parts:
                continue
            target = destination.joinpath(*parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    if not any(destination.rglob("*.dat")):
        raise ValueError(f"Widar3 archive did not contain DAT recordings for {date}.")


def _extract_bvp_archive(archive_path: Path, *, dataset_root: Path) -> None:
    """Preserve the author's BVP hierarchy while rejecting unsafe ZIP members."""
    destination = dataset_root / "BVP"
    with zipfile.ZipFile(archive_path) as archive:
        for member in archive.infolist():
            path = PurePosixPath(member.filename)
            if (
                path.is_absolute()
                or ".." in path.parts
                or "\\" in member.filename
                or stat.S_ISLNK(member.external_attr >> 16)
            ):
                raise ValueError("Widar3 archive contains an unsafe member path.")
            parts = path.parts[1:] if path.parts and path.parts[0] == "BVP" else path.parts
            if not parts:
                continue
            target = destination.joinpath(*parts)
            if member.is_dir():
                target.mkdir(parents=True, exist_ok=True)
            else:
                target.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(member) as source, target.open("wb") as output:
                    shutil.copyfileobj(source, output)
    if not any(destination.rglob("*.mat")):
        raise ValueError("Official BVP archive did not contain MAT recordings.")


def _ftp_url_for(source: SourceFile) -> str | None:
    fallback = source.extra.get("ftp_fallback")
    if isinstance(fallback, str) and fallback.strip():
        return fallback.strip()
    if isinstance(fallback, Mapping):
        url = str(fallback.get("url") or "").strip()
        return url or None
    return None


def _download_source_archive(
    source: SourceFile,
    *,
    downloads_root: Path,
    force: bool,
    announce_download: Callable[[str], None],
) -> tuple[Path, str, str]:
    """Download one SourceFile over verified HTTPS, with explicit FTP mode and fallback."""
    transport = os.environ.get("OCTOSENSE_WIDAR3_TRANSPORT", "https").strip().lower()
    if transport not in {"https", "ftp"}:
        raise ValueError("OCTOSENSE_WIDAR3_TRANSPORT must be https or ftp.")

    ftp_url = _ftp_url_for(source)
    if source.kind == "http_archive" and transport != "ftp":
        name = source.filename
        if Path(name).name != name:
            raise ValueError("Widar3 download filename must be a plain filename.")
        announce_download(f"widar3 https: {name} <= {source.url}")
        try:
            archive = download_verified_file(
                source.to_download_dict(),
                downloads_root / name,
                force=force,
            )
            return archive, source.url, "http_archive"
        except OSError:
            if not ftp_url:
                raise
            announce_download(f"HTTPS failed for {name}; trying the publisher's FTP archive.")

    if not ftp_url:
        raise ValueError(f"Widar3 source {source.source_id!r} has no FTP fallback URL.")
    archive = _download_ftp_archive(
        ftp_url,
        downloads_root=downloads_root,
        force=force,
        announce_download=announce_download,
    )
    return archive, ftp_url, "ftp_archive"


def _source_ready(root: Path, source: SourceFile) -> bool:
    if source.source_id == "bvp" or source.filename.upper() == "BVP.ZIP":
        return (root / "BVP").is_dir() and any((root / "BVP").rglob("*.mat"))
    date = str(source.extra.get("date") or "").strip()
    if not date:
        return False
    return (root / "CSI" / date).is_dir() and any((root / "CSI" / date).rglob("*.dat"))


def acquire_sources(
    sources: tuple[SourceFile, ...],
    root: Path,
    *,
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Download, verify, and idempotently extract Widar3 sources into a cache root.

    Each source is tracked by an individual receipt under ``root/_receipts/<source_id>.json``
    so multiple variants share the same extracted tree without duplicate transfers.
    """
    announce = announce_download or (lambda _msg: None)
    dataset_root = Path(root).expanduser().resolve()
    downloads_root = dataset_root / "_downloads"
    receipts_root = dataset_root / "_receipts"
    downloads_root.mkdir(parents=True, exist_ok=True)
    receipts_root.mkdir(parents=True, exist_ok=True)

    completed_ftp_dates: set[str] = set()
    for source in sources:
        receipt_path = receipts_root / f"{source.source_id}.json"
        if not force and receipt_path.is_file() and _source_ready(dataset_root, source):
            continue

        is_bvp = source.source_id == "bvp" or source.filename.upper() == "BVP.ZIP"
        date = "" if is_bvp else str(source.extra.get("date") or "").strip()
        if not is_bvp and not date:
            raise ValueError(f"Widar3 CSI source {source.source_id!r} is missing 'date'")

        if not is_bvp and date in completed_ftp_dates:
            receipt_path.write_text(
                json.dumps(
                    {
                        "source_id": source.source_id,
                        "filename": source.filename,
                        "size": source.size,
                        "transport": "ftp_archive",
                        "date": date,
                    },
                    indent=2,
                )
                + "\n",
                encoding="utf-8",
            )
            continue

        archive_path, source_url, transport = _download_source_archive(
            source,
            downloads_root=downloads_root,
            force=force,
            announce_download=announce,
        )
        if is_bvp:
            _extract_bvp_archive(archive_path, dataset_root=dataset_root)
        else:
            _extract_archive(archive_path, dataset_root=dataset_root, date=date)
            if transport == "ftp_archive":
                completed_ftp_dates.add(date)

        receipt_path.write_text(
            json.dumps(
                {
                    "source_id": source.source_id,
                    "filename": source.filename,
                    "size": source.size,
                    "url": source_url,
                    "transport": transport,
                    **({"date": date} if date else {}),
                },
                indent=2,
            )
            + "\n",
            encoding="utf-8",
        )

    return dataset_root


def download_widar3_dataset(
    dataset_root: Path,
    *,
    variant: str = "full",
    representation: str = "raw_csi",
    force: bool = False,
    announce_download: Callable[[str], None] | None = None,
) -> Path:
    """Acquire sources for one Widar3 (variant, representation) pair."""
    card = get_dataset_card("widar3")
    if card is None:
        raise RuntimeError("Widar3 card is unavailable")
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
    "download_widar3_dataset",
]
