"""Acquire public Kaggle archives over HTTPS."""

from __future__ import annotations

import http.client
import re
import shutil
import stat
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path, PurePosixPath
from urllib.parse import urlsplit

from octosense.datasets.storage._download_transaction import (
    KAGGLE_STAGING_PREFIX,
    download_lock,
    install_overlay,
    recover_overlay,
)


def public_download_url(dataset_url: str) -> str:
    """Return Kaggle's public archive endpoint for a dataset page or owner/slug.

    Args:
        dataset_url (str): Official Kaggle dataset page URL or ``owner/dataset`` slug.

    Returns:
        str: HTTPS archive URL. Access is governed by the dataset's Kaggle settings.

    Raises:
        ValueError: The URL or slug is malformed.
    """
    slug = dataset_url
    if "://" in slug:
        parsed = urlsplit(slug)
        if (
            parsed.scheme != "https"
            or parsed.netloc not in {"www.kaggle.com", "kaggle.com"}
            or parsed.query
            or parsed.fragment
            or not parsed.path.startswith("/datasets/")
        ):
            raise ValueError("Expected an official Kaggle dataset URL or owner/dataset slug.")
        slug = parsed.path.removeprefix("/datasets/").rstrip("/")
    if not re.fullmatch(r"[A-Za-z0-9_-]+/[A-Za-z0-9_-]+", slug):
        raise ValueError("Expected a Kaggle dataset slug in owner/dataset form.")
    return f"https://api.kaggle.com/v1/datasets/download/{slug}"


def _download_archive(url: str, target: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "octosense-datasets/1.0"})
    with urllib.request.urlopen(request, timeout=60) as response, target.open("wb") as output:
        if response.status != 200:
            raise ValueError(f"Kaggle returned an incomplete archive response ({response.status}).")
        prefix = response.read(4)
        if prefix not in {b"PK\x03\x04", b"PK\x05\x06"}:
            raise ValueError(
                "Kaggle returned a page instead of a ZIP archive. Check dataset access."
            )
        output.write(prefix)
        shutil.copyfileobj(response, output, length=1024 * 1024)
        expected = response.headers.get("Content-Length")
        if expected is not None and output.tell() != int(expected):
            raise ValueError("Kaggle archive transfer ended before the declared Content-Length.")


def _extract_archive(archive: Path, staged: Path, destination: Path) -> list[tuple[Path, Path]]:
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        for member in members:
            path = PurePosixPath(member.filename)
            target = destination / member.filename
            if (
                not path.parts
                or path.is_absolute()
                or ".." in path.parts
                or "\\" in member.filename
                or stat.S_ISLNK(member.external_attr >> 16)
                or any(part.startswith(".octosense-") for part in path.parts)
                or path.parts[0] in {"_downloads", "_octosense_cache", "octosense.dataset.json"}
                or not target.resolve().is_relative_to(destination.resolve())
            ):
                raise ValueError(f"Unsafe path in Kaggle archive: {member.filename}")
        bundle.extractall(staged)
    return [
        (source, destination / source.relative_to(staged))
        for source in sorted(staged.rglob("*"))
        if source.is_file()
    ]


def download_from_kaggle(
    dataset: str,
    target: str | Path,
    *,
    force: bool = False,
    unzip: bool = True,
) -> Path:
    """Download a Kaggle ZIP through HTTPS and optionally extract its files.

    Public datasets use anonymous HTTPS access.
    Archives are cached under ``_downloads`` when extracting. A transfer completes
    before the archive is published, and ZIP contents are checked before extraction.

    Args:
        dataset (str): Kaggle dataset slug in ``owner/dataset`` form.
        target (str | Path): Destination directory.
        force (bool): Replace a cached archive by downloading it again.
        unzip (bool): Extract the archive into the destination. Defaults to ``True``.

    Returns:
        pathlib.Path: Destination directory.

    Raises:
        ValueError: Dataset access, transfer, archive validation or extraction fails.
    """
    url = public_download_url(dataset)
    slug = url.split("/download/", 1)[1]
    destination = Path(target).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with download_lock(destination):
        recover_overlay(destination)
        return _download_locked(slug, url, destination, force=force, unzip=unzip)


def _download_locked(slug: str, url: str, destination: Path, *, force: bool, unzip: bool) -> Path:
    cache = destination / "_downloads" if unzip else destination
    cache.mkdir(parents=True, exist_ok=True)
    archive = cache / f"{slug.split('/')[-1]}.zip"
    try:
        with tempfile.TemporaryDirectory(
            prefix=KAGGLE_STAGING_PREFIX, dir=destination
        ) as temporary:
            temporary_root = Path(temporary)
            candidate = archive
            if force or not archive.exists():
                candidate = temporary_root / "download.zip"
                _download_archive(url, candidate)
            if not zipfile.is_zipfile(candidate):
                raise ValueError("Kaggle did not return a complete ZIP archive.")
            files = (
                _extract_archive(candidate, temporary_root / "extracted", destination)
                if unzip
                else []
            )
            if candidate != archive:
                files.append((candidate, archive))
            install_overlay(destination, files)
    except (OSError, urllib.error.URLError, http.client.IncompleteRead, zipfile.BadZipFile) as exc:
        raise ValueError(f"Kaggle archive download failed for {slug}: {exc}") from exc
    return destination


__all__ = ["download_from_kaggle", "public_download_url"]
