"""HTTP storage source helper."""

from __future__ import annotations

import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse


def resolve_http_download_size(url: str, response: object) -> int | None:
    """Read Content-Length or a local file URL size, returning ``None`` when unavailable.

    Args:
        url (str): Source URL to read.
        response (object): Opened response whose headers may declare the total byte count.
    """
    headers = getattr(response, "headers", {})
    get_header = getattr(headers, "get", None)
    if callable(get_header):
        raw_length = get_header("Content-Length")
        if raw_length:
            try:
                return int(raw_length)
            except ValueError:
                pass

    parsed = urllib.request.url2pathname(urlparse(url).path) if url.startswith("file:") else None
    if parsed:
        try:
            return Path(parsed).stat().st_size
        except OSError:
            return None
    return None


def download_from_http(
    url: str,
    target: str | Path,
    *,
    user_agent: str = "octosense-datasets/1.0",
    chunk_size: int = 1024 * 1024,
    progress_callback: Callable[[int, int | None], None] | None = None,
) -> Path:
    """Stream a URL into a destination file, replacing any existing file.

    The destination parent directory must already exist. Each nonempty chunk
    invokes ``progress_callback(downloaded_bytes, total_bytes)`` when supplied;
    ``total_bytes`` can be ``None``. Failures may leave a partial destination file.

    Args:
        url (str): Source URL to read.
        target (str | Path): Destination file or directory used by the selected transport.
        user_agent (str): HTTP User-Agent header sent with the request.
        chunk_size (int): Maximum number of bytes read per iteration.
        progress_callback (Callable[[int, int | None], None] | None): Callback receiving downloaded
            bytes and the optional total byte count.

    Returns:
        pathlib.Path: Destination path.
    """
    destination = Path(target)
    request = urllib.request.Request(url, headers={"User-Agent": user_agent})
    with urllib.request.urlopen(request) as response, destination.open("wb") as handle:
        total_bytes = resolve_http_download_size(url, response)
        downloaded_bytes = 0
        while True:
            chunk = response.read(chunk_size)
            if not chunk:
                break
            handle.write(chunk)
            downloaded_bytes += len(chunk)
            if progress_callback is not None:
                progress_callback(downloaded_bytes, total_bytes)
    return destination


__all__ = ["download_from_http", "resolve_http_download_size"]
