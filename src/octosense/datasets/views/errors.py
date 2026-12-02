"""Exceptions that describe DatasetView split availability."""

from __future__ import annotations


class SplitNotFoundError(KeyError, ValueError):
    """Raised only when a requested split has no assignment in a DatasetView."""

    def __str__(self) -> str:
        return ValueError.__str__(self)
