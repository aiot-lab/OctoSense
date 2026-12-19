"""Runtime import guard preventing without_octosense arms from importing octosense.

Uses only the Python standard library so it can be imported as the first line
of every ``without_octosense.py`` entrypoint without pulling in any third-party
or OctoSense modules.
"""

from __future__ import annotations

import importlib.abc
import os
import sys
from typing import Sequence

_ERROR_MESSAGE = "without_octosense arm must not import octosense"


class _OctoSenseImportBlocker(importlib.abc.MetaPathFinder):
    """Meta-path finder that unconditionally blocks ``octosense`` imports."""

    def find_spec(
        self,
        fullname: str,
        path: Sequence[str] | None = None,
        target: object | None = None,
    ):
        if fullname == "octosense" or fullname.startswith("octosense."):
            raise ImportError(_ERROR_MESSAGE)
        return None


_FINDER = _OctoSenseImportBlocker()


def install() -> None:
    """Block any subsequent ``import octosense`` or ``import octosense.*``."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if _FINDER not in sys.meta_path:
        sys.meta_path.insert(0, _FINDER)


def uninstall() -> None:
    """Remove the ``octosense`` import guard if installed."""
    while _FINDER in sys.meta_path:
        sys.meta_path.remove(_FINDER)


__all__ = ["install", "uninstall"]
