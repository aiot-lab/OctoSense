"""Canonical model surface centered on ``models.load(...)`` and ``models.defer(...)``."""

from octosense.models.api import defer, load
from octosense.models.handles import ModelHandle

__all__ = ["ModelHandle", "defer", "load"]
