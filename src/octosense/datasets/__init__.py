"""Canonical public surface for ``octosense.datasets``.

``datasets.load(...)`` and ``datasets.from_tensor(...)`` both materialize a
metadata-first ``DatasetView``. Availability and split audits live under
``octosense.datasets.audit``.
"""

from octosense.datasets import audit
from octosense.datasets.api import download, from_tensor, load, save
from octosense.datasets.view_spec import load_spec
from octosense.datasets.views.dataset_view import DatasetView
from octosense.datasets.views.errors import SplitNotFoundError

__all__ = [
    "DatasetView",
    "SplitNotFoundError",
    "audit",
    "download",
    "from_tensor",
    "load",
    "load_spec",
    "save",
]
