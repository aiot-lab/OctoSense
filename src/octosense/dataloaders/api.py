"""Canonical public DataLoader builder for OctoSense split views."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import TYPE_CHECKING, Any

import torch
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

from octosense._internal.worker_backend import resolve_num_workers
from octosense.dataloaders.targets import (
    SCALAR_TARGET_KINDS,
    STRUCTURED_TARGET_KINDS,
    collate_scalar_index_batch,
    collate_structured_target_batch,
)

if TYPE_CHECKING:
    from octosense.datasets.views.dataset_view import DatasetView


class _TransformedSplitDataset(Dataset[tuple[torch.Tensor, Any]]):
    """Picklable dataset wrapper applying an OctoSense transform to a split view."""

    def __init__(self, view: Any, transform: Callable[[Any], Any] | None = None) -> None:
        self.view = view
        self.transform = transform
        self._sample_ids_cache: tuple[str, ...] | None = None

    @property
    def sample_ids(self) -> tuple[str, ...] | None:
        metadata_rows = getattr(self.view, "metadata_rows", None)
        if self._sample_ids_cache is None and callable(metadata_rows):
            self._sample_ids_cache = tuple(str(row["sample_id"]) for row in metadata_rows())
        return self._sample_ids_cache

    def __len__(self) -> int:
        return len(self.view)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, Any]:
        signal, target = self.view[idx]
        aligned = self.transform(signal) if self.transform is not None else signal
        tensor = aligned.as_tensor() if hasattr(aligned, "as_tensor") else torch.as_tensor(aligned)
        return tensor.contiguous(), target


def _collate_for_view(view: Any) -> Callable[[list[Any]], Any] | None:
    target_kind = getattr(view, "target_kind", None)
    if target_kind in SCALAR_TARGET_KINDS:
        return collate_scalar_index_batch
    if target_kind in STRUCTURED_TARGET_KINDS:
        return collate_structured_target_batch
    return None


def build(
    splits: Mapping[str, DatasetView],
    *,
    transform: Callable[[Any], Any] | None = None,
    batch_size: int = 32,
    seed: int | None = 41,
    num_workers: int = 0,
    drop_last: bool = False,
) -> dict[str, DataLoader[Any]]:
    """Build loaders for explicit split views, shuffling and optionally dropping tails in train."""
    if not isinstance(splits, Mapping):
        raise TypeError(
            "dataloaders.build(...) expects a mapping of split names to dataset views; "
            "choose a split protocol or specify the members before building loaders."
        )
    if isinstance(batch_size, bool) or not isinstance(batch_size, int) or batch_size <= 0:
        raise ValueError(f"batch_size must be a positive integer, got {batch_size!r}")
    if isinstance(num_workers, bool) or not isinstance(num_workers, int):
        raise ValueError(f"num_workers must be a non-negative integer, got {num_workers!r}")
    if not isinstance(drop_last, bool):
        raise TypeError(f"drop_last must be a bool, got {type(drop_last).__name__} ({drop_last!r})")
    if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
        raise TypeError(f"seed must be an int or None, got {type(seed).__name__} ({seed!r})")
    resolved_workers, _ = resolve_num_workers(num_workers, strict=True)

    loaders: dict[str, DataLoader[Any]] = {}
    for split_name, view in splits.items():
        if not isinstance(split_name, str) or not split_name.strip():
            raise ValueError(f"Split names must be non-empty strings, got {split_name!r}.")
        ds = _TransformedSplitDataset(view, transform)
        is_train = split_name == "train"
        if is_train and drop_last and 0 < len(ds) < batch_size:
            raise ValueError(
                "drop_last=True would yield 0 training batches for split 'train' "
                f"(len={len(ds)} < batch_size={batch_size})."
            )
        sampler_generator = torch.Generator().manual_seed(seed) if seed is not None else None
        worker_generator = torch.Generator().manual_seed(seed + 1) if seed is not None else None
        sampler = (
            RandomSampler(ds, generator=sampler_generator)
            if is_train and len(ds)
            else SequentialSampler(ds)
        )
        loaders[split_name] = DataLoader(
            ds,
            batch_size=batch_size,
            sampler=sampler,
            num_workers=resolved_workers,
            collate_fn=_collate_for_view(view),
            persistent_workers=resolved_workers > 0,
            generator=worker_generator,
            drop_last=(is_train and drop_last),
        )
    return loaders


__all__ = ["build"]
