"""Dataset-owned split-annotation and partitioning helpers."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def annotate_split_rows(
    rows: Sequence[Mapping[str, object]],
    *,
    split: str,
    split_scheme: str | None = None,
    task: str | None = None,
) -> list[dict[str, object]]:
    """Attach canonical split markers before manifest assembly."""

    annotated: list[dict[str, object]] = []
    for row in rows:
        existing = row.get("partitions")
        partitions = (
            {str(key): value for key, value in existing.items()}
            if isinstance(existing, Mapping)
            else {}
        )
        partitions["split"] = split
        normalized = {
            **dict(row),
            "split": split,
            "assigned_split": split,
            "partitions": partitions,
        }
        if split_scheme not in {None, ""}:
            normalized["split_scheme"] = str(split_scheme)
        if task not in {None, ""}:
            normalized["task"] = str(task)
        annotated.append(normalized)
    return annotated


def stratified_train_val_indices(
    labels: list[int],
    *,
    train_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    """Return deterministic stratified train/val positions."""

    if not 0.0 < float(train_ratio) < 1.0:
        raise ValueError(f"train_ratio must be between 0 and 1, got {train_ratio}")

    grouped_positions: dict[int, list[int]] = {}
    for index, label in enumerate(labels):
        grouped_positions.setdefault(int(label), []).append(index)

    train_indices: list[int] = []
    val_indices: list[int] = []
    rng = np.random.default_rng(int(seed))
    for positions in grouped_positions.values():
        shuffled = list(positions)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            train_indices.extend(shuffled)
            continue
        cutoff = int(round(len(shuffled) * float(train_ratio)))
        cutoff = max(1, min(len(shuffled) - 1, cutoff))
        train_indices.extend(shuffled[:cutoff])
        val_indices.extend(shuffled[cutoff:])

    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices


__all__ = [
    "annotate_split_rows",
    "stratified_train_val_indices",
]
