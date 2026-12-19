"""Prepare random-access HuPR frames from local or sequentially staged captures."""

from __future__ import annotations

import shutil
import tempfile
from collections import defaultdict
from collections.abc import Callable, Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch

from octosense.datasets.views.dataset_view import DatasetView, copy_dataset_metadata
from octosense.io.tensor import RadioTensor

from .ingest import HuPRRadarMapPoseDataset


class _CachedFrames:
    """A private, session-local frame cache that workers reopen by path."""

    def __init__(self, values, targets, rows, template):
        self.path = Path(values.filename)
        self.values = values
        self.targets = targets
        self.rows = rows
        self.schema = template.axis_schema
        self.metadata = template.metadata.copy()

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        if self.values is None:
            raise RuntimeError("HuPR frame cache was closed. Prepare the view again before use.")
        metadata = self.metadata.copy()
        metadata.extra.update(self.rows[index])
        signal = RadioTensor(
            torch.from_numpy(np.array(self.values[index], copy=True)),
            axis_schema=self.schema,
            metadata=metadata,
        )
        return signal, {name: value.clone() for name, value in self.targets[index].items()}

    def __getstate__(self):
        if self.values is None:
            raise RuntimeError("Cannot serialize a closed HuPR frame cache")
        return {**self.__dict__, "values": None}

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.values = np.load(self.path, mmap_mode="r", allow_pickle=False)

    def close(self):
        if self.values is not None:
            self.values._mmap.close()
            self.values = None


def cache_radar_maps(
    view: DatasetView,
    directory: str | Path,
    *,
    captures: Iterable[tuple[int, Path]] | None = None,
    transform: Callable[[RadioTensor], RadioTensor] | None = None,
    source_archive: str | Path | None = None,
    progress: Callable[[int, int, int], None] | None = None,
) -> DatasetView:
    """Decode each selected HuPR capture once and store frames in view order.

    Pass a local `radar_map` view from datasets.load. For compressed sources use
    options={"index_captures": ids} to bind the annotations, select the desired
    frames, then supply (capture ID, file path) pairs in any order. Each file
    only needs to exist until the iterator advances. The caller owns the cache
    directory and must retain it until all readers have finished.

    Without a transform, the returned view contains original complex radar maps.
    Only precompute deterministic, fixed-layout transforms with common coordinate
    metadata. Leave stochastic transforms in the DataLoader. Progress receives
    the capture ID and completed/total frame counts.
    """
    reader = view.dataset
    if not isinstance(reader, HuPRRadarMapPoseDataset) or not len(view):
        raise ValueError("Expected a nonempty local HuPR radar_map view")
    rows = view.metadata_rows(naming="source")
    by_capture: dict[int, list[tuple[int, int]]] = defaultdict(list)
    for position, index in enumerate(view.indices):
        record = reader.records[index]
        by_capture[record["scene_id"]].append((position, index))
    if captures is None:
        if source_archive is not None:
            raise ValueError("source_archive requires staged captures")
        captures = (
            (capture, reader.records[positions[0][1]]["pkl_path"])
            for capture, positions in tuple(by_capture.items())
        )
    root = Path(directory)
    root.mkdir(parents=True, exist_ok=True)
    targets: list[Any] = [None] * len(view)
    values = path = template = None
    done = 0
    try:
        for capture, file in captures:
            positions = by_capture.pop(capture, None)
            if not positions:
                raise ValueError(f"Duplicate or unexpected HuPR capture {capture}")
            file = Path(file)
            if file.name != f"single_{capture}.pkl":
                raise ValueError(f"HuPR capture {capture} does not match the map file {file.name}")
            payload = reader._read_capture(file)
            for position, index in positions:
                signal, targets[position] = reader._frame(index, payload)
                if source_archive is not None:
                    member = f"radar_maps/{file.name}"
                    rows[position].update(
                        radar_map_path=member,
                        source_archive=str(source_archive),
                        archive_member_suffix=member,
                    )
                    signal.metadata.extra.update(rows[position])
                if transform is not None:
                    signal = transform(signal)
                data = signal.as_tensor().detach().cpu().numpy()
                if values is None:
                    needed = len(view) * data.nbytes
                    if shutil.disk_usage(root).free < needed + 1024**3:
                        raise OSError(
                            f"HuPR frame cache needs {needed / 1024**3:.2f} GiB "
                            "plus 1 GiB staging reserve"
                        )
                    with tempfile.NamedTemporaryFile(dir=root, suffix=".npy", delete=False) as f:
                        path = Path(f.name)
                    values = np.lib.format.open_memmap(
                        path, mode="w+", dtype=data.dtype, shape=(len(view), *data.shape)
                    )
                    template = signal
                if (
                    data.shape != values.shape[1:]
                    or data.dtype != values.dtype
                    or signal.axis_schema.axes != template.axis_schema.axes
                ):
                    raise ValueError(
                        "HuPR frame cache requires a fixed shape, dtype and axis order"
                    )
                values[position] = data
                done += 1
            del payload
            if progress is not None:
                progress(capture, done, len(view))
        if by_capture or values is None:
            raise FileNotFoundError(f"Missing HuPR radar maps: {sorted(by_capture)}")
        values.flush()
        dataset = _CachedFrames(values, targets, rows, template)
        return DatasetView(
            dataset,
            range(len(view)),
            dataset_id=view.dataset_id,
            variant=view.variant,
            split=view.split_name,
            task_id=view.task_id,
            target_schema=view.get_target_schema(),
            target_field_bridge=view.get_execution_target_bridge(),
            dataset_metadata=copy_dataset_metadata(view, sample_count=len(view)),
            metadata_rows=rows,
        )
    except BaseException:
        if values is not None:
            values._mmap.close()
        if path is not None:
            path.unlink(missing_ok=True)
        raise
