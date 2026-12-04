"""Stage HuPR frames once without changing notebook transforms or sample order."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

_PAIRS = Path(__file__).resolve().parents[1] / "pairs"
if str(_PAIRS) not in sys.path:
    sys.path.insert(0, str(_PAIRS))
from _hupr_octosense import PreparedHuPR  # noqa: E402
from _neutral.hupr_captures import iter_hupr_captures  # noqa: E402


class _RawFrames(PreparedHuPR):
    def __getitem__(self, index):
        if self.values is None:
            raise RuntimeError(
                "HuPR cache was released for Table 2. Rerun Cells 3–5 before training."
            )
        return super().__getitem__(index)

    def __getstate__(self):
        state = self.__dict__.copy()
        state["values"] = None
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self.values = np.load(self.path, mmap_mode="r")


class HuPRCache:
    """Own only this session's temporary frame cache, never the input captures."""

    def __init__(self, parent):
        self.directory = tempfile.TemporaryDirectory(prefix="hupr-main-", dir=parent)
        self.source = None

    def close(self):
        if self.source is not None and self.source.values is not None:
            self.source.values._mmap.close()
            self.source.values = None
        self.directory.cleanup()


def prepare_hupr_dataset(root, archive=None, *, cache_parent=None, capture_ids=None, emit=None):
    """Return a normal dataset view and its cache owner; retain all selected frames.

    Local extracted captures are preferred when complete. Otherwise the archive is
    streamed once, keeping only one temporary capture beside the frame cache.
    """
    import octosense as octo
    from octosense.datasets.builtin.hupr.ingest import (
        HuPRRadarMapPoseDataset,
        _load_annotation_capture_index,
    )
    from octosense.datasets.core.schema import builtin_dataset_metadata

    root = Path(root)
    archive = Path(archive) if archive is not None else None
    available = {
        int(p.stem.removeprefix("single_")) for p in (root / "radar_maps").glob("single_*.pkl")
    }
    selected = set(capture_ids) if capture_ids is not None else None
    ids = []
    capture_counts = {}
    for split, captures in _load_annotation_capture_index().items():
        annotation = root / "annotations" / f"hrnet_annot_{split}.json"
        groups = json.loads(annotation.read_text())
        if len(groups) != len(captures):
            raise ValueError(f"{annotation}: annotation capture count mismatch")
        for capture, blocks in zip(captures, groups, strict=True):
            if not blocks or (selected is not None and capture not in selected):
                continue
            capture_counts[capture] = len(blocks)
            ids.extend(
                f"single_{capture}/frame={int(Path(block['image']).stem)}" for block in blocks
            )
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("HuPR selected annotations are empty or contain duplicate sample IDs")
    offsets = {sample_id: position for position, sample_id in enumerate(ids)}
    # Each original frame is two 64x64x8 complex64 maps: no quantization or transform.
    frame_bytes = 64 * 64 * 8 * 2 * np.dtype(np.complex64).itemsize
    needed = len(ids) * frame_bytes
    parent = Path(cache_parent) if cache_parent is not None else Path(tempfile.gettempdir())
    parent.mkdir(parents=True, exist_ok=True)
    reserve = max(capture_counts.values()) * frame_bytes + 1024**3
    free = shutil.disk_usage(parent).free
    if free < needed + reserve:
        raise OSError(
            f"HuPR frame cache needs {needed / 1024**3:.2f} GiB plus "
            f"{reserve / 1024**3:.2f} GiB staging reserve; {free / 1024**3:.2f} GiB free"
        )
    staging_free = shutil.disk_usage(tempfile.gettempdir()).free
    if staging_free < reserve:
        raise OSError("HuPR temporary capture staging directory has insufficient free space")
    if emit:
        emit("phase", f"Preparing {len(ids):,} HuPR raw frames once ({needed / 1024**3:.2f} GiB)")
    use_local = archive is None or set(capture_counts) <= available
    owner = HuPRCache(parent)
    values = None
    try:
        path = Path(owner.directory.name) / "raw_frames.npy"
        values = np.lib.format.open_memmap(
            path, mode="w+", dtype=np.complex64, shape=(len(ids), 64, 64, 8, 2)
        )
        targets, rows = [None] * len(ids), [None] * len(ids)
        done = 0
        with iter_hupr_captures(root, archive, required_ids=capture_counts) as captures:
            for capture, staged in captures:
                source = HuPRRadarMapPoseDataset(staged.parent.parent, cache_captures=1)
                for index, row in enumerate(source.metadata_rows()):
                    position = offsets[row["sample_id"]]
                    if targets[position] is not None:
                        raise ValueError(f"Duplicate HuPR sample {row['sample_id']}")
                    signal, targets[position] = source[index]
                    values[position] = signal.as_tensor().numpy()
                    if use_local:
                        rows[position] = dict(
                            row, radar_map_path=str(root / "radar_maps" / staged.name)
                        )
                    else:
                        member = f"radar_maps/{staged.name}"
                        rows[position] = dict(
                            row,
                            radar_map_path=member,
                            source_archive=str(archive),
                            archive_member_suffix=member,
                        )
                    done += 1
                    if emit and done % 256 == 0:
                        emit("progress", "Preparing HuPR frames", completed=done, total=len(ids))
                del source
                if emit:
                    emit(
                        "progress",
                        f"Prepared HuPR capture {capture}",
                        completed=done,
                        total=len(ids),
                    )
        if any(target is None for target in targets):
            raise ValueError("HuPR cache is missing annotated frames")
        values.flush()
        source = _RawFrames(values, targets, rows, signal)
        source.path = path
        owner.source = source
        metadata = builtin_dataset_metadata(
            "hupr",
            name="HuPR",
            modalities=("mmwave",),
            sample_count=len(ids),
            device_type="IWR1843Boost",
            extra={
                "variant": "full",
                "representation": "radar_map",
                "task": "human-pose",
                "dataset_target_layout": {"joints": [14, 2], "bbox": [4]},
            },
        )
        view = octo.datasets.DatasetView(
            source,
            range(len(ids)),
            dataset_id="hupr",
            variant="full",
            split="all",
            task_id="pose/human_pose",
            target_schema={"joints": [14, 2], "bbox": [4]},
            target_field_bridge={"joints": "joints", "bbox": "bbox"},
            dataset_metadata=metadata,
            metadata_rows=rows,
        )
        return view, owner
    except BaseException:
        if values is not None:
            values._mmap.close()
        owner.close()
        raise
