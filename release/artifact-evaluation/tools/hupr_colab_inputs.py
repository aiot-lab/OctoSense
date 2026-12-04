"""Stage HuPR frames once without changing notebook transforms or sample order."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import tarfile
import sys
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np

_PAIRS = Path(__file__).resolve().parents[1] / "pairs"
if str(_PAIRS) not in sys.path:
    sys.path.insert(0, str(_PAIRS))
from _hupr_octosense import PreparedHuPR  # noqa: E402
from _neutral.hupr_captures import (  # noqa: E402
    CAPTURE_CACHE_ENV, archive_identity, iter_hupr_captures, shared_capture_paths,
)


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


class HuPRCaptureCache:
    """Own original capture copies for main plus all paired arms in this session."""

    def __init__(self, parent):
        self.directory = tempfile.TemporaryDirectory(prefix="hupr-shared-captures-", dir=parent)
        self.path = Path(self.directory.name)

    def close(self):
        if os.environ.get(CAPTURE_CACHE_ENV) == str(self.path):
            os.environ.pop(CAPTURE_CACHE_ENV, None)
        self.directory.cleanup()


def prepare_hupr_t4_archive(archive, *, cache_parent, capture_ids=None, emit=None):
    """Read the compressed source once for annotations and the fixed raw T4 cohort.

    Publish nothing until the complete tar and zstd checksum pass. Member order and
    a common archive prefix are arbitrary; ambiguous aliases and links are rejected.
    Low cache space retains annotations and explicitly falls back to bounded streaming.
    """
    archive, parent = Path(archive), Path(cache_parent)
    selected = set(hupr_profile_capture_ids() if capture_ids is None else capture_ids)
    if not selected or any(type(i) is not int or i <= 0 for i in selected):
        raise ValueError("HuPR T4 archive staging requires positive capture IDs")
    parent.mkdir(parents=True, exist_ok=True)
    source_identity = archive_identity(archive)
    owner = HuPRCaptureCache(parent)
    owner.streaming_fallback = False
    owner.source_identity = source_identity
    annotations = {f"hrnet_annot_{name}.json" for name in ("train", "val", "test")}
    maps = {f"single_{capture}.pkl": capture for capture in selected}
    seen, sizes, prefix = set(), {}, None
    # Reserve the selected raw-frame cache plus 1 GiB; each capture is copied
    # directly to its final owned path, without a second staging copy.
    from _neutral.t4_subset import t4_split_caps
    reserve = sum(t4_split_caps("hupr").values()) * 64 * 64 * 8 * 2 * 8 + 1024**3
    try:
        with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as process:
            try:
                with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=1024**2) as tar:
                    for member in tar:
                        name = PurePosixPath(member.name)
                        if name.is_absolute() or ".." in name.parts:
                            raise ValueError(f"Unsafe HuPR archive member: {member.name}")
                        kind = name.parent.name
                        wanted = ((kind == "annotations" and name.name in annotations)
                                  or (kind == "radar_maps" and name.name in maps))
                        if not wanted:
                            continue
                        key = (kind, name.name)
                        member_prefix = name.parts[:-2]
                        if key in seen or (prefix is not None and prefix != member_prefix):
                            raise ValueError(f"Conflicting HuPR archive member: {member.name}")
                        if not member.isfile():
                            raise ValueError(f"HuPR selected member must be a regular file: {member.name}")
                        if member.size <= 0 or (kind == "annotations" and member.size > 512 * 1024**2):
                            raise ValueError(f"Invalid HuPR selected member size: {member.name}")
                        prefix = member_prefix
                        seen.add(key)
                        if kind == "radar_maps":
                            if not owner.streaming_fallback and shutil.disk_usage(parent).free < member.size + reserve:
                                owner.streaming_fallback = True
                                shutil.rmtree(owner.path / "radar_maps", ignore_errors=True)
                                sizes.clear()
                                if emit:
                                    emit("line", "HuPR shared capture cache does not fit; retaining annotations and "
                                         "falling back to one-capture streaming. Later stages will reread the archive.")
                            if owner.streaming_fallback:
                                continue
                        elif shutil.disk_usage(parent).free < member.size + 1024**3:
                            raise OSError("Insufficient local space for HuPR annotations and minimum staging reserve")
                        destination = owner.path / kind / name.name
                        destination.parent.mkdir(exist_ok=True)
                        with tar.extractfile(member) as source, destination.open("wb") as target:
                            shutil.copyfileobj(source, target, length=1024**2)
                        if destination.stat().st_size != member.size:
                            raise OSError(f"Truncated HuPR archive member: {member.name}")
                        if kind == "radar_maps":
                            sizes[str(maps[name.name])] = member.size
                        if emit:
                            emit("progress", "Preparing HuPR annotations and shared captures",
                                 completed=len(seen), total=len(selected) + len(annotations))
                # tar EOF is not zstd EOF; finish the checksum verification.
                while process.stdout.read(1024**2):
                    pass
                if process.wait():
                    raise OSError(f"Could not decompress the shared HuPR archive: {archive}")
            finally:
                if process.poll() is None:
                    process.kill()
                process.stdout.close()
        expected = {("annotations", name) for name in annotations} | {("radar_maps", name) for name in maps}
        if seen != expected:
            raise FileNotFoundError(f"HuPR archive is missing selected members: {sorted(expected - seen)}")
        counts = hupr_selected_captures(owner.path, selected)
        if set(counts) != selected:
            raise ValueError("HuPR selected captures must all have nonempty official annotations")
        if archive_identity(archive) != source_identity:
            raise OSError("HuPR archive changed while preparing the shared capture cache")
        if not owner.streaming_fallback:
            (owner.path / "capture_receipt.json").write_text(json.dumps({"source": source_identity, "sizes": sizes}))
            os.environ[CAPTURE_CACHE_ENV] = str(owner.path)
            if emit:
                emit("line", f"HuPR single archive pass complete: 3 annotation files and {len(selected)} original captures")
        return owner
    except BaseException:
        owner.close()
        raise


def hupr_selected_captures(root, capture_ids=None):
    from octosense.datasets.builtin.hupr.ingest import _load_annotation_capture_index
    selected = set(capture_ids) if capture_ids is not None else None
    counts = {}
    for split, captures in _load_annotation_capture_index().items():
        annotation = Path(root) / "annotations" / f"hrnet_annot_{split}.json"
        groups = json.loads(annotation.read_text())
        if len(groups) != len(captures):
            raise ValueError(f"{annotation}: annotation capture count mismatch")
        for capture, blocks in zip(captures, groups, strict=True):
            if blocks and (selected is None or capture in selected):
                counts[capture] = len(blocks)
    if not counts:
        raise ValueError("HuPR selected annotations are empty")
    return counts


def ensure_hupr_capture_cache(owner, root, archive=None, **kwargs):
    counts = hupr_selected_captures(root, kwargs.get("capture_ids"))
    if (owner is not None and getattr(owner, "streaming_fallback", False)
            and owner.source_identity == archive_identity(archive)):
        return owner
    if owner is not None and shared_capture_paths(archive, counts):
        return owner
    if owner is not None:
        owner.close()
    return prepare_hupr_capture_cache(root, archive, **kwargs)


def prepare_hupr_capture_cache(root, archive=None, *, cache_parent, capture_ids=None, emit=None):
    """Cache original selected captures once if both capture and frame caches fit.

    Return an owner or None (existing directory / bounded streaming fallback).
    A receipt becomes visible only after a complete, checksum-verified archive pass.
    No original input or pre-existing cache is removed.
    """
    root, parent = Path(root), Path(cache_parent)
    counts = hupr_selected_captures(root, capture_ids)
    if archive is None or all((root / "radar_maps" / f"single_{i}.pkl").is_file()
                              for i in counts):
        return None
    if shared_capture_paths(archive, counts):
        return None
    parent.mkdir(parents=True, exist_ok=True)
    frame_bytes = 64 * 64 * 8 * 2 * np.dtype(np.complex64).itemsize
    frame_cache = sum(counts.values()) * frame_bytes
    staging = max(counts.values()) * frame_bytes
    reserve = frame_cache + staging + 1024**3
    # Published maps and the untransformed frame cache have the same payload size.
    # Check actual copied bytes again below, including pickle overhead.
    if shutil.disk_usage(parent).free < frame_cache + reserve:
        if emit:
            emit("line", "HuPR shared captures do not fit beside the frame cache; streaming each arm with unchanged samples.")
        return None
    if shutil.disk_usage(tempfile.gettempdir()).free < staging + 1024**3:
        raise OSError("HuPR temporary capture staging directory has insufficient free space")
    source_identity = archive_identity(archive)
    owner = HuPRCaptureCache(parent)
    maps = owner.path / "radar_maps"
    maps.mkdir()
    sizes = {}
    try:
        with iter_hupr_captures(root, Path(archive), required_ids=counts) as captures:
            for capture, staged in captures:
                size = staged.stat().st_size
                if shutil.disk_usage(parent).free < size + reserve:
                    owner.close()
                    if emit:
                        emit("line", "HuPR actual capture size exceeds cache budget; using unchanged-sample streaming.")
                    return None
                shutil.copyfile(staged, maps / staged.name)
                sizes[str(capture)] = size
                if emit:
                    emit("progress", "Caching shared HuPR captures", completed=len(sizes), total=len(counts))
        if archive_identity(archive) != source_identity:
            raise OSError("HuPR archive changed while preparing the shared capture cache")
        (owner.path / "capture_receipt.json").write_text(json.dumps({
            "source": source_identity, "sizes": sizes,
        }))
        os.environ[CAPTURE_CACHE_ENV] = str(owner.path)
        if emit:
            emit("line", f"HuPR shared original captures ready: {len(sizes)} captures; reused by main and both Table 2 arms.")
        return owner
    except BaseException:
        owner.close()
        raise


def hupr_profile_capture_ids():
    """Return the T4 capture cohort, or None for the original notebook scope."""
    from _neutral.t4_subset import enabled, hupr_capture_ids
    if not enabled():
        return None
    protocol = json.loads((_PAIRS / "_neutral/protocol/hupr_resnet18.json").read_text())
    return sorted({capture for ids in hupr_capture_ids(protocol["split"]["file_indexes"]).values()
                   for capture in ids})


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
    from _neutral.t4_subset import hupr_frame_indices
    file_indexes = _load_annotation_capture_index()
    ids = []
    capture_counts = {}
    available_split_counts = {}
    for split, captures in file_indexes.items():
        annotation = root / "annotations" / f"hrnet_annot_{split}.json"
        groups = json.loads(annotation.read_text())
        if len(groups) != len(captures):
            raise ValueError(f"{annotation}: annotation capture count mismatch")
        available_split_counts[split] = sum(len(blocks) for blocks in groups)
        split_ids, split_captures = [], []
        for capture, blocks in zip(captures, groups, strict=True):
            if not blocks or (selected is not None and capture not in selected):
                continue
            capture_counts[capture] = len(blocks)
            split_ids.extend(
                f"single_{capture}/frame={int(Path(block['image']).stem)}" for block in blocks
            )
            split_captures.extend([capture] * len(blocks))
        positions = hupr_frame_indices(split_ids, split_captures, split, file_indexes)
        ids.extend(split_ids[i] for i in positions)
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
    owner.available_split_counts = available_split_counts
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
                    if row["sample_id"] not in offsets:
                        continue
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
