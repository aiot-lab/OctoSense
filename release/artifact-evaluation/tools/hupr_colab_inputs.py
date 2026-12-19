"""Stage precomputed HuPR radar maps in Colab, preserving transforms and sample order."""

from __future__ import annotations

import json
import os
import shutil
import tarfile
import sys
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np

_PAIRS = Path(__file__).resolve().parents[1] / "pairs"
if str(_PAIRS) not in sys.path:
    sys.path.insert(0, str(_PAIRS))
from _neutral.hupr_captures import (  # noqa: E402
    CAPTURE_CACHE_ENV, archive_identity, iter_hupr_captures, shared_capture_paths,
)


class HuPRCache:
    """Own only this session's temporary frame cache, never the input captures."""

    def __init__(self, parent):
        self.directory = tempfile.TemporaryDirectory(prefix="hupr-main-", dir=parent)
        self.source = None

    def close(self):
        if self.source is not None:
            self.source.close()
        self.directory.cleanup()


class HuPRCaptureCache:
    """Own the temporary copies of precomputed radar-map files shared within this session."""

    def __init__(self, parent):
        self.directory = tempfile.TemporaryDirectory(prefix="hupr-shared-captures-", dir=parent)
        self.path = Path(self.directory.name)

    def close(self):
        if os.environ.get(CAPTURE_CACHE_ENV) == str(self.path):
            os.environ.pop(CAPTURE_CACHE_ENV, None)
        self.directory.cleanup()


def prepare_hupr_t4_archive(archive, *, cache_parent, capture_ids=None, emit=None):
    """Stage the selected captures for a compact dataset notebook."""
    from _neutral.t4_subset import t4_split_caps

    return prepare_hupr_archive(
        archive, cache_parent=cache_parent,
        capture_ids=hupr_profile_capture_ids() if capture_ids is None else capture_ids,
        frame_count=sum(t4_split_caps("hupr").values()), emit=emit,
    )


def prepare_hupr_archive(archive, *, cache_parent, capture_ids, frame_count, emit=None):
    """Check all selected maps and annotations in a single archive pass.

    Publish nothing until the complete tar and zstd checksum pass. Member order and
    a common archive prefix are arbitrary; ambiguous aliases and links are rejected.
    Low cache space retains annotations and explicitly falls back to bounded streaming.
    """
    archive, parent = Path(archive), Path(cache_parent)
    selected = set(capture_ids)
    if not selected or any(type(i) is not int or i <= 0 for i in selected):
        raise ValueError("HuPR archive staging requires positive capture IDs")
    parent.mkdir(parents=True, exist_ok=True)
    source_identity = archive_identity(archive)
    owner = HuPRCaptureCache(parent)
    owner.archive = archive.resolve()
    owner.streaming_fallback = False
    owner.source_identity = source_identity
    annotations = {f"hrnet_annot_{name}.json" for name in ("train", "val", "test")}
    maps = {f"single_{capture}.pkl": capture for capture in selected}
    seen, sizes, prefix = set(), {}, None
    # Leave room for the frame cache plus 2 GiB while staging radar-map files.
    # Each file goes directly to its final path in the temporary directory.
    reserve = frame_count * 64 * 64 * 8 * 2 * 8 + 2 * 1024**3
    try:
        from colab_archive_progress import decompress_zstd
        with decompress_zstd(archive, emit=emit, label="Preparing HuPR annotations and precomputed radar maps") as decoded:
            with tarfile.open(fileobj=decoded, mode="r|", bufsize=1024**2) as tar:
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
                                emit("line", "The HuPR map cache does not fit. Keeping the annotations and "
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
                emit("line", f"HuPR archive checked · 3 annotation files and {len(selected)} precomputed radar-map files")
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
    """Cache the selected radar-map files if both file and frame caches fit.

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
            emit("line", "HuPR maps do not fit beside the frame cache. Streaming the same samples for each arm.")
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
            emit("line", f"HuPR cache ready · {len(sizes)} precomputed radar-map files shared by both arms.")
        return owner
    except BaseException:
        owner.close()
        raise


def hupr_profile_capture_ids():
    """Return capture IDs for free_t4_fast, or None to use all captures."""
    from _neutral.t4_subset import enabled, hupr_capture_ids
    if not enabled():
        return None
    protocol = json.loads((_PAIRS / "_neutral/protocol/hupr_resnet18.json").read_text())
    return sorted({capture for ids in hupr_capture_ids(protocol["split"]["file_indexes"]).values()
                   for capture in ids})


def prepare_hupr_dataset(root, archive=None, *, cache_parent=None, capture_ids=None, emit=None):
    """Return a normal dataset view and its cache owner; retain all selected frames.

    Local precomputed radar maps are preferred when complete. Otherwise the archive is
    streamed once, keeping only one temporary capture beside the frame cache.
    """
    from collections import Counter

    import octosense as octo
    from _neutral.t4_subset import hupr_frame_indices
    from octosense.datasets.builtin.hupr.ingest import _load_annotation_capture_index
    from octosense.datasets.builtin.hupr.radar_maps import cache_radar_maps

    root = Path(root)
    file_indexes = _load_annotation_capture_index()
    if capture_ids is None:
        capture_ids = [i for ids in file_indexes.values() for i in ids]
    maps = octo.datasets.load(
        "hupr", path=root, representation="radar_map",
        options={"index_captures": list(capture_ids)},
    )
    selected = set(capture_ids)
    cohorts = {name: [i for i in ids if i in selected] for name, ids in file_indexes.items()}
    rows = maps.metadata_rows(naming="source")
    positions = hupr_frame_indices(
        [row["sample_id"] for row in rows], [row["scene_id"] for row in rows],
        None, cohorts,
    )
    if len(positions) != len(maps):
        maps = maps.select(positions)
    source_counts = Counter(row["scene_id"] for row in rows)
    required = {rows[i]["scene_id"] for i in positions}
    if not required:
        raise ValueError("HuPR selected annotations are empty")
    parent = Path(cache_parent) if cache_parent is not None else Path(tempfile.gettempdir())
    parent.mkdir(parents=True, exist_ok=True)
    frame_bytes = 64 * 64 * 8 * 2 * np.dtype(np.complex64).itemsize
    needed = len(maps) * frame_bytes
    reserve = max(source_counts[i] for i in required) * frame_bytes + 1024**3
    if shutil.disk_usage(parent).free < needed + reserve:
        raise OSError(
            f"HuPR frame cache needs {needed / 1024**3:.2f} GiB plus "
            f"{reserve / 1024**3:.2f} GiB staging reserve"
        )
    if shutil.disk_usage(tempfile.gettempdir()).free < reserve:
        raise OSError("HuPR temporary capture staging directory has insufficient free space")
    if emit:
        emit("phase", f"Preparing {len(maps):,} HuPR map frames once ({needed / 1024**3:.2f} GiB)")

    def progress(capture, done, total):
        if emit:
            emit("progress", f"Prepared HuPR capture {capture}", completed=done, total=total)

    use_local = all((root / "radar_maps" / f"single_{i}.pkl").is_file() for i in required)
    owner = HuPRCache(parent)
    owner.available_split_counts = maps.dataset.annotation_counts
    try:
        with iter_hupr_captures(root, archive, required_ids=required) as captures:
            view = cache_radar_maps(
                maps, owner.directory.name, captures=captures, progress=progress,
                source_archive=None if use_local else archive,
            )
            owner.source = view.dataset
        return view, owner
    except BaseException:
        owner.close()
        raise
