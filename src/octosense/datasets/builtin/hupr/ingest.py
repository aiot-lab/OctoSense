"""Official IWR1843 raw ADC decoding and pose dataset readers for HuPR."""

from __future__ import annotations

import json
import os
import pickle
from collections import OrderedDict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

from octosense.datasets.catalog import get_dataset_binding_payload
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

DEFAULT_NUM_RX = 4
DEFAULT_NUM_LANES = 2
DEFAULT_NUM_ADC_SAMPLES = 256
DEFAULT_NUM_CHIRPS_PER_FRAME = 64 * 3

DEFAULT_RANGE_BINS = 64
DEFAULT_AZIMUTH_BINS = 64
DEFAULT_ELEVATION_BINS = 8
_EXPECTED_MAP_SHAPE = (DEFAULT_RANGE_BINS, DEFAULT_AZIMUTH_BINS, DEFAULT_ELEVATION_BINS)

VIEW_NAMES = ("hori", "vert")
VIEW_TO_INDEX = {name: index for index, name in enumerate(VIEW_NAMES)}

_ADC_FRAME_BYTES = (
    DEFAULT_NUM_CHIRPS_PER_FRAME
    * DEFAULT_NUM_RX
    * DEFAULT_NUM_ADC_SAMPLES
    * 2
    * np.dtype("<i2").itemsize
)


def infer_num_frames(
    bin_path: str | Path,
    *,
    num_rx: int = DEFAULT_NUM_RX,
    num_adc_samples: int = DEFAULT_NUM_ADC_SAMPLES,
    num_chirps_per_frame: int = DEFAULT_NUM_CHIRPS_PER_FRAME,
) -> int:
    """Compute the number of complete HuPR frames from the ADC file size.

    Args:
        bin_path (str | Path): Path to the binary ADC capture.
        num_rx (int): Number of receiver channels.
        num_adc_samples (int): ADC samples per chirp and receiver.
        num_chirps_per_frame (int): Chirps contained in each acquisition frame.

    Raises:
        ValueError: The file size does not contain whole chirps or whole frames.
    """
    ints_per_chirp = num_adc_samples * num_rx * 2
    total_int16 = Path(bin_path).stat().st_size // np.dtype(np.int16).itemsize
    if total_int16 % ints_per_chirp != 0:
        raise ValueError(f"{bin_path} is not aligned to full chirps")
    total_chirps = total_int16 // ints_per_chirp
    if total_chirps % num_chirps_per_frame != 0:
        raise ValueError(f"{bin_path} is not aligned to full HuPR frames")
    return total_chirps // num_chirps_per_frame


def decode_iwr1843_adc(
    bin_path: str | Path,
    *,
    num_rx: int = DEFAULT_NUM_RX,
    num_lanes: int = DEFAULT_NUM_LANES,
    num_adc_samples: int = DEFAULT_NUM_ADC_SAMPLES,
) -> np.ndarray:
    """Decode the complete IWR1843 ADC capture into complex receiver-chirp-sample values.

    Args:
        bin_path (str | Path): Path to the binary ADC capture.
        num_rx (int): Number of receiver channels.
        num_lanes (int): LVDS lane count used to reconstruct interleaved ADC values.
        num_adc_samples (int): ADC samples per chirp and receiver.

    Returns:
        numpy.ndarray: Complex64 values with axes ``(rx, chirp, adc)``.

    Raises:
        ValueError: The source byte count is not aligned to complete chirps.
    """
    ints_per_chirp = num_adc_samples * num_rx * 2
    total_int16 = Path(bin_path).stat().st_size // np.dtype(np.int16).itemsize
    if total_int16 % ints_per_chirp != 0:
        raise ValueError(f"{bin_path} is not aligned to full chirps")
    chirps_per_scene = total_int16 // ints_per_chirp
    return decode_iwr1843_adc_segment(
        bin_path,
        chirp_start=0,
        chirp_count=chirps_per_scene,
        num_rx=num_rx,
        num_lanes=num_lanes,
        num_adc_samples=num_adc_samples,
    )


def decode_iwr1843_adc_segment(
    bin_path: str | Path,
    *,
    chirp_start: int,
    chirp_count: int,
    num_rx: int = DEFAULT_NUM_RX,
    num_lanes: int = DEFAULT_NUM_LANES,
    num_adc_samples: int = DEFAULT_NUM_ADC_SAMPLES,
) -> np.ndarray:
    """Read a contiguous chirp range and reconstruct complex ADC values from LVDS interleaving.

    The implementation follows the four-receiver, two-lane IWR1843 layout.

    Args:
        bin_path (str | Path): Path to the binary ADC capture.
        chirp_start (int): Zero-based index of the first chirp to decode.
        chirp_count (int): Number of consecutive chirps to decode.
        num_rx (int): Number of receiver channels.
        num_lanes (int): LVDS lane count used to reconstruct interleaved ADC values.
        num_adc_samples (int): ADC samples per chirp and receiver.

    Returns:
        numpy.ndarray: Complex64 values with shape
        ``(num_rx, chirp_count, num_adc_samples)``.

    Raises:
        ValueError: The requested range cannot be read in full or reshaped to the layout.
    """
    ints_per_chirp = num_adc_samples * num_rx * 2
    byte_offset = int(chirp_start * ints_per_chirp * np.dtype(np.int16).itemsize)
    adc_data = np.fromfile(
        bin_path,
        dtype=np.int16,
        count=int(chirp_count * ints_per_chirp),
        offset=byte_offset,
    )
    if adc_data.size != chirp_count * ints_per_chirp:
        raise ValueError(
            f"Expected {chirp_count * ints_per_chirp} int16 "
            f"values from {bin_path}, got {adc_data.size}"
        )
    lanes = adc_data.reshape(-1, num_lanes * 2).astype(np.float32)
    lvds0 = np.ascontiguousarray(lanes[:, :num_lanes]).reshape(-1)
    lvds1 = np.ascontiguousarray(lanes[:, num_lanes : num_lanes * 2]).reshape(-1)
    iq = (lvds0 + 1j * lvds1).astype(np.complex64)
    return np.ascontiguousarray(iq.reshape(chirp_count, num_rx, num_adc_samples).transpose(1, 0, 2))


_ANNOTATION_CAPTURE_INDEX_PATH = (
    Path(__file__).resolve().parent / "sources" / "annotation_capture_index.json"
)


def _load_annotation_capture_index() -> dict[str, list[int]]:
    """Return upstream HuPR positional capture ordering for hrnet_annot_{train,val,test}.json."""
    payload = json.loads(_ANNOTATION_CAPTURE_INDEX_PATH.read_text(encoding="utf-8"))
    if not isinstance(payload, dict) or not payload:
        raise ValueError(
            f"HuPR annotation capture index must be a non-empty JSON object: "
            f"{_ANNOTATION_CAPTURE_INDEX_PATH}"
        )
    index: dict[str, list[int]] = {}
    seen_scenes: set[int] = set()
    for group_name, raw_ids in payload.items():
        name = str(group_name).strip()
        if not name or not isinstance(raw_ids, list) or not raw_ids:
            raise ValueError(
                f"HuPR annotation capture index entry {group_name!r} must be a non-empty list"
            )
        scene_ids: list[int] = []
        for raw_id in raw_ids:
            if type(raw_id) is not int or raw_id < 0:
                raise ValueError(
                    f"HuPR annotation capture ID must be a non-negative int: {raw_id!r}"
                )
            if raw_id in seen_scenes:
                raise ValueError(f"Duplicate HuPR annotation capture ID: {raw_id}")
            seen_scenes.add(raw_id)
            scene_ids.append(raw_id)
        index[name] = scene_ids
    return index


def _load_official_capture_splits() -> dict[str, list[int]]:
    payload = get_dataset_binding_payload(
        "hupr",
        binding_kind="split_scheme",
        binding_id="official",
    )
    assign = payload.get("assign")
    if not isinstance(assign, list) or not assign:
        raise ValueError("Official HuPR split spec must define a non-empty 'assign' list")
    splits: dict[str, list[int]] = {}
    seen_scenes: set[int] = set()
    for rule in assign:
        if not isinstance(rule, dict):
            raise ValueError(f"Official HuPR split rule must be a mapping: {rule!r}")
        split_name = str(rule.get("split") or "").strip()
        where = rule.get("where")
        raw_ids = where.get("scene_id") if isinstance(where, dict) else None
        if not split_name or not isinstance(raw_ids, list):
            raise ValueError(
                f"Official HuPR split {split_name!r} must declare a where.scene_id list"
            )
        if split_name in splits:
            raise ValueError(f"Duplicate HuPR official split rule: {split_name!r}")
        scene_ids: list[int] = []
        for raw_id in raw_ids:
            if type(raw_id) is not int or raw_id < 0:
                raise ValueError(f"Official HuPR capture ID must be a non-negative int: {raw_id!r}")
            if raw_id in seen_scenes:
                raise ValueError(f"Duplicate HuPR official capture ID: {raw_id}")
            seen_scenes.add(raw_id)
            scene_ids.append(raw_id)
        splits[split_name] = scene_ids
    return splits


class HuPRRawPoseDataset:
    """Index labeled ADC frames without generating intermediate radar maps.

    Args:
        root (str | Path): Extracted release root containing captures and annotations.
        variant (str): Declared dataset variant name.
        representation (str): Declared signal representation name.
        task (str): Declared task binding name.

    Each item contains both radar orientations and the official 14 image-space
    joints. The bounding box is converted from corner coordinates to xywh,
    following the authors' ``datasets/base.py`` annotation conversion.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        variant: str = "full",
        representation: str = "raw_adc",
        task: str = "human-pose",
    ) -> None:
        self.root = Path(root)
        self.variant = variant
        self.representation = representation
        self.task = task

        candidates = [
            self.root,
            self.root / "radar",
            self.root / "HuPR",
            self.root / "raw_data/iwr1843/HuPR",
            self.root / "preprocessing/raw_data/iwr1843/HuPR",
        ]
        roots = [p for p in candidates if any(p.glob("single_*/hori/adc_data.bin"))]
        if len(roots) != 1:
            raise ValueError(
                "Expected exactly one HuPR capture root with single_*/hori/adc_data.bin"
            )
        capture_root = roots[0]
        split_ids = _load_annotation_capture_index()
        self.records: list[dict[str, Any]] = []
        for split, scene_ids in split_ids.items():
            annotation_candidates = [
                self.root / "annotations" / f"hrnet_annot_{split}.json",
                self.root / f"hrnet_annot_{split}.json",
            ]
            found = [path for path in annotation_candidates if path.is_file()]
            if not found:
                continue
            if len(found) != 1:
                raise ValueError(f"Ambiguous HuPR {split} annotations")
            annotation_path = found[0]
            groups = json.loads(annotation_path.read_text(encoding="utf-8"))
            if not isinstance(groups, list) or len(groups) != len(scene_ids):
                raise ValueError(f"{annotation_path}: expected {len(scene_ids)} capture groups")
            for scene_id, blocks in zip(scene_ids, groups, strict=True):
                directory = capture_root / f"single_{scene_id}"
                adc_paths = [directory / view / "adc_data.bin" for view in VIEW_NAMES]
                if not any(path.exists() for path in adc_paths):
                    continue
                if not all(path.is_file() for path in adc_paths):
                    raise ValueError(
                        f"{directory}: both horizontal and vertical ADC captures are required"
                    )
                if any(path.stat().st_size % _ADC_FRAME_BYTES for path in adc_paths):
                    raise ValueError(f"{directory}: ADC payload must contain complete frames")
                counts = [infer_num_frames(path) for path in adc_paths]
                if counts[0] != counts[1] or counts[0] == 0:
                    raise ValueError(f"{directory}: unequal or empty ADC frame counts")
                seen: set[int] = set()
                for block in blocks:
                    frame = int(Path(block["image"]).stem)
                    if frame in seen or not 0 <= frame < counts[0]:
                        raise ValueError(
                            f"{annotation_path}: duplicate or out-of-range frame {frame}"
                        )
                    seen.add(frame)
                    joints = np.array(block["joints"], dtype=np.float32, copy=True)
                    bbox = np.array(block["bbox"], dtype=np.float32, copy=True)
                    if joints.shape != (14, 2) or bbox.shape != (4,):
                        raise ValueError(
                            f"{annotation_path}: expected 14x2 joints and four bbox corners"
                        )
                    if not np.isfinite(joints).all() or not np.isfinite(bbox).all():
                        raise ValueError(f"{annotation_path}: non-finite pose annotation")
                    if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
                        raise ValueError(f"{annotation_path}: inverted bounding box")
                    bbox[2:] -= bbox[:2]
                    self.records.append(
                        {
                            "scene_id": int(scene_id),
                            "frame": frame,
                            "paths": adc_paths,
                            "annotation_path": annotation_path,
                            "joints": joints,
                            "bbox": bbox,
                        }
                    )
        if not self.records:
            raise ValueError(
                "No paired HuPR ADC frames with official hrnet_annot annotations found"
            )
        self.dataset_metadata = builtin_dataset_metadata(
            "hupr",
            name="HuPR",
            modalities=("mmwave",),
            sample_count=len(self.records),
            device_type="IWR1843Boost",
            extra={
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "dataset_target_layout": {"joints": [14, 2], "bbox": [4]},
            },
        )

    def __len__(self) -> int:
        return len(self.records)

    def get_sample_id(self, index: int) -> str:
        record = self.records[index]
        return f"single_{record['scene_id']}/frame={record['frame']}"

    def get_group_id(self, index: int) -> str:
        record = self.records[index]
        return f"single_{record['scene_id']}"

    def get_target_schema(self) -> dict[str, object]:
        return {"joints": [14, 2], "bbox": [4]}

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return source identities and frame boundaries without decoding ADC."""
        if hasattr(self, "_rows"):
            return [dict(row) for row in self._rows]
        self._rows: list[dict[str, object]] = [
            {
                "sample_id": f"single_{r['scene_id']}/frame={r['frame']}",
                "scene_id": r["scene_id"],
                "frame_index": r["frame"],
                "horizontal_path": str(r["paths"][0]),
                "vertical_path": str(r["paths"][1]),
            }
            for r in self.records
        ]
        return [dict(row) for row in self._rows]

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading ADC capture files."""
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": self.representation,
                "axes": ["view", "rx", "chirp", "adc"],
                "shape": [
                    len(VIEW_NAMES),
                    DEFAULT_NUM_RX,
                    DEFAULT_NUM_CHIRPS_PER_FRAME,
                    DEFAULT_NUM_ADC_SAMPLES,
                ],
                "dtype": "complex64",
                "reader_id": "hupr/raw_adc",
                "capture_device": "IWR1843Boost",
            },
        }

    def __getitem__(self, index: int) -> tuple[RadioTensor, dict[str, torch.Tensor]]:
        record = self.records[index]
        if not hasattr(self, "_rows"):
            self.metadata_rows()
        values = np.stack(
            [
                decode_iwr1843_adc_segment(
                    path,
                    chirp_start=record["frame"] * DEFAULT_NUM_CHIRPS_PER_FRAME,
                    chirp_count=DEFAULT_NUM_CHIRPS_PER_FRAME,
                )
                for path in record["paths"]
            ]
        )
        metadata = SignalMetadata(
            modality="mmwave",
            reader_id="hupr/raw_adc",
            capture_device="IWR1843Boost",
            extra={
                **self._rows[index],
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
            },
        )
        metadata.set_coord("view", np.asarray(VIEW_NAMES))
        signal = RadioTensor(
            torch.from_numpy(values),
            axis_schema=AxisSchema(("view", "rx", "chirp", "adc")),
            metadata=metadata,
        )
        return signal, {
            "joints": torch.from_numpy(record["joints"].copy()),
            "bbox": torch.from_numpy(record["bbox"].copy()),
        }


class _RadarMapUnpickler(pickle.Unpickler):
    """Decode NumPy arrays, scalars, and Python builtins without arbitrary imports."""

    def find_class(self, module: str, name: str) -> Any:
        allowed: dict[tuple[str, str], Any] = {
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("builtins", "complex"): complex,
            ("builtins", "slice"): slice,
        }
        numpy_core = np._core if hasattr(np, "_core") else np.core
        for prefix in ("numpy.core.multiarray", "numpy._core.multiarray"):
            allowed[(prefix, "_reconstruct")] = numpy_core.multiarray._reconstruct
            allowed[(prefix, "scalar")] = numpy_core.multiarray.scalar
        for prefix in ("numpy.core.numeric", "numpy._core.numeric"):
            allowed[(prefix, "_frombuffer")] = numpy_core.numeric._frombuffer
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported pickle global: {module}.{name}")
        return allowed[(module, name)]


class HuPRRadarMapPoseDataset:
    """Index precomputed dual-view complex64 HuPR radar maps with pose targets.

    Args:
        root (str | Path): Extracted release root containing ``radar_maps/single_*.pkl``
            and ``annotations/hrnet_annot_{train,val,test}.json``.
        variant (str): Declared dataset variant name.
        representation (str): Declared signal representation name.
        task (str): Declared task binding name.
        cache_captures (int): Maximum number of capture pickle payloads cached in memory
            per dataset instance (worker process).
        index_captures: Index these capture IDs from the annotations, even before
            the map files have been staged. Missing files fail on access. By
            default the index covers the map files present in the local release.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        variant: str = "full",
        representation: str = "radar_map",
        task: str = "human-pose",
        cache_captures: int = 2,
        index_captures: Sequence[int] | None = None,
    ) -> None:
        if (
            isinstance(cache_captures, bool)
            or not isinstance(cache_captures, int)
            or cache_captures < 1
        ):
            raise ValueError(f"cache_captures must be an int >= 1, got {cache_captures!r}.")
        self.root = Path(root)
        self.variant = variant
        self.representation = representation
        self.task = task
        self._max_cached_captures = int(cache_captures)
        self._cache_pid = os.getpid()
        self._capture_cache: OrderedDict[Path, tuple[Sequence[object], Sequence[object]]] = (
            OrderedDict()
        )

        candidates = [
            self.root / "radar_maps",
            self.root,
        ]
        roots = [p for p in candidates if p.is_dir() and any(p.glob("single_*.pkl"))]
        if len(roots) > 1 or (not roots and index_captures is None):
            raise ValueError("Expected exactly one HuPR radar_maps root with single_*.pkl")
        capture_root = roots[0] if roots else self.root / "radar_maps"

        split_ids = _load_annotation_capture_index()
        selected = None
        if index_captures is not None:
            if not isinstance(index_captures, Sequence) or not index_captures or any(
                type(capture) is not int for capture in index_captures
            ):
                raise ValueError("HuPR index_captures requires a nonempty sequence of integers")
            selected = set(index_captures)
            known = {capture for ids in split_ids.values() for capture in ids}
            if len(selected) != len(index_captures) or not selected <= known:
                raise ValueError("HuPR index_captures must contain unique, known capture IDs")
        self.records: list[dict[str, Any]] = []
        self.annotation_counts: dict[str, int] = {}
        for split, scene_ids in split_ids.items():
            annotation_candidates = [
                self.root / "annotations" / f"hrnet_annot_{split}.json",
                self.root / f"hrnet_annot_{split}.json",
            ]
            found = [path for path in annotation_candidates if path.is_file()]
            if not found:
                if selected is not None and selected.intersection(scene_ids):
                    raise FileNotFoundError(f"Missing HuPR {split} annotations")
                continue
            if len(found) != 1:
                raise ValueError(f"Ambiguous HuPR {split} annotations")
            annotation_path = found[0]
            groups = json.loads(annotation_path.read_text(encoding="utf-8"))
            if not isinstance(groups, list) or len(groups) != len(scene_ids):
                raise ValueError(f"{annotation_path}: expected {len(scene_ids)} capture groups")
            self.annotation_counts[split] = sum(len(blocks) for blocks in groups)
            for scene_id, blocks in zip(scene_ids, groups, strict=True):
                pkl_path = capture_root / f"single_{scene_id}.pkl"
                if selected is None and not pkl_path.is_file():
                    continue
                if selected is not None and scene_id not in selected:
                    continue
                seen: set[int] = set()
                for block in blocks:
                    frame = int(Path(block["image"]).stem)
                    if frame in seen or frame < 0:
                        raise ValueError(f"{annotation_path}: duplicate or negative frame {frame}")
                    seen.add(frame)
                    joints = np.array(block["joints"], dtype=np.float32, copy=True)
                    bbox = np.array(block["bbox"], dtype=np.float32, copy=True)
                    if joints.shape != (14, 2) or bbox.shape != (4,):
                        raise ValueError(
                            f"{annotation_path}: expected 14x2 joints and four bbox corners"
                        )
                    if not np.isfinite(joints).all() or not np.isfinite(bbox).all():
                        raise ValueError(f"{annotation_path}: non-finite pose annotation")
                    if bbox[2] < bbox[0] or bbox[3] < bbox[1]:
                        raise ValueError(f"{annotation_path}: inverted bounding box")
                    bbox[2:] -= bbox[:2]
                    self.records.append(
                        {
                            "scene_id": int(scene_id),
                            "frame": frame,
                            "pkl_path": pkl_path,
                            "annotation_path": annotation_path,
                            "joints": joints,
                            "bbox": bbox,
                        }
                    )
        if not self.records:
            raise ValueError(
                "No HuPR radar_maps captures with official hrnet_annot annotations found"
            )
        self.dataset_metadata = builtin_dataset_metadata(
            "hupr",
            name="HuPR",
            modalities=("mmwave",),
            sample_count=len(self.records),
            device_type="IWR1843Boost",
            extra={
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "dataset_target_layout": {"joints": [14, 2], "bbox": [4]},
            },
        )

    def __getstate__(self) -> dict[str, Any]:
        state = self.__dict__.copy()
        state["_capture_cache"] = OrderedDict()
        return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        self.__dict__.update(state)
        self._cache_pid = os.getpid()
        self._capture_cache = OrderedDict()

    def _load_capture(self, pkl_path: Path) -> tuple[Sequence[object], Sequence[object]]:
        current_pid = os.getpid()
        if current_pid != self._cache_pid:
            self._capture_cache.clear()
            self._cache_pid = current_pid
        cached = self._capture_cache.get(pkl_path)
        if cached is not None:
            self._capture_cache.move_to_end(pkl_path)
            return cached
        while len(self._capture_cache) >= self._max_cached_captures:
            self._capture_cache.popitem(last=False)
        entry = self._read_capture(pkl_path)
        self._capture_cache[pkl_path] = entry
        return entry

    @staticmethod
    def _read_capture(pkl_path: Path) -> tuple[Sequence[object], Sequence[object]]:
        with pkl_path.open("rb") as handle:
            payload = _RadarMapUnpickler(handle).load()
        if not isinstance(payload, dict) or "hori" not in payload or "vert" not in payload:
            raise ValueError(
                f"{pkl_path}: expected dict payload containing 'hori' and 'vert' radar maps"
            )
        hori = payload["hori"]
        vert = payload["vert"]
        if (
            not isinstance(hori, (list, tuple))
            or not isinstance(vert, (list, tuple))
            or len(hori) != len(vert)
            or len(hori) == 0
        ):
            raise ValueError(
                f"{pkl_path}: unequal or empty horizontal/vertical radar map sequences"
            )
        return hori, vert

    def __len__(self) -> int:
        return len(self.records)

    def get_sample_id(self, index: int) -> str:
        record = self.records[index]
        return f"single_{record['scene_id']}/frame={record['frame']}"

    def get_group_id(self, index: int) -> str:
        record = self.records[index]
        return f"single_{record['scene_id']}"

    def get_target_schema(self) -> dict[str, object]:
        return {"joints": [14, 2], "bbox": [4]}

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return source identities and frame indices without loading pickle payloads."""
        if hasattr(self, "_rows"):
            return [dict(row) for row in self._rows]
        self._rows: list[dict[str, object]] = [
            {
                "sample_id": f"single_{r['scene_id']}/frame={r['frame']}",
                "scene_id": r["scene_id"],
                "frame_index": r["frame"],
                "radar_map_path": str(r["pkl_path"]),
            }
            for r in self.records
        ]
        return [dict(row) for row in self._rows]

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading radar_maps pickle files."""
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": self.representation,
                "axes": ["range", "azimuth", "elevation", "view"],
                "shape": [
                    DEFAULT_RANGE_BINS,
                    DEFAULT_AZIMUTH_BINS,
                    DEFAULT_ELEVATION_BINS,
                    len(VIEW_NAMES),
                ],
                "dtype": "complex64",
                "reader_id": "hupr/radar_map",
                "capture_device": "IWR1843Boost",
            },
        }

    def __getitem__(self, index: int) -> tuple[RadioTensor, dict[str, torch.Tensor]]:
        return self._frame(index, self._load_capture(self.records[index]["pkl_path"]))

    def _frame(
        self, index: int, capture: tuple[Sequence[object], Sequence[object]]
    ) -> tuple[RadioTensor, dict[str, torch.Tensor]]:
        record = self.records[index]
        if not hasattr(self, "_rows"):
            self.metadata_rows()
        pkl_path: Path = record["pkl_path"]
        frame: int = record["frame"]
        hori_frames, vert_frames = capture
        if not 0 <= frame < len(hori_frames):
            raise ValueError(
                f"{pkl_path}: annotated frame {frame} out of range for {len(hori_frames)} frames"
            )
        hori = np.asarray(hori_frames[frame], dtype=np.complex64)
        vert = np.asarray(vert_frames[frame], dtype=np.complex64)
        if hori.shape != _EXPECTED_MAP_SHAPE or vert.shape != _EXPECTED_MAP_SHAPE:
            raise ValueError(
                f"{pkl_path} frame {frame}: expected hori/vert shape {_EXPECTED_MAP_SHAPE}, "
                f"got hori={hori.shape}, vert={vert.shape}"
            )
        if (
            not np.isfinite(hori.real).all()
            or not np.isfinite(hori.imag).all()
            or not np.isfinite(vert.real).all()
            or not np.isfinite(vert.imag).all()
        ):
            raise ValueError(f"{pkl_path} frame {frame}: non-finite complex64 radar map values")
        values = np.ascontiguousarray(np.stack([hori, vert], axis=-1), dtype=np.complex64)
        metadata = SignalMetadata(
            modality="mmwave",
            reader_id="hupr/radar_map",
            capture_device="IWR1843Boost",
            extra={
                **self._rows[index],
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
            },
        )
        metadata.set_coord("range", np.arange(DEFAULT_RANGE_BINS, dtype=np.int64), unit="range_bin")
        metadata.set_coord(
            "azimuth", np.arange(DEFAULT_AZIMUTH_BINS, dtype=np.int64), unit="azimuth_bin"
        )
        metadata.set_coord(
            "elevation", np.arange(DEFAULT_ELEVATION_BINS, dtype=np.int64), unit="elevation_bin"
        )
        metadata.set_coord("view", np.asarray(VIEW_NAMES))
        signal = RadioTensor(
            torch.from_numpy(values),
            axis_schema=AxisSchema(("range", "azimuth", "elevation", "view")),
            metadata=metadata,
        )
        return signal, {
            "joints": torch.from_numpy(record["joints"].copy()),
            "bbox": torch.from_numpy(record["bbox"].copy()),
        }


__all__ = [
    "DEFAULT_AZIMUTH_BINS",
    "DEFAULT_ELEVATION_BINS",
    "DEFAULT_NUM_ADC_SAMPLES",
    "DEFAULT_NUM_CHIRPS_PER_FRAME",
    "DEFAULT_NUM_LANES",
    "DEFAULT_NUM_RX",
    "DEFAULT_RANGE_BINS",
    "VIEW_NAMES",
    "VIEW_TO_INDEX",
    "HuPRRadarMapPoseDataset",
    "HuPRRawPoseDataset",
    "_RadarMapUnpickler",
    "decode_iwr1843_adc",
    "decode_iwr1843_adc_segment",
    "infer_num_frames",
]
