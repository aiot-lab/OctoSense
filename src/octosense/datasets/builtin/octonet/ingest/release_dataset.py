"""Whole-record FMCW views for explicitly indexed OctoNet releases."""

from __future__ import annotations

import copy
import hashlib
import json
import pickle
import re
from datetime import datetime, timedelta, timezone
from io import BufferedReader
from pathlib import Path

import numpy as np
import torch
from numpy.typing import NDArray
from torch.utils.data import Dataset

from octosense.datasets.audit.availability import InspectionResult, InspectorSpec
from octosense.datasets.base import validate_allow_unsafe_pickle
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

from .labels import activity_label_mapping, require_known_activities
from .release_index import (
    FMCW_TOKENS,
    SCHEMA_VERSION,
    ManifestEntry,
    ReleaseManifest,
    parse_release_file,
)

type DecodedFrames = tuple[list[NDArray[np.float32]], list[str]]


class SourceUnpickler(pickle.Unpickler):
    """Decode NumPy and datetime source values without arbitrary global imports."""

    def find_class(self, module: str, name: str) -> object:
        """Resolve only explicitly permitted NumPy and datetime constructors."""
        allowed: dict[tuple[str, str], object] = {
            ("datetime", "datetime"): datetime,
            ("datetime", "timedelta"): timedelta,
            ("datetime", "timezone"): timezone,
            ("numpy", "dtype"): np.dtype,
            ("numpy", "ndarray"): np.ndarray,
            ("builtins", "complex"): complex,
        }
        numpy_core = np._core if hasattr(np, "_core") else np.core
        for prefix in ("numpy.core.multiarray", "numpy._core.multiarray"):
            allowed[(prefix, "_reconstruct")] = numpy_core.multiarray._reconstruct
            allowed[(prefix, "scalar")] = numpy_core.multiarray.scalar
        for prefix in ("numpy.core.numeric", "numpy._core.numeric"):
            allowed[(prefix, "_frombuffer")] = numpy_core.numeric._frombuffer
        if (module, name) not in allowed:
            raise pickle.UnpicklingError(f"Unsupported source global: {module}.{name}")
        return allowed[(module, name)]


def decode_frames(path: Path) -> DecodedFrames:
    """Decode an explicitly trusted EOF pickle stream, retaining source times.

    Reject malformed frames instead of substituting time or silently truncating.
    Drop entire points with nonfinite coordinates or velocity.
    Preserve frame order and timestamps, including frames left without points.
    Empty point sets are legal; an empty record is not.
    """
    with path.open("rb") as stream:
        return _decode_frame_stream(stream)


def _decode_frame_stream(stream: BufferedReader) -> DecodedFrames:
    """Decode frames using one finite-point mask across the four output point fields.

    Unused fields such as intensity do not affect the four-feature signal.
    Structural errors and finite values outside float32 range remain errors.
    """
    records = []
    while stream.peek(1):
        try:
            records.append(SourceUnpickler(stream).load())
        except EOFError as exc:
            raise ValueError("Truncated pickle record") from exc
    if len(records) == 1 and isinstance(records[0], list):
        records = records[0]
    frames, times = [], []
    for record in records:
        if not isinstance(record, dict):
            raise ValueError("Expected timestamp/data record")
        timestamp, data = record.get("timestamp"), record.get("data")
        if not isinstance(timestamp, (str, datetime)) or not str(timestamp).strip():
            raise ValueError("Missing or invalid source timestamp")
        if not isinstance(data, dict) or not all(k in data for k in ("x", "y", "z", "velocity")):
            raise ValueError("Missing point-cloud fields")
        fields = ("x", "y", "z", "velocity")
        arrays = [np.asarray(data[k]) for k in fields]
        if any(a.ndim != 1 or a.dtype.kind not in "iuf" for a in arrays):
            raise ValueError("Point fields must be numeric vectors")
        if len({len(a) for a in arrays}) != 1:
            raise ValueError("Point field lengths differ")
        valid = np.logical_and.reduce([np.isfinite(array) for array in arrays])
        with np.errstate(over="ignore", invalid="ignore"):
            points = np.stack([array[valid] for array in arrays[:4]], axis=-1).astype(np.float32)
        if not np.isfinite(points).all():
            raise ValueError("Finite point fields exceed float32 range")
        frames.append(points)
        if isinstance(timestamp, str):
            try:
                datetime.fromisoformat(timestamp)
            except ValueError:
                datetime.strptime(timestamp, "%Y-%m-%d %H.%M.%S.%f")
        times.append(timestamp.isoformat() if isinstance(timestamp, datetime) else timestamp)
    if not frames:
        raise ValueError("Record contains no frames")
    return frames, times


class ReleaseDataset(Dataset[tuple[RadioTensor, int]]):
    """Load one unsynchronized whole-record sample per complete filename group.

    Args:
        root (Path): Dataset directory containing indexed relative source paths.
        index_path (str | None): Relative index path, or an absolute path within root.
        allow_unsafe_pickle (bool): Explicit consent to decode trusted source pickle.
            The decoder still rejects globals outside NumPy and datetime; this
            restriction does not make arbitrary untrusted pickle files safe.
    """

    def __init__(
        self,
        root: Path,
        index_path: str | None,
        allow_unsafe_pickle: bool = False,
        *,
        _index_payload: ReleaseManifest | None = None,
    ):
        """Read the release index and validate complete selected node groups."""
        self.allow_unsafe_pickle = validate_allow_unsafe_pickle(allow_unsafe_pickle)
        self.root = Path(root).resolve()
        if _index_payload is None:
            if index_path is None:
                raise ValueError("Release index path is required")
            index = Path(index_path)
            index = index if index.is_absolute() else self.root / index
            if not index.resolve().is_relative_to(self.root):
                raise ValueError("Release index must be inside the dataset root")
            payload: ReleaseManifest = json.loads(index.read_text(encoding="utf-8"))
        else:
            payload = copy.deepcopy(_index_payload)
        if payload.get("schema_version") != SCHEMA_VERSION:
            raise ValueError("Unsupported OctoNet release index schema")
        self.revision = payload.get("revision", "")
        if not re.fullmatch("[0-9a-f]{40}", self.revision):
            raise ValueError("Release revision must be a full commit SHA")
        self.repository = payload.get("repository")
        if self.repository != "hku-aiot/OctoNet":
            raise ValueError("Unsupported OctoNet source repository")
        selection = payload["selection"]
        nodes = list(selection["node_ids"])
        if any(not isinstance(node, int) or isinstance(node, bool) or node <= 0 for node in nodes):
            raise ValueError("Release node IDs must be positive integers")
        self.nodes = sorted(nodes)
        self.activities = list(selection["activities"])
        if not self.nodes or len(set(self.nodes)) != len(self.nodes):
            raise ValueError("Release nodes must be nonempty and unique")
        if not self.activities or len(set(self.activities)) != len(self.activities):
            raise ValueError("Release activities must be nonempty and unique")
        require_known_activities(self.activities)
        self.mapping = activity_label_mapping()
        groups: dict[tuple[str, str, str, str, str], dict[int, ManifestEntry]] = {}
        seen: set[str] = set()
        for entry in payload["files"]:
            item = parse_release_file(entry["path"], entry["size_bytes"])
            if item.path in seen:
                raise ValueError("Duplicate release path")
            seen.add(item.path)
            if any(entry.get(k) != v for k, v in item.to_dict().items()):
                raise ValueError("Release entry disagrees with its filename")
            self._resolve(item.path)
            if (
                item.source_modality_token not in FMCW_TOKENS
                or item.node_id not in self.nodes
                or item.activity not in self.activities
            ):
                raise ValueError("Release entry is outside the selected FMCW contract")
            if item.user_id not in set(map(str, selection["users"])) or item.scene_id not in set(
                map(str, selection["scenes"])
            ):
                raise ValueError("Release entry is outside the selected source cohort")
            if not re.fullmatch("[0-9a-f]{64}", entry.get("sha256", "")):
                raise ValueError("Release file requires a SHA-256 digest")
            key = (item.scene_id, item.user_id, item.activity, item.trial_id, item.timestamp)
            group = groups.setdefault(key, {})
            if item.node_id in group:
                raise ValueError("Duplicate node in filename group")
            group[item.node_id] = entry
        self.groups = []
        self.rows: list[dict[str, object]] = []
        for key, group in sorted(groups.items()):
            if set(group) != set(self.nodes):
                raise ValueError("Incomplete node coverage in filename group")
            entries = [group[node] for node in self.nodes]
            identity = json.dumps([self.repository, self.revision, key, sorted(self.nodes)])
            sid = "octonet:record:" + hashlib.sha256(identity.encode()).hexdigest()
            self.rows.append(
                {
                    "sample_id": sid,
                    "source_user_id": key[1],
                    "trial_id": key[3],
                    "source_filename_timestamp": key[4],
                    "label": self.mapping[key[2]],
                    "activity": key[2],
                }
            )
            self.groups.append(entries)
        if not self.groups:
            raise ValueError("Release index contains no records")
        for selector, members, observed in (
            ("activities", selection["activities"], {key[2] for key in groups}),
            ("users", selection["users"], {key[1] for key in groups}),
            ("scenes", selection["scenes"], {key[0] for key in groups}),
        ):
            declared = set(map(str, members))
            if observed != declared:
                raise ValueError(
                    f"Release selection {selector} does not match observed records; "
                    f"missing={sorted(declared - observed)}, "
                    f"unexpected={sorted(observed - declared)}"
                )
        self._dataset_metadata = builtin_dataset_metadata(
            "octonet",
            name="OctoNet record files",
            sample_count=len(self.groups),
            modalities=("mmwave",),
            gestures=self.activities,
            extra={"source_revision": self.revision},
        )

    def _resolve(self, relative: str) -> Path:
        path = (self.root / relative).resolve()
        if not path.is_relative_to(self.root):
            raise ValueError("Release source path escapes dataset root")
        return path

    def _decode(self, entries: list[ManifestEntry]) -> list[DecodedFrames]:
        if self.allow_unsafe_pickle is not True:
            raise ValueError("Trusted release pickle requires allow_unsafe_pickle=True")
        decoded = []
        for entry in entries:
            path = self._resolve(entry["path"])
            if path.stat().st_size != entry["size_bytes"]:
                raise ValueError("Release source size mismatch")
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != entry["sha256"]:
                    raise ValueError("Release source digest mismatch")
                stream.seek(0)
                decoded.append(_decode_frame_stream(stream))
        return decoded

    def __len__(self) -> int:
        """Return the number of complete filename groups, not files or frames."""
        return len(self.groups)

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        """Decode one indexed node group and return its padded signal and label."""
        decoded = self._decode(self.groups[index])
        frame_counts = [len(frames) for frames, _ in decoded]
        point_counts = [[len(frame) for frame in frames] for frames, _ in decoded]
        max_points = max((n for counts in point_counts for n in counts), default=0)
        if not max_points:
            raise ValueError("Record has no observed points")
        values = np.zeros((len(self.nodes), max(frame_counts), max_points, 4), np.float32)
        for n, (frames, _) in enumerate(decoded):
            for t, frame in enumerate(frames):
                values[n, t, : len(frame)] = frame
        extra = {
            **self.rows[index],
            "feature_names": ["x", "y", "z", "velocity"],
            "representation": "fmcw_point_cloud",
            "source_modality_tokens": [
                entry["source_modality_token"] for entry in self.groups[index]
            ],
            "node_frame_counts": frame_counts,
            "node_point_counts": point_counts,
            "source_timestamps": [times for _, times in decoded],
            "time_alignment": "ordinal_per_node_not_synchronized",
            "padding_rule": "frame_and_point_prefix_counts",
            "point_filter": "finite_xyz_velocity",
            "point_count_scope": "retained_after_finite_filter",
        }
        signal = RadioTensor(
            torch.from_numpy(values),
            AxisSchema(("node", "time", "point", "feature")),
            SignalMetadata(modality="mmwave", reader_id="octonet/fmcw_tutorial", extra=extra),
        )
        return signal, metadata_int(self.rows[index]["label"])

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        """Return source-level metadata without assigning physical subjects."""
        return self._dataset_metadata

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return one metadata row per whole record without decoding payloads."""
        return copy.deepcopy(self.rows)

    def get_labels(self) -> list[int]:
        """Return targets in stable record order."""
        return [metadata_int(row["label"]) for row in self.rows]

    def get_label_mapping(self) -> dict[str, int]:
        """Return the explicit activity-to-target mapping."""
        return dict(self.mapping)

    def get_sample_id(self, index: int) -> str:
        """Return the stable sample identifier at dataset position ``index``."""
        return str(self.rows[index]["sample_id"])

    def get_group_id(self, index: int) -> str:
        """Return the group identifier at dataset position ``index``."""
        return str(self.rows[index]["sample_id"])

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading capture files."""
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": "point_cloud",
                "sensor": "fmcw",
                "axes": ["node", "time", "point", "feature"],
                "shape": [len(self.nodes), "variable", "variable", 4],
                "reader_id": "octonet/fmcw_tutorial",
            },
        }

    def modality_audit_paths(self, index: int) -> dict[str, Path]:
        """Return an anchor used to locate the entire indexed node group."""
        return {"mmwave": self._resolve(self.groups[index][0]["path"])}

    def _inspect_record_group(self, anchor: Path) -> InspectionResult:
        """Validate every indexed node behind a sample anchor."""
        entries = next((g for g in self.groups if self._resolve(g[0]["path"]) == anchor), None)
        if entries is None:
            return InspectionResult("invalid", "Unknown record-group anchor")
        try:
            decoded = self._decode(entries)
            if not any(len(frame) for frames, _ in decoded for frame in frames):
                raise ValueError("Record has no observed points")
        except FileNotFoundError:
            return InspectionResult("missing", "A required node source file is missing")
        except (ValueError, TypeError, pickle.UnpicklingError, EOFError) as exc:
            return InspectionResult("invalid", str(exc))
        except OSError as exc:
            return InspectionResult("error", str(exc))
        return InspectionResult(
            "available",
            "All node files match hashes and timestamp/point schema after finite-point filtering; "
            "synchronization and physical units not checked",
        )

    def modality_audit_inspectors(self) -> dict[str, InspectorSpec]:
        """Return a stable group inspector without claiming anchor content scope."""
        return {
            "mmwave": InspectorSpec(
                self._inspect_record_group, "octonet-whole-record-node-group", "2"
            )
        }


__all__ = [
    "ReleaseDataset",
    "SourceUnpickler",
    "_decode_frame_stream",
    "decode_frames",
]
