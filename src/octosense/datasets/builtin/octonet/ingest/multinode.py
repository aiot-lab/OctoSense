"""Source-faithful multi-node OctoNet segment dataset.

This surface intentionally preserves OctoNet's DataSelector cohort rule: after
filtering users and activities, sorted ``(user_id, activity)`` groups use their
first CSV row only.  A group becomes a sample source only when every requested
node has a usable path; missing nodes are retained in diagnostics, never padded
into the formal cohort.
"""

from __future__ import annotations

import ast
import csv
import json
import os
import pickle
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, TypedDict

import numpy as np
import torch
from torch.utils.data import Dataset

from octosense.datasets.base import require_pickle_trust, validate_allow_unsafe_pickle
from octosense.datasets.core.schema import DatasetMetadata, builtin_dataset_metadata
from octosense.datasets.core.source_issues import SourceIssueIndex
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

from .labels import activity_label_mapping, require_known_activities
from .wifi import (
    _default_subject_mapping,
    _octonet_metadata_path,
    _octonet_source_selection,
    _require_octonet_columns,
    _resolve_octonet_csv_user_id,
    _resolve_octonet_pinned_source_alias,
    _resolve_octonet_source_user_id,
    _resolve_octonet_subject_id,
)

TIMESTAMP_FORMAT = "%Y-%m-%d %H.%M.%S.%f"


class _CohortDiagnostic(TypedDict):
    user_id: int
    activity: str
    source_row_index: int
    duplicate_record_count: int
    missing_nodes: list[int]
    complete_nodes: bool
    upstream_empty_nodes: list[int]
    upstream_empty_source_paths: list[str]


@dataclass(frozen=True)
class OctonetMultiNodeSample:
    """Describe one activity window across an ordered set of Octonet nodes.

    Attributes:
        sample_id (str): Stable source-sample identity.
        row_index (int): Position in the source annotation table.
        user_id (int): Source user or experiment identifier.
        activity (str): Source activity name.
        modality (str): Selected dataset modality.
        paths (tuple[str, ...]): Per-node paths in the configured node order.
        start (str): Inclusive source window boundary.
        end (str): Exclusive source window boundary.
        segment_index (int): Window identifier within the source record.
        subject_id (int): Physical subject identity when available.
    """

    sample_id: str
    row_index: int
    user_id: int
    activity: str
    modality: str
    paths: tuple[str, ...]
    start: str
    end: str
    segment_index: int
    subject_id: int

    def group_id(self) -> str:
        """Return the acquisition identity used to group related samples for splitting."""
        return f"user={self.user_id}|activity={self.activity}|row={self.row_index}"


def _path(root: Path, value: str) -> Path:
    p = Path(value)
    candidate = p if p.is_absolute() else root / p
    return _resolve_octonet_pinned_source_alias(root, value, candidate)


def _parse_boundaries(value: object) -> list[datetime]:
    parsed = ast.literal_eval(str(value))
    if not isinstance(parsed, (list, tuple)):
        raise ValueError("cut_timestamps must be list")
    return [datetime.strptime(str(x), TIMESTAMP_FORMAT) for x in parsed]


def _timestamp(value: object) -> datetime:
    if isinstance(value, datetime):
        return value
    return datetime.strptime(str(value), TIMESTAMP_FORMAT)


_MMWAVE_FEATURE_KEYS = ("x", "y", "z", "velocity")


def _read_pickle(path: Path) -> list[object]:
    """Mirror source load_data_from_pickle: append every pickle object until EOF."""
    records = []
    with path.open("rb") as h:
        while h.peek(1):
            try:
                records.append(pickle.load(h))
            except Exception as exc:
                raise ValueError(f"Truncated or corrupt OctoNet pickle {path}: {exc}") from exc
    return records[0] if len(records) == 1 and isinstance(records[0], list) else records


def _records(payload: Any) -> list[tuple[object, object]]:
    """Flatten OctoNet source list records, including timestamp/data lists."""
    if isinstance(payload, dict):
        return list(payload.items())
    if not isinstance(payload, list):
        raise ValueError(
            f"OctoNet multinode payload must be a dict or list of frame dicts, "
            f"got {type(payload).__name__}"
        )
    records: list[tuple[object, object]] = []
    for index, entry in enumerate(payload):
        if not isinstance(entry, dict):
            raise ValueError(
                f"OctoNet multinode payload entry at index {index} must be a dict, "
                f"got {type(entry).__name__}"
            )
        timestamp, data = entry.get("timestamp"), entry.get("data")
        if isinstance(timestamp, list):
            if not isinstance(data, (list, np.ndarray)) or len(timestamp) != len(data):
                raise ValueError("OctoNet timestamp/data frame counts must match")
            records.extend(zip(timestamp, data, strict=True))
        else:
            records.append((timestamp, data))
    return records


def _select_wifi(payload: Any, start: datetime, end: datetime) -> np.ndarray:
    frames = []
    for ts, data in _records(payload):
        try:
            t = _timestamp(ts)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unparseable OctoNet Wi-Fi timestamp {ts!r}: {exc}") from exc
        if start <= t < end and data is not None:
            frames.append(np.asarray(data))
    return (
        np.asarray(frames, dtype=np.complex64).reshape((-1, 2, 114))
        if frames
        else np.zeros((0, 2, 114), np.complex64)
    )


def _select_mmwave(payload: Any, start: datetime, end: datetime) -> list[np.ndarray]:
    frames = []
    for ts, data in _records(payload):
        try:
            t = _timestamp(ts)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Unparseable OctoNet mmWave timestamp {ts!r}: {exc}") from exc
        if not start <= t < end:
            continue
        if data is None:
            frames.append(np.zeros((0, 4), np.float32))
            continue
        if not isinstance(data, dict):
            raise ValueError(
                f"OctoNet mmWave frame data must be a dict or None, got {type(data).__name__}"
            )
        present = [k for k in _MMWAVE_FEATURE_KEYS if k in data]
        if not present:
            raw_num_obj = data.get("numObj", 0)
            if raw_num_obj is None:
                num_obj = 0
            elif isinstance(raw_num_obj, bool):
                raise ValueError(f"OctoNet mmWave frame has invalid numObj={raw_num_obj!r}")
            else:
                try:
                    num_obj = int(raw_num_obj)
                except (TypeError, ValueError) as exc:
                    raise ValueError(
                        f"OctoNet mmWave frame has invalid numObj={raw_num_obj!r}"
                    ) from exc
            if num_obj == 0:
                frames.append(np.zeros((0, 4), np.float32))
                continue
            raise ValueError(
                f"OctoNet mmWave frame declares numObj={num_obj} without coordinate keys "
                f"{_MMWAVE_FEATURE_KEYS}"
            )
        if len(present) != len(_MMWAVE_FEATURE_KEYS):
            missing = [k for k in _MMWAVE_FEATURE_KEYS if k not in data]
            raise ValueError(f"OctoNet mmWave frame has partial coordinate keys; missing {missing}")
        lengths = [len(np.asarray(data[k])) for k in _MMWAVE_FEATURE_KEYS]
        if len(set(lengths)) > 1:
            raise ValueError(
                "OctoNet mmWave feature lengths are inconsistent (source np.stack fails)"
            )
        count = lengths[0] if lengths else 0
        frames.append(
            np.stack([np.asarray(data[k]) for k in _MMWAVE_FEATURE_KEYS], axis=-1).astype(
                np.float32
            )
            if count
            else np.zeros((0, 4), np.float32)
        )
    return frames


class OctonetMultiNodeDataset(Dataset[tuple[RadioTensor, int]]):
    """Read aligned Octonet node windows with metadata and optional materialization diagnostics."""

    def __init__(
        self,
        dataset_path: str,
        *,
        modality: str,
        node_ids: list[int],
        users: list[int],
        activities: list[str],
        label_mapping: Mapping[str, int] | None = None,
        target_time: int = 420,
        target_points: int = 150,
        diagnostics_dir: str | None = None,
        subject_id_column: str = "subject_id",
        subject_id_mapping: dict[int, int] | None = None,
        allow_unsafe_pickle: bool = False,
    ):
        """Index multi-node activity windows and configure source identity validation.

        Args:
            dataset_path (str): Local dataset directory. ``None`` uses the registered root resolver.
            modality (str): Signal modality selected from the declared configuration.
            node_ids (list[int]): Acquisition-node identifiers to combine.
            users (list[int]): Subject identities to retain; ``None`` keeps the available subjects.
            activities (list[str]): Activity names to retain.
            label_mapping (Mapping[str, int] | None): Class IDs for the selected activities.
            target_time (int): Time-axis length used to materialize each node.
            target_points (int): Point count used to pad or truncate point-cloud inputs.
            diagnostics_dir (str | None): Optional directory for materialization diagnostics.
            subject_id_column (str): Metadata column identifying the physical subject.
            subject_id_mapping (dict[int, int] | None): Optional mapping from source user
                identifiers to physical subjects.
            allow_unsafe_pickle (bool): Explicit consent to read trusted source recordings.
        """
        self.allow_unsafe_pickle = validate_allow_unsafe_pickle(allow_unsafe_pickle)
        self.dataset_path = Path(dataset_path)
        if not isinstance(subject_id_column, str) or not subject_id_column.strip():
            raise ValueError("OctoNet subject_id_column must be a nonempty column name")
        self.subject_id_column = subject_id_column
        self.subject_id_mapping = _default_subject_mapping(
            self.dataset_path, subject_id_column, subject_id_mapping
        )
        self.subject_id_source = (
            "subject_id_mapping[user_id]"
            if self.subject_id_mapping is not None
            else self.subject_id_column
        )
        self.modality = modality
        self.node_ids = tuple(int(x) for x in node_ids)
        self.target_time = target_time
        self.target_points = target_points
        self.activities = tuple(activities)
        require_known_activities(self.activities)
        self.label_mapping = (
            activity_label_mapping() if label_mapping is None else dict(label_mapping)
        )
        self.diagnostics: list[_CohortDiagnostic] = []
        self.diagnostics_dir = Path(diagnostics_dir) if diagnostics_dir else None
        self._source_issue_index = SourceIssueIndex(
            Path(__file__).parents[1] / "sources" / "source_issues.json"
        )
        self.samples = self._discover(set(users))
        if self.diagnostics_dir is not None:
            self.diagnostics_dir.mkdir(parents=True, exist_ok=True)
            (self.diagnostics_dir / "cohort.json").write_text(json.dumps(self.diagnostics))
        if not self.samples:
            sensor = "fmcw" if self.modality == "mmwave" else self.modality
            path = _octonet_metadata_path(self.dataset_path)
            raise ValueError(
                f"No complete OctoNet multi-node segments matched requested cohort "
                f"for {self.modality} ({sensor}) in {path}"
            )
        self._dataset_metadata = builtin_dataset_metadata(
            "octonet",
            name="OctonetMultiNode",
            sample_count=len(self.samples),
            users=sorted({x.subject_id for x in self.samples if x.subject_id is not None}),
            gestures=list(self.activities),
            modalities=(self.modality,),
            extra={
                "node_ids": list(self.node_ids),
                "diagnostics": self.diagnostics,
                "known_upstream_empty_excluded_source_count": len(
                    {
                        path
                        for item in self.diagnostics
                        for path in item.get("upstream_empty_source_paths", [])
                    }
                ),
                "known_upstream_empty_excluded_recording_count": sum(
                    bool(item.get("upstream_empty_nodes")) for item in self.diagnostics
                ),
                "known_upstream_empty_excluded_source_paths": sorted(
                    {
                        path
                        for item in self.diagnostics
                        for path in item.get("upstream_empty_source_paths", [])
                    }
                ),
                "known_upstream_empty_manifest": "octonet/sources/source_issues.json",
                "row_identity_field": "subject_id",
                "subject_id_source_column": self.subject_id_source,
            },
        )

    def _discover(self, users: set[int]) -> list[OctonetMultiNodeSample]:
        meta = _octonet_metadata_path(self.dataset_path)
        radar_source = "fmcw" if self.modality == "mmwave" else None
        template, _ = _octonet_source_selection(self.modality, radar_source)
        columns = [template.format(node_id=node) for node in self.node_ids]
        with meta.open(encoding="utf-8", errors="replace", newline="") as handle:
            reader = csv.DictReader(handle)
            _require_octonet_columns(reader.fieldnames, columns, meta, self.modality, radar_source)
            rows = [(reader.line_num, row) for row in reader]
        grouped: dict[tuple[int, str], list[int]] = {}
        for idx, (line_number, row) in enumerate(rows):
            u = _resolve_octonet_csv_user_id(row, meta, line_number)
            a = str(row.get("activity", "")).strip()
            if u in users and a in self.activities:
                grouped.setdefault((u, a), []).append(idx)
        samples = []
        for (u, a), group in sorted(grouped.items()):
            row_idx = group[0]
            line_number, row = rows[row_idx]
            subject_id = _resolve_octonet_subject_id(
                row,
                self.subject_id_column,
                path=meta,
                row_number=line_number,
                user_id=u,
                subject_id_mapping=self.subject_id_mapping,
            )
            paths = []
            missing = []
            upstream_empty_nodes = []
            for n, column in zip(self.node_ids, columns, strict=True):
                val = str(row.get(column) or "").strip()
                p = _path(self.dataset_path, val) if val else None
                if p is None or not p.is_file() or p.stat().st_size < 100:
                    state = self._source_issue_index.metadata([(val, p)]) if p is not None else {}
                    if (
                        state.get("source_status") == "empty"
                        and state.get("upstream_source_status") == "empty"
                    ):
                        upstream_empty_nodes.append(n)
                    missing.append(n)
                paths.append(val)
            base: _CohortDiagnostic = {
                "user_id": u,
                "activity": a,
                "source_row_index": row_idx,
                "duplicate_record_count": len(group),
                "missing_nodes": missing,
                "complete_nodes": not missing and not upstream_empty_nodes,
                "upstream_empty_nodes": upstream_empty_nodes,
                "upstream_empty_source_paths": [
                    path
                    for node, path in zip(self.node_ids, paths, strict=True)
                    if node in upstream_empty_nodes
                ],
            }
            self.diagnostics.append(base)
            if missing:
                continue
            try:
                b = _parse_boundaries(row.get("cut_timestamps"))
            except (ValueError, SyntaxError, TypeError) as exc:
                raise ValueError(
                    f"Invalid OctoNet cut_timestamps at {meta}, row {rows[row_idx][0]} "
                    f"(user_id={u}, activity={a!r}): {exc}"
                ) from exc
            # exact source k+2:k+3 interval convention
            for k in range(max(len(b) - 4, 0)):
                start, end = b[k + 2], b[k + 3]
                sid = (
                    f"octonet:v2:{self.modality}:row={row_idx}:seg={k}:"
                    f"start={start.isoformat()}:end={end.isoformat()}"
                )
                samples.append(
                    OctonetMultiNodeSample(
                        sid,
                        row_idx,
                        u,
                        a,
                        self.modality,
                        tuple(paths),
                        start.isoformat(),
                        end.isoformat(),
                        k,
                        subject_id=subject_id,
                    )
                )
        return samples

    def __len__(self) -> int:
        """Return the number of samples exposed by this dataset."""
        return len(self.samples)

    def get_sample_id(self, i: int) -> str:
        """Return the stable sample identifier at dataset position ``idx``."""
        return self.samples[i].sample_id

    def get_group_id(self, i: int) -> str:
        """Return the acquisition-group identifier at dataset position ``idx``."""
        return self.samples[i].group_id()

    def get_labels(self) -> list[int]:
        """Return integer classification targets in dataset order."""
        return [self.label_mapping[x.activity] for x in self.samples]

    def get_label_mapping(self) -> dict[str, int]:
        """Return a copy of the mapping from class names to integer targets."""
        return dict(self.label_mapping)

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return metadata records in dataset order without decoding signal payloads."""
        from octosense.datasets.core.source_issues import SourceIssueIndex

        if not hasattr(self, "_source_issue_index"):
            self._source_issue_index = SourceIssueIndex(
                Path(__file__).parents[1] / "sources" / "source_issues.json"
            )
        return [
            {
                **self._source_issue_index.metadata(
                    [(path, _path(self.dataset_path, path)) for path in x.paths]
                ),
                "sample_index": i,
                "sample_id": x.sample_id,
                "sample_group_id": x.group_id(),
                "user_id": x.user_id,
                "subject_id": x.subject_id,
                "subject_id_source_column": self.subject_id_source,
                "activity": x.activity,
                "label": self.label_mapping[x.activity],
                "source_row_index": x.row_index,
                "segment_index": x.segment_index,
                "node_ids": list(self.node_ids),
                "modality": self.modality,
            }
            for i, x in enumerate(self.samples)
        ]

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        """Return the dataset-level identity, acquisition, and population metadata."""
        return self._dataset_metadata

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading pickle captures."""
        if self.modality == "mmwave":
            return {
                "kind": "dataset_sample_schema",
                "name": "sample",
                "fields": {
                    "representation": "point_cloud",
                    "axes": ["node", "time", "point", "feature"],
                    "shape": [len(self.node_ids), "variable", "variable", 4],
                    "node_ids": list(self.node_ids),
                },
            }
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": "csi",
                "axes": ["node", "time", "rx", "subc"],
                "shape": [len(self.node_ids), "variable", 2, 114],
                "node_ids": list(self.node_ids),
            },
        }

    def _read_checked_payload(self, relative_path: str, user_id: int) -> list[object]:
        path = _path(self.dataset_path, relative_path)
        require_pickle_trust(path, self.allow_unsafe_pickle)
        payload = _read_pickle(path)
        if not payload:
            raise ValueError(f"Empty OctoNet source recording: {relative_path}")
        for record in payload:
            if isinstance(record, dict):
                _resolve_octonet_source_user_id(record.get("user_id"), user_id, path)
        return payload

    def __getitem__(self, i: int) -> tuple[RadioTensor, int]:
        """Read a multi-node window and return its signal and integer activity target.

        Node sequences are zero-padded to the maximum observed length in this
        window. If configured, a diagnostics JSON file is written for the window.
        Wi-Fi axes are ``(node, time, rx, subc)``; mmWave axes are
        ``(node, time, point, feature)``.

        Args:
            i (int): Zero-based sample position.
        """
        s = self.samples[i]
        start = datetime.fromisoformat(s.start)
        end = datetime.fromisoformat(s.end)
        if self.modality == "wifi":
            data = [
                _select_wifi(self._read_checked_payload(p, s.user_id), start, end) for p in s.paths
            ]
            max_t = max([x.shape[0] for x in data] or [0])
            raw = np.zeros((len(data), max_t, 2, 114), np.complex64)
            diagnostics = {
                "node_frame_counts": [int(x.shape[0]) for x in data],
                "padded_timesteps": max(0, self.target_time - max_t),
                "truncated_timesteps": max(0, max_t - self.target_time),
            }
            for j, x in enumerate(data):
                raw[j, : x.shape[0]] = x
            axes = ("node", "time", "rx", "subc")
        else:
            point_sequences = [
                _select_mmwave(self._read_checked_payload(p, s.user_id), start, end)
                for p in s.paths
            ]
            max_t = max([len(x) for x in point_sequences] or [0])
            max_p = max([f.shape[0] for x in point_sequences for f in x] or [0])
            raw = np.zeros((len(point_sequences), max_t, max_p, 4), np.float32)
            empty_mmwave_frame_count = sum(
                1 for seq in point_sequences for f in seq if f.shape[0] == 0
            )
            diagnostics = {
                "node_frame_counts": [int(len(x)) for x in point_sequences],
                "node_point_counts": [[int(f.shape[0]) for f in x] for x in point_sequences],
                "empty_mmwave_frame_count": empty_mmwave_frame_count,
                "padded_timesteps": max(0, self.target_time - max_t),
                "truncated_timesteps": max(0, max_t - self.target_time),
                "padded_points": max(0, self.target_points - max_p),
                "truncated_points": max(0, max_p - self.target_points),
            }
            for j, seq in enumerate(point_sequences):
                for t, f in enumerate(seq):
                    raw[j, t, : f.shape[0]] = f
            if self.diagnostics_dir is not None:
                diagnostics["raw_nonfinite_count_by_node"] = [
                    int((~np.isfinite(x)).sum()) for x in raw
                ]
            axes = ("node", "time", "point", "feature")
        if self.diagnostics_dir is not None:
            path = self.diagnostics_dir / f"{i}.json"
            if not path.exists():
                temporary = path.with_suffix(f".{os.getpid()}.tmp")
                temporary.write_text(
                    json.dumps(
                        {
                            "sample_id": s.sample_id,
                            "node_ids": list(self.node_ids),
                            **diagnostics,
                        }
                    )
                )
                temporary.replace(path)
        return RadioTensor(
            torch.from_numpy(raw),
            AxisSchema(axes),
            SignalMetadata(
                modality=self.modality,
                extra={
                    "representation": (
                        "multinode_fmcw_window"
                        if self.modality == "mmwave"
                        else "multinode_wifi_window"
                    ),
                    "time_alignment": "ordinal_per_node_not_synchronized",
                    **(
                        {
                            "feature_names": ["x", "y", "z", "velocity"],
                            "empty_mmwave_frame_count": empty_mmwave_frame_count,
                        }
                        if self.modality == "mmwave"
                        else {}
                    ),
                    "sample_id": s.sample_id,
                    "user_id": s.user_id,
                    "subject_id": s.subject_id,
                    "subject_id_source_column": self.subject_id_column,
                    "node_ids": list(self.node_ids),
                    "source_window_diagnostics": diagnostics,
                },
            ),
        ), self.label_mapping[s.activity]
