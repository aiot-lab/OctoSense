"""Shared parsing, BVP header inspection, and raw-directory dataset for Widar3."""

from __future__ import annotations

import copy
import csv
import hashlib
import json
import os
import re
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch
from scipy.io import loadmat

from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import get_dataset_binding_payload, get_dataset_card
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.datasets.core.source_issues import SourceIssueIndex, _strip_urls
from octosense.datasets.core.task_binding import task_vocabulary_labels
from octosense.io import readers as io_readers
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

if TYPE_CHECKING:
    from octosense.io.readers.wifi.iwl5300.reader import IWL5300Reader

DATASET_ID = "widar3"
_PACKAGED_SOURCES_DIR = Path(__file__).parent / "sources"
_BVP_ISSUES_PATH = _PACKAGED_SOURCES_DIR / "bvp_observation_issues.json"
_PACKAGED_METAS_CSV = _PACKAGED_SOURCES_DIR / "metas.csv"
_PACKAGED_SOURCE_ISSUES = _PACKAGED_SOURCES_DIR / "source_issues.json"


@lru_cache(maxsize=1)
def _bvp_observation_issues() -> dict[str, dict[str, Any]]:
    """Index independently parsed publisher MAT zero-observation sources."""
    payload = json.loads(_BVP_ISSUES_PATH.read_text(encoding="utf-8"))
    return {identity: entry for entry in payload["entries"] for identity in entry["paths"]}


@lru_cache(maxsize=65536)
def _bvp_header_observation(path: str, size: int, mtime_ns: int) -> dict[str, Any]:
    """Read MAT variable headers only; cache within an unchanged source snapshot."""
    if size == 0:
        return {
            "source_payload_status": "empty_container",
            "source_array_shape": None,
            "source_observation_status": "empty",
            "source_observation_count": 0,
        }
    from scipy.io import whosmat

    try:
        variables = {name: (shape, kind) for name, shape, kind in whosmat(path)}
    except Exception as error:
        return {
            "source_payload_status": "header_unreadable",
            "source_array_shape": None,
            "source_observation_status": "uninspected",
            "source_observation_count": None,
            "source_header_error": type(error).__name__,
        }
    if "velocity_spectrum_ro" not in variables:
        return {
            "source_payload_status": "missing_variable",
            "source_array_shape": None,
            "source_observation_status": "uninspected",
            "source_observation_count": None,
        }
    shape, mat_class = variables["velocity_spectrum_ro"]
    count = (
        1 if shape == (20, 20) else shape[2] if len(shape) == 3 and shape[:2] == (20, 20) else None
    )
    return {
        "source_array_shape": list(shape),
        "source_mat_class": mat_class,
        "source_observation_count": count,
        "source_observation_status": (
            "uninspected" if count is None else "empty" if count == 0 else "present"
        ),
        "source_payload_status": (
            "invalid_shape"
            if count is None
            else "zero_observations"
            if count == 0
            else "observations_present"
        ),
        "source_shape_normalization": "implicit_trailing_singleton"
        if shape == (20, 20)
        else "none",
    }


def bvp_source_metadata(
    identity: str,
    path: Path,
    issues: SourceIssueIndex,
    *,
    source_stat: os.stat_result | None = None,
) -> dict[str, Any]:
    """Attach container byte stats and MAT header observations for one BVP file."""
    info = source_stat if source_stat is not None else path.stat()
    result = issues.metadata([(identity, path)], sizes=[info.st_size])
    result.update(
        copy.deepcopy(_bvp_header_observation(str(path.resolve()), info.st_size, info.st_mtime_ns))
    )
    result["upstream_observation_status"] = "not_recorded"
    result["upstream_observation_evidence"] = []
    issue = _bvp_observation_issues().get(identity)
    if issue is not None:
        digest = (
            hashlib.sha256(path.read_bytes()).hexdigest()
            if info.st_size == issue["container_size_bytes"]
            else None
        )
        matches = digest == issue["payload_sha256"]
        result["source_payload_sha256"] = digest
        result["upstream_observation_status"] = (
            "empty" if matches else "recorded_empty_local_mismatch"
        )
        sanitized_issue = _strip_urls(issue)
        issue_fields = sanitized_issue if isinstance(sanitized_issue, dict) else {}
        result["upstream_observation_evidence"] = [
            {
                **issue_fields,
                "source_identity": identity,
                "local_matches_recorded_payload": matches,
            }
        ]
    return result


def parse_widar3_capture_filename(
    filename: str | Path,
    *,
    gesture_map: dict[int, str],
) -> dict[str, object]:
    """Parse Widar3-style raw capture filenames into machine-readable fields."""
    stem = Path(filename).stem
    tokens = stem.split("-")
    if len(tokens) not in {5, 6}:
        raise ValueError(f"Unexpected Widar3 filename format: {Path(filename).name}")

    try:
        user_id = int(tokens[0].replace("user", ""))
        gesture_id = int(tokens[1])
        rx_id = int(tokens[-1].replace("r", ""))
    except ValueError as exc:
        raise ValueError(f"Cannot parse Widar3 filename: {Path(filename).name}") from exc

    parsed: dict[str, object] = {
        "sample_id": stem,
        "user_id": user_id,
        "gesture_id": gesture_id,
        "gesture_name": gesture_map.get(gesture_id, f"Unknown-{gesture_id}"),
        "rx_id": rx_id,
    }
    if len(tokens) == 5:
        parsed["filename_variant"] = "canonical"
        parsed["orientation"] = int(tokens[2])
        parsed["trial"] = int(tokens[3])
        return parsed

    parsed["filename_variant"] = "capture"
    parsed["location_id"] = int(tokens[2])
    parsed["orientation_id"] = int(tokens[3])
    parsed["repeat_id"] = int(tokens[4])
    return parsed


class Widar3Dataset:
    """Enumerate official Widar3 CSI or BVP files for one (variant, representation, task)."""

    def __init__(
        self,
        root: str | Path,
        *,
        channel: int = 165,
        variant: str = "full",
        representation: str = "raw_csi",
        task: str = "gesture22",
    ) -> None:
        card = get_dataset_card(DATASET_ID)
        if card is None:
            raise RuntimeError("Widar3 card is unavailable")
        sources = resolve_sources(
            card,
            variant=variant,
            modality="wifi",
            representation=representation,
        )
        self.variant = variant
        self.representation = representation
        self.task = task
        self.root = Path(root)

        allowed_dates: set[str] | None = None
        if representation == "raw_csi":
            allowed_dates = {
                str(src.extra["date"]) for src in sources if src.extra.get("date") is not None
            }

        binding = get_dataset_binding_payload(
            DATASET_ID,
            binding_kind="task",
            binding_id=task,
        )
        names = task_vocabulary_labels(binding, owner=f"Widar3 task '{task}'")
        self.label_mapping = {str(name): index for index, name in enumerate(names)}
        full_binding = (
            binding
            if task == "gesture22"
            else get_dataset_binding_payload(
                DATASET_ID,
                binding_kind="task",
                binding_id="gesture22",
            )
        )
        known_gestures = set(task_vocabulary_labels(full_binding, owner="Widar3 task 'gesture22'"))

        mappings: dict[tuple[str, int, int], list[tuple[int, str, int]]] = {}
        metadata_path = self.root / "metas.csv"
        if not metadata_path.is_file():
            metadata_path = _PACKAGED_METAS_CSV
        with metadata_path.open(encoding="utf-8") as handle:
            for line, raw in enumerate(csv.DictReader(handle, delimiter="|"), start=2):
                row = {key.strip(): value.strip() for key, value in raw.items()}
                date, room = row["file"], metadata_int(row["room"])
                users = [
                    int(value.strip().removeprefix("User")) for value in row["user"].split(",")
                ]
                seen: set[int] = set()
                for entry in row["gesture_list"].split(";"):
                    if not entry.strip():
                        continue
                    number_str, name = entry.split(":", 1)
                    number, name = int(number_str.strip()), name.strip()
                    if number in seen or not name:
                        raise ValueError(f"Ambiguous/empty gesture metadata at metas.csv:{line}")
                    seen.add(number)
                    for user in users:
                        mappings.setdefault((date, user, number), []).append((room, name, line))

        raw_root = self.root / ("CSI" if representation == "raw_csi" else "BVP")
        if not raw_root.is_dir():
            raise FileNotFoundError(f"Widar3 official source directory not found: {raw_root}")

        self.rows: list[dict[str, object]] = []
        self._source_paths: list[str] = []
        self._group_ids: list[str] = []
        issues = SourceIssueIndex(_PACKAGED_SOURCE_ISSUES)
        expected_suffix = ".dat" if representation == "raw_csi" else ".mat"
        for path in sorted(raw_root.rglob("*")):
            if not path.is_file() or path.suffix.lower() != expected_suffix:
                continue
            relative = path.relative_to(self.root).as_posix()
            parts = Path(relative).parts
            if representation == "raw_csi":
                if len(parts) != 4 or not parts[1].isdigit() or len(parts[1]) != 8:
                    raise ValueError(f"Unrecognized Widar3 raw path: {relative}")
                date = parts[1]
                if allowed_dates is not None and date not in allowed_dates:
                    continue
                parsed = parse_widar3_capture_filename(path.name, gesture_map={})
                user, gesture = metadata_int(parsed["user_id"]), metadata_int(parsed["gesture_id"])
                if parts[2] != f"user{user}":
                    raise ValueError(f"Filename/directory user mismatch: {relative}")
            else:
                tokens = path.stem.split("-")
                if len(tokens) < 5:
                    raise ValueError(f"Official BVP filename must be id-a-b-c-d.mat: {relative}")
                user, gesture, location, orientation, repeat = (
                    int(token.removeprefix("user")) for token in tokens[:5]
                )
                parsed = {
                    "location_id": location,
                    "orientation_id": orientation,
                    "repeat_id": repeat,
                }
                dates = {
                    match
                    for part in parts[:-1]
                    for match in re.findall(r"(?<![0-9])20[0-9]{6}(?![0-9])", part)
                }
                if not dates:
                    dates = {key[0] for key in mappings if key[1:] == (user, gesture)}
                if len(dates) != 1:
                    raise ValueError(
                        f"BVP source date is ambiguous for {relative}; "
                        "preserve its YYYYMMDD directory"
                    )
                date = dates.pop()

            candidates = mappings.get((date, user, gesture), [])
            if len(candidates) != 1:
                raise ValueError(
                    f"Expected one source metadata mapping for {relative}; got {candidates!r}"
                )
            room, name, _metadata_line = candidates[0]
            if name not in self.label_mapping:
                if name in known_gestures:
                    continue
                raise ValueError(f"Undeclared source gesture {name!r} for {relative}")

            self._source_paths.append(str(path))
            self._group_ids.append(
                str(
                    Path(relative).with_name(
                        path.stem.rsplit("-", 1)[0]
                        if representation == "raw_csi"
                        else "-".join(path.stem.split("-")[:5])
                    )
                )
            )
            self.rows.append(
                {
                    **(
                        issues.metadata([(relative, path)])
                        if representation == "raw_csi"
                        else bvp_source_metadata(relative, path, issues)
                    ),
                    "sample_id": relative,
                    "date": date,
                    "room_id": room,
                    "subject_id": user,
                    "session_id": f"{date}|room={room}",
                    "gesture_id": gesture,
                    "location": parsed.get("location_id"),
                    "orientation": parsed.get("orientation", parsed.get("orientation_id")),
                    "repeat_id": parsed.get("trial", parsed.get("repeat_id")),
                    "rx_id": parsed.get("rx_id"),
                    "label": self.label_mapping[name],
                    "gesture_name": name,
                }
            )

        if not self.rows:
            raise FileNotFoundError(
                f"No official {representation} source files found under {raw_root} "
                f"for variant={variant!r}, task={task!r}"
            )

        self.reader: IWL5300Reader | None = (
            cast("IWL5300Reader", io_readers.load("wifi/iwl5300", channel=channel))
            if representation == "raw_csi"
            else None
        )
        self.dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=("wifi",),
            name="Widar3",
            sample_count=len(self.rows),
            users=sorted({metadata_int(row["subject_id"]) for row in self.rows}),
            gestures=list(self.label_mapping),
            rooms=sorted({metadata_int(row["room_id"]) for row in self.rows}),
            collection_dates=sorted({str(row["date"]) for row in self.rows}),
            device_type="IWL5300",
            extra={
                "variant": variant,
                "task": task,
                "representation": representation,
                "reader_channel": channel,
                "metadata_source": str(metadata_path),
                "observed_gestures": sorted({str(row["gesture_name"]) for row in self.rows}),
                "missing_gestures": sorted(
                    set(self.label_mapping) - {str(row["gesture_name"]) for row in self.rows}
                ),
            },
        )

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        row = self.rows[index]
        source_path = self._source_paths[index]
        if self.representation == "raw_csi":
            assert self.reader is not None
            signal = self.reader.read(source_path)
        else:
            payload = loadmat(source_path)
            if "velocity_spectrum_ro" not in payload:
                raise ValueError(
                    f"Official BVP is missing velocity_spectrum_ro: {row['sample_id']}"
                )
            values = np.asarray(payload["velocity_spectrum_ro"])
            # MATLAB omits trailing singleton dimensions. The official 20x20xT
            # BVP format therefore stores a single timestamp as exact 20x20.
            if values.shape == (20, 20):
                values = values[..., np.newaxis]
            if values.ndim != 3 or values.shape[:2] != (20, 20) or values.shape[2] == 0:
                raise ValueError(
                    f"Official BVP requires [20,20,T>0], got {values.shape}: {row['sample_id']}"
                )
            if (
                not np.issubdtype(values.dtype, np.number)
                or np.iscomplexobj(values)
                or not np.isfinite(values).all()
            ):
                raise ValueError(
                    f"Official BVP requires finite real numeric values: {row['sample_id']}"
                )
            signal = RadioTensor(
                torch.from_numpy(values.copy()),
                AxisSchema(("velocity_x_bin", "velocity_y_bin", "time_bin")),
                SignalMetadata(modality="wifi", reader_id="widar3/bvp"),
            )
            signal.validate()
        signal.metadata.extra.update(
            source_path=source_path,
            source_identity_path=row["sample_id"],
            representation=self.representation,
        )
        return signal, metadata_int(row["label"])

    def metadata_rows(self) -> list[dict[str, object]]:
        return [dict(row) for row in self.rows]

    def get_label_mapping(self) -> dict[str, int]:
        return dict(self.label_mapping)

    def get_sample_id(self, index: int) -> str:
        return str(self.rows[index]["sample_id"])

    def get_group_id(self, index: int) -> str:
        return self._group_ids[index]

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading capture files."""
        if self.representation == "bvp":
            return {
                "kind": "dataset_sample_schema",
                "name": "sample",
                "fields": {
                    "representation": "bvp",
                    "axes": ["velocity_x_bin", "velocity_y_bin", "time_bin"],
                    "shape": [20, 20, "variable"],
                    "reader_id": "widar3/bvp",
                },
            }
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": "raw_csi",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, 1, 3],
                "reader_id": "wifi/iwl5300",
            },
        }


__all__ = [
    "DATASET_ID",
    "Widar3Dataset",
    "bvp_source_metadata",
    "parse_widar3_capture_filename",
]
