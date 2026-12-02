"""Activity segments from the authors' original OPERAnet UWB CSV release."""

from __future__ import annotations

import csv
import re
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from typing import TypedDict

import numpy as np
from torch.utils.data import Dataset

from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.io.tensor import RadioTensor, SignalMetadata

from .common import (
    ACTIVITY_LABELS,
    DATASET_ID,
    UWB_SYSTEMS,
    _operanet_rf_profile,
    _optional_profile_float,
    task_activity_labels,
)


class _UWBSegment(TypedDict):
    system_id: str
    taps: int
    path: Path
    identity: tuple[str, ...]
    link: tuple[str, str]
    rows: list[int]
    timestamps: list[str]
    offsets: list[int]
    fields: tuple[str, ...]
    source_signature: tuple[int, int]


_TAPS_BY_SYSTEM = {"uwb1": 35, "uwb2": 50}


def source_files(root: Path, system_id: str) -> list[Path]:
    """Locate only publisher-named experiment files for one UWB system."""
    pattern = re.compile(rf"{re.escape(system_id)}_exp[0-9]+\.csv")
    return sorted(
        path for path in root.rglob(f"{system_id}_exp*.csv") if pattern.fullmatch(path.name)
    )


def _row_ranges(positions: list[int]) -> list[list[int]]:
    """Losslessly compress ordered row identities as Python range triples."""
    result = []
    start = previous = positions[0]
    step = None
    for position in positions[1:]:
        gap = position - previous
        if step is None:
            step = gap
        elif gap != step:
            result.append([start, previous + step, step])
            start, step = position, None
        previous = position
    result.append([start, previous + (step or 1), step or 1])
    return result


def _resolve_uwb_systems(
    system_id: str | None,
    systems: Sequence[str] | None,
) -> tuple[str, ...]:
    if system_id is not None and systems is not None:
        raise ValueError("Pass either system_id or systems, not both.")
    if system_id is not None:
        requested: tuple[str, ...] = (str(system_id).strip(),)
    elif systems is not None:
        requested = tuple(str(item).strip() for item in systems)
    else:
        requested = UWB_SYSTEMS
    if not requested:
        raise ValueError("OPERAnet UWB requires at least one system_id.")
    invalid = [name for name in requested if name not in _TAPS_BY_SYSTEM]
    if invalid:
        raise ValueError(
            f"Unsupported OPERAnet UWB system_id(s): {invalid!r}. "
            f"Expected subset of {list(UWB_SYSTEMS)}."
        )
    return tuple(dict.fromkeys(requested))


class OfficialUWBDataset(Dataset[tuple[RadioTensor, int]]):
    """Read contiguous activity runs for each directed radio link.

    One sample contains consecutive packets with the same source activity,
    person and room on one directed link in one experiment file. Packet order
    is preserved. Time and CIR tap coordinates remain indices: timestamps are
    retained verbatim and no uniform sampling rate or distance is inferred.
    CIR values retain the publisher-stored complex values without additional normalization.
    """

    def __init__(
        self,
        root: Path,
        system_id: str | None = None,
        *,
        systems: Sequence[str] | None = None,
        variant: str = "full",
        representation: str = "raw_cir",
        task: str = "activity",
        labels: Sequence[str] | None = None,
    ):
        self.root = Path(root)
        self.variant = str(variant)
        self.representation = str(representation)
        self.task = str(task)
        requested_systems = _resolve_uwb_systems(system_id, systems)

        self._rf_by_system: dict[str, tuple[float | None, float | None]] = {}
        for sys_name in requested_systems:
            rf_profile = _operanet_rf_profile(sys_name)
            self._rf_by_system[sys_name] = (
                _optional_profile_float(rf_profile, "center_freq_hz"),
                _optional_profile_float(rf_profile, "bandwidth_hz"),
            )

        task_labels = task_activity_labels(self.task)
        known_labels = set(ACTIVITY_LABELS)
        self.label_mapping = {name: index for index, name in enumerate(task_labels)}
        requested_labels = set(self.label_mapping) if labels is None else set(labels)
        unknown_requested = requested_labels - set(self.label_mapping)
        if unknown_requested:
            raise ValueError(
                f"Unsupported OPERAnet activity selection: {sorted(unknown_requested)}"
            )

        self.samples: list[_UWBSegment] = []
        activity_counts: Counter[str] = Counter()
        source_inventory: list[dict[str, object]] = []
        observed_systems: list[str] = []
        total_files = 0

        for sys_name in requested_systems:
            taps = _TAPS_BY_SYSTEM[sys_name]
            files = source_files(self.root, sys_name)
            if not files:
                continue
            observed_systems.append(sys_name)
            total_files += len(files)
            for path in files:
                active: dict[tuple[str, str], _UWBSegment] = {}
                file_activity_counts: Counter[str] = Counter()
                with path.open("rb") as stream:
                    # Binary offsets avoid text tell-cookie reconstruction per packet;
                    # csv still parses quoted commas and multiline UTF-8 records.
                    reader = csv.DictReader(
                        line.decode("utf-8-sig") for line in iter(stream.readline, b"")
                    )
                    required = {"activity", "person_id", "room_no", "tx_id", "rx_id", "timestamp"}
                    required.update(f"cir{i}" for i in range(1, taps + 1))
                    if not required.issubset(reader.fieldnames or []):
                        raise ValueError(
                            "Missing official UWB CSV columns: "
                            f"{sorted(required - set(reader.fieldnames or []))}"
                        )
                    fields = tuple(reader.fieldnames or ())
                    source_stat = path.stat()
                    source_signature = (source_stat.st_size, source_stat.st_mtime_ns)
                    position = -1
                    while True:
                        offset = stream.tell()
                        try:
                            row = next(reader)
                        except StopIteration:
                            break
                        position += 1
                        identity = tuple(
                            row[name].strip() for name in ("activity", "person_id", "room_no")
                        )
                        activity_counts[identity[0]] += 1
                        file_activity_counts[identity[0]] += 1
                        if not identity[0] or (
                            identity[0] in known_labels and any(not value for value in identity)
                        ):
                            raise ValueError(
                                "Missing UWB activity or person/room "
                                f"annotation: {path}:{position + 2}"
                            )
                        link = (row["tx_id"].strip(), row["rx_id"].strip())
                        current = active.get(link)
                        if current is None or current["identity"] != identity:
                            current = {
                                "system_id": sys_name,
                                "taps": taps,
                                "path": path,
                                "identity": identity,
                                "link": link,
                                "rows": [],
                                "timestamps": [],
                                "offsets": [],
                                "fields": fields,
                                "source_signature": source_signature,
                            }
                            active[link] = current
                            self.samples.append(current)
                        current["rows"].append(position)
                        current["timestamps"].append(row["timestamp"])
                        current["offsets"].append(offset)
                source_inventory.append(
                    {
                        "system_id": sys_name,
                        "relative_path": path.relative_to(self.root).as_posix(),
                        "packet_count": position + 1,
                        "activity_packet_counts": dict(sorted(file_activity_counts.items())),
                    }
                )

        if total_files == 0:
            raise FileNotFoundError(
                f"No official OPERAnet UWB CSV files found under {self.root} "
                f"for systems={list(requested_systems)!r}."
            )

        selected, excluded = [], []
        excluded_packets = 0
        for sample in self.samples:
            activity = sample["identity"][0]
            sys_name = sample["system_id"]
            if activity in requested_labels:
                selected.append(sample)
            else:
                excluded_packets += len(sample["rows"])
                excluded.append(
                    self._source_annotation(
                        sample,
                        reason=(
                            "background_not_noactivity"
                            if activity == "background"
                            else "crowd_counting_outside_activity_task"
                            if sample["path"].stem == f"{sys_name}_exp028"
                            and re.fullmatch(r"[1-6]_persons_tag_leftarm", activity)
                            else "unrecognized_source_activity"
                            if activity not in known_labels
                            else "not_in_requested_labels"
                        ),
                    )
                )
        self.samples = selected
        if not self.samples:
            raise ValueError(
                "No seven-class OPERAnet activity segments found; "
                f"source annotation packet counts: {dict(sorted(activity_counts.items()))}"
            )

        self.systems = tuple(observed_systems)
        if len(self.systems) == 1:
            self.center_freq, self.bandwidth = self._rf_by_system[self.systems[0]]
        else:
            self.center_freq, self.bandwidth = None, None

        self.dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=("uwb",),
            name="OPERAnet",
            sample_count=len(self.samples),
            users=sorted({str(sample["identity"][1]) for sample in self.samples}),
            gestures=list(self.label_mapping),
            center_freq=self.center_freq,
            bandwidth=self.bandwidth,
            extra={
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "systems": list(self.systems),
                "source_layout": "official_csv",
                "sample_unit": "directed_link_activity_run",
                "activity_task_labels": list(self.label_mapping),
                "annotation_policy": (
                    "exact_seven_class_activity_labels; other "
                    "source annotations retained for inspection"
                ),
                "annotation_source": "https://www.nature.com/articles/s41597-022-01573-2",
                "task_protocol": (
                    "framework_six_actions_plus_noactivity; not the "
                    "author six-action WiFi/Kinect/PWR baseline"
                ),
                "source_activity_packet_counts": dict(sorted(activity_counts.items())),
                "source_file_inventory": source_inventory,
                "excluded_source_annotation_count": len(excluded),
                "excluded_source_packet_count": excluded_packets,
                "excluded_source_annotations": excluded,
            },
        )

    def _source_annotation(self, sample: _UWBSegment, *, reason: str) -> dict[str, object]:
        """Preserve non-task source runs as inspectable annotations, never targets."""
        activity, person, room = sample["identity"]
        relative = sample["path"].relative_to(self.root).as_posix()
        return {
            "source_id": (
                f"{relative}|tx={sample['link'][0]}|rx={sample['link'][1]}|row={sample['rows'][0]}"
            ),
            "system_id": sample["system_id"],
            "relative_path": relative,
            "activity": activity,
            "raw_activity_annotation": activity,
            "person_id": person,
            "room_no": room,
            "tx_id": sample["link"][0],
            "rx_id": sample["link"][1],
            "source_row_ranges": _row_ranges(sample["rows"]),
            "source_row_range_encoding": "start_stop_step; stop exclusive; zero-based data rows",
            "source_timestamp_start": sample["timestamps"][0],
            "source_timestamp_end": sample["timestamps"][-1],
            "time_length": len(sample["rows"]),
            "excluded_reason": reason,
        }

    def __len__(self) -> int:
        """Return the number of source-defined samples."""
        return len(self.samples)

    def get_label_mapping(self) -> dict[str, int]:
        """Return source label names mapped to stable integer targets."""
        return dict(self.label_mapping)

    def get_labels(self) -> list[int]:
        """Return targets aligned with the source sample index."""
        return [self.label_mapping[s["identity"][0]] for s in self.samples]

    def get_sample_id(self, index: int) -> str:
        """Return the stable sample identifier at dataset position ``index``."""
        return str(self._metadata_row(index)["sample_id"])

    def get_group_id(self, index: int) -> str:
        """Return the acquisition-group identifier at dataset position ``index``."""
        sample = self.samples[index]
        _, person, _ = sample["identity"]
        relative = sample["path"].relative_to(self.root).as_posix()
        return f"{relative}|person={person}"

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return source identities and label provenance without decoding signals."""
        return [self._metadata_row(index) for index in range(len(self.samples))]

    def _metadata_row(self, index: int) -> dict[str, object]:
        """Describe one sample without copying unrelated source row lists."""
        sample = self.samples[index]
        activity, person, room = sample["identity"]
        relative = sample["path"].relative_to(self.root).as_posix()
        return {
            "sample_id": (
                f"{relative}|tx={sample['link'][0]}|rx={sample['link'][1]}|row={sample['rows'][0]}"
            ),
            "system_id": sample["system_id"],
            "room_no": room,
            "person_id": person,
            "exp_id": sample["path"].stem,
            "tx_id": sample["link"][0],
            "rx_id": sample["link"][1],
            "time_length": len(sample["rows"]),
            "cir_taps": sample["taps"],
            "activity": activity,
            "label": self.label_mapping[activity],
            "source_row_indices": list(sample["rows"]),
        }

    def sample_describe_tree(self) -> dict[str, object]:
        """Return metadata-only sample schema without reading CSV files."""
        tap_counts = sorted({int(sample["taps"]) for sample in self.samples})
        tap_shape: int | str = tap_counts[0] if len(tap_counts) == 1 else "variable"
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": self.representation,
                "axes": ["time", "cir_tap"],
                "shape": ["variable", tap_shape],
                "reader_id": "operanet/uwb_csv",
                "systems": list(self.systems),
            },
        }

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        """Decode one indexed signal and return its source-defined target."""
        sample = self.samples[index]
        taps = int(sample["taps"])
        system_id = str(sample["system_id"])
        center_freq, bandwidth = self._rf_by_system[system_id]
        current_stat = sample["path"].stat()
        if (current_stat.st_size, current_stat.st_mtime_ns) != sample["source_signature"]:
            raise ValueError(
                "OPERAnet CSV changed after indexing; reload the dataset to rebuild row offsets."
            )
        values = []
        with sample["path"].open("rb") as stream:
            for offset, timestamp in zip(sample["offsets"], sample["timestamps"], strict=True):
                stream.seek(offset)
                record_reader = csv.reader(
                    line.decode("utf-8-sig") for line in iter(stream.readline, b"")
                )
                fields = next(record_reader)
                while not fields:
                    fields = next(record_reader)
                if len(fields) != len(sample["fields"]):
                    raise ValueError("OPERAnet CSV columns changed after indexing.")
                row = dict(zip(sample["fields"], fields, strict=True))
                identity = tuple(row[name].strip() for name in ("activity", "person_id", "room_no"))
                link = (row["tx_id"].strip(), row["rx_id"].strip())
                if (
                    identity != sample["identity"]
                    or link != sample["link"]
                    or row["timestamp"] != timestamp
                ):
                    raise ValueError("OPERAnet annotations changed after indexing.")
                values.append(
                    [
                        complex(row[f"cir{i}"].strip().replace(" ", "").replace("i", "j"))
                        for i in range(1, taps + 1)
                    ]
                )
        array = np.asarray(values, dtype=np.complex64)
        if array.shape != (len(sample["rows"]), taps) or not np.isfinite(array).all():
            raise ValueError("Invalid or modified OPERAnet CIR segment.")
        metadata_row = self._metadata_row(index)
        signal = RadioTensor.from_tensor(
            array,
            axes=("time", "cir_tap"),
            metadata=SignalMetadata(
                modality="uwb",
                reader_id="operanet/uwb_csv",
                center_freq=center_freq,
                bandwidth=bandwidth,
                extra={
                    **metadata_row,
                    "source_timestamps": sample["timestamps"],
                    "time_unit": "packet_index",
                    "cir_value_unit": "publisher_stored_complex",
                    "tap_unit": "index",
                    "tx_id": sample["link"][0],
                    "rx_id": sample["link"][1],
                },
            ),
        )
        return signal, self.label_mapping[sample["identity"][0]]


__all__ = ["OfficialUWBDataset", "source_files"]
