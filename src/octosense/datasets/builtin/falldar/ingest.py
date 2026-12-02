"""Raw-directory population dataset for FallDar (original Intel 5300 CSI)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from torch.utils.data import Dataset

from octosense.core.describe import DescribeNode
from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import (
    get_dataset_binding_payload,
    get_dataset_card,
    list_dataset_binding_ids,
)
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.packaged_metadata import require_gated_local_source
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.datasets.core.task_binding import task_vocabulary_labels
from octosense.io import readers
from octosense.io.tensor import RadioTensor

if TYPE_CHECKING:
    from octosense.io.readers.wifi.iwl5300.reader import IWL5300Reader

DATASET_ID = "falldar"
TASK_ID = "classification/activity"
TASK_BINDING = "fall-detection"

_PACKAGED_OFFICIAL_LABELS = Path(__file__).parent / "sources" / "official_labels.json"
_FILENAME_PATTERN = re.compile(r"(?P<user>[^-]+)-(?P<activity>\d+)-(?P<repeat>\d+)(?:-r)?\.dat")


class OfficialRawDataset(Dataset[tuple[RadioTensor, int]]):
    """Read complete raw captures with versioned author activity-index labels.

    Targets are ``nonfall=0`` and ``fall=1``. The date and second filename token
    select an activity in the source document; the third token is a repetition,
    never a receiver ID. Unknown or crossed-out source activities are not labeled.
    """

    def __init__(
        self,
        root: str | Path | None,
        *,
        variant: str = "full",
        representation: str = "raw_csi",
        task: str = TASK_BINDING,
        allow_unknown_frequency: bool = True,
    ) -> None:
        self.root = require_gated_local_source(
            DATASET_ID,
            root,
            representation=representation,
        )

        card = get_dataset_card(DATASET_ID)
        if card is None:
            raise RuntimeError("FallDar card is unavailable")
        resolve_sources(
            card,
            variant=variant,
            modality="wifi",
            representation=representation,
        )
        supported_tasks = list_dataset_binding_ids(DATASET_ID, binding_kind="task")
        if task not in supported_tasks:
            raise ValueError(
                f"Unsupported task {task!r} for dataset {DATASET_ID!r}. "
                f"Supported tasks: {list(supported_tasks)}"
            )

        self.variant = variant
        self.representation = representation
        self.task = task

        binding = get_dataset_binding_payload(
            DATASET_ID,
            binding_kind="task",
            binding_id=task,
        )
        vocab_labels = task_vocabulary_labels(binding, owner=f"FallDar task '{task}'")
        self._label_mapping = {str(name): index for index, name in enumerate(vocab_labels)}

        labels = json.loads(_PACKAGED_OFFICIAL_LABELS.read_text(encoding="utf-8"))
        raw_root = self.root / "dat"
        if not raw_root.is_dir():
            raise FileNotFoundError("Extract the author's raw DAT archive into the dat/ directory.")

        self.rows: list[dict[str, object]] = []
        self._paths: list[Path] = []
        self._group_ids: list[str] = []
        self._label_provenance: list[dict[str, object]] = []
        excluded: list[dict[str, object]] = []
        source_paths = sorted(raw_root.rglob("*.dat"))
        for path in source_paths:
            relative = path.relative_to(self.root).as_posix()
            match = _FILENAME_PATTERN.fullmatch(path.name)
            date = path.parent.name
            if not match:
                excluded.append({"relative_path": relative, "reason": "unrecognized_filename"})
                continue
            activity = int(match["activity"])
            contract = labels["dates"].get(date, {})
            names = [name for name in self._label_mapping if activity in contract.get(name, [])]
            if not names:
                excluded.append(
                    {"relative_path": relative, "reason": "no_published_activity_label"}
                )
                continue
            name = names[0]
            if path.stat().st_size == 0:
                excluded.append(
                    {"relative_path": relative, "reason": "empty_source_file", "label_name": name}
                )
                continue
            self._paths.append(path)
            self._group_ids.append(f"{date}|user={match['user']}|activity={activity}")
            self._label_provenance.append(
                {
                    "label_source": labels["source_document"],
                    "label_source_page": contract["page"],
                    "label_source_sha256": labels["source_document_sha256"],
                }
            )
            self.rows.append(
                {
                    "sample_id": relative,
                    "date": date,
                    "user_name": match["user"],
                    "clip_index": activity,
                    "repeat_id": int(match["repeat"]),
                    "label_name": name,
                    "label": self._label_mapping[name],
                }
            )
        if not self.rows:
            raise ValueError(
                "No original FallDar DAT recordings with documented activity labels found."
            )

        self.reader: IWL5300Reader = cast(
            "IWL5300Reader",
            readers.load(
                "wifi/iwl5300",
                allow_unknown_frequency=allow_unknown_frequency,
            ),
        )
        self.dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=("wifi",),
            name="FallDar",
            sample_count=len(self.rows),
            gestures=list(self._label_mapping),
            collection_dates=sorted({str(row["date"]) for row in self.rows}),
            device_type="IWL5300",
            center_freq=None,
            bandwidth=20_000_000.0,
            nominal_sample_rate=1000.0,
            extra={
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "source_layout": "official_raw",
                "sample_unit": "recording",
                "label_source": labels["source_document"],
                "source_file_count": len(source_paths),
                "excluded_file_count": len(excluded),
                "excluded_files": excluded,
                "frequency_source": "unknown",
                "bandwidth_source": "Intel 5300 packet rate flags",
            },
        )

    def __len__(self) -> int:
        """Return the number of source-defined samples."""
        return len(self.rows)

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return source identities and label provenance without decoding signals."""
        return [dict(row) for row in self.rows]

    def sample_describe_tree(self) -> DescribeNode:
        """Describe source axes without opening any signal file."""
        return DescribeNode(
            kind="dataset_sample_schema",
            name="sample",
            fields={
                "dataset": DATASET_ID,
                "modality": "wifi",
                "variant": self.variant,
                "representation": self.representation,
                "sample_unit": "recording",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, 1, 3],
                "reader_id": "wifi/iwl5300",
            },
        )

    def get_label_mapping(self) -> dict[str, int]:
        """Return source label names mapped to stable integer targets."""
        return dict(self._label_mapping)

    def get_labels(self) -> list[int]:
        """Return targets aligned with the source sample index."""
        return [metadata_int(row["label"]) for row in self.rows]

    def get_sample_id(self, index: int) -> str:
        """Return the stable sample identifier at dataset position ``index``."""
        return str(self.rows[index]["sample_id"])

    def get_group_id(self, index: int) -> str:
        """Return the acquisition group identifier at dataset position ``index``."""
        return self._group_ids[index]

    def __getitem__(self, index: int) -> tuple[RadioTensor, int]:
        """Decode one indexed signal and return its source-defined target."""
        row = self.rows[index]
        signal = self.reader.read(self._paths[index])
        signal.metadata.extra.update(row)
        signal.metadata.extra.update(self._label_provenance[index])
        return signal, metadata_int(row["label"])


FallDarDataset = OfficialRawDataset


def load_falldar_dataset(root: str | Path | None, **kwargs: Any) -> OfficialRawDataset:
    """Construct the original-source FallDar dataset owner."""
    return OfficialRawDataset(root, **kwargs)


__all__ = [
    "DATASET_ID",
    "TASK_BINDING",
    "TASK_ID",
    "FallDarDataset",
    "OfficialRawDataset",
    "load_falldar_dataset",
]
