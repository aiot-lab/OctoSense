"""Raw-directory population dataset for WidarGait (original Intel 5300 CSI)."""

from __future__ import annotations

import re
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

from torch.utils.data import Dataset

from octosense.core.describe import DescribeNode
from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import get_dataset_card, list_dataset_binding_ids
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.datasets.core.source_issues import SourceIssueIndex
from octosense.io import readers
from octosense.io.tensor import RadioTensor

if TYPE_CHECKING:
    from octosense.io.readers.wifi.iwl5300.reader import IWL5300Reader

DATASET_ID = "widargait"
TASK_ID = "gait/identification"
TASK_BINDING = "gait-identification"

_PACKAGED_SOURCE_ISSUES = Path(__file__).parent / "sources" / "source_issues.json"
_FILENAME_PATTERN = re.compile(
    r"user(?P<user>\d+)-(?P<track>\d+)-(?P<repeat>\d+)-r(?P<rx>\d+)\.dat"
)
_DATE_DIR_PATTERN = re.compile(r"\d{8}(?:_sup)?")


class OfficialRawDataset(Dataset[tuple[RadioTensor, int]]):
    """Index publisher ``userN-track-repeat-rX.dat`` captures by filename identity.

    A sample is one complete Intel 5300 recording from one receiver. Identity
    labels are the author's user IDs; numeric targets are ``user_id - 1``.
    No private validity list, denoising, segmentation or benchmark split is used.
    """

    def __init__(
        self,
        root: str | Path,
        *,
        variant: str = "full",
        representation: str = "raw_csi",
        task: str = TASK_BINDING,
        allow_unknown_frequency: bool = True,
    ) -> None:
        if root is None:
            raise ValueError("WidarGait requires an explicit dataset root path.")

        card = get_dataset_card(DATASET_ID)
        if card is None:
            raise RuntimeError("WidarGait card is unavailable")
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
        self.root = Path(root)
        if (self.root / "CSI").is_dir():
            self.root = self.root / "CSI"

        self.rows: list[dict[str, object]] = []
        self._paths: list[Path] = []
        self._group_ids: list[str] = []
        issues = SourceIssueIndex(_PACKAGED_SOURCE_ISSUES)
        seen: set[str] = set()
        for path in sorted(self.root.rglob("*.dat")):
            match = _FILENAME_PATTERN.fullmatch(path.name)
            if not match:
                raise ValueError(f"Invalid WidarGait recording filename: {path.name}")
            values = {key: int(value) for key, value in match.groupdict().items()}
            if (
                any(value < 1 for value in values.values())
                or values["user"] > 11
                or values["track"] > 6
                or values["rx"] > 6
            ):
                raise ValueError(f"Invalid WidarGait recording identity: {path.name}")
            date = next(
                (
                    part
                    for part in (*path.relative_to(self.root).parts, self.root.name)
                    if _DATE_DIR_PATTERN.fullmatch(part)
                ),
                None,
            )
            if date is None:
                raise ValueError(f"Keep the publisher's date directory for {path.name}.")
            date = date[:8]
            sample_id = f"{date}/user{values['user']}/{path.name}"
            if sample_id in seen:
                raise ValueError(f"Duplicate WidarGait source identity: {sample_id}")
            seen.add(sample_id)
            self._paths.append(path)
            self._group_ids.append(
                f"{date}|user={values['user']}|track={values['track']}|repeat={values['repeat']}"
            )
            self.rows.append(
                {
                    "sample_id": sample_id,
                    **issues.metadata([(sample_id, path)], sizes=[path.stat().st_size]),
                    "date": date,
                    "user_id": values["user"],
                    "track_id": values["track"],
                    "rep_id": values["repeat"],
                    "direction": "forward" if values["repeat"] % 2 else "reverse",
                    "rx_id": values["rx"],
                    "label_name": f"user{values['user']}",
                    "label": values["user"] - 1,
                }
            )
        if not self.rows:
            raise ValueError("No original userN-track-repeat-rX.dat gait recordings found.")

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
            name="WidarGait",
            sample_count=len(self.rows),
            users=sorted({metadata_int(row["user_id"]) for row in self.rows}),
            collection_dates=sorted({str(row["date"]) for row in self.rows}),
            device_type="IWL5300",
            extra={
                "variant": self.variant,
                "representation": self.representation,
                "task": self.task,
                "source_layout": "official_raw",
                "sample_unit": "receiver_recording",
                "label_source": "README_Gait.pdf page 1 filename user ID",
            },
        )

    def __len__(self) -> int:
        """Return the number of source-defined samples."""
        return len(self.rows)

    def metadata_rows(self) -> list[dict[str, object]]:
        """Return source identities and label provenance without decoding signals."""
        return [dict(row) for row in self.rows]

    def sample_descriptors(self) -> list[dict[str, object]]:
        """Expose original identities without decoding sample payloads."""
        return self.metadata_rows()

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
                "sample_unit": "receiver_recording",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, 1, 3],
                "reader_id": "wifi/iwl5300",
            },
        )

    def get_label_mapping(self) -> dict[str, int]:
        """Return source label names mapped to stable integer targets."""
        return {
            str(row["label_name"]): metadata_int(row["label"])
            for row in sorted(self.rows, key=lambda item: metadata_int(item["label"]))
        }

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
        if row["source_bytes"] == 0:
            raise ValueError(f"Empty official WidarGait recording: {row['sample_id']}")
        signal = self.reader.read(self._paths[index])
        signal.metadata.extra.update(row)
        return signal, metadata_int(row["label"])


WidarGaitDataset = OfficialRawDataset


def load_widargait_dataset(root: str | Path, **kwargs: Any) -> OfficialRawDataset:
    """Construct the original-source WidarGait dataset owner."""
    return OfficialRawDataset(root, **kwargs)


__all__ = [
    "DATASET_ID",
    "TASK_BINDING",
    "TASK_ID",
    "OfficialRawDataset",
    "WidarGaitDataset",
    "load_widargait_dataset",
]
