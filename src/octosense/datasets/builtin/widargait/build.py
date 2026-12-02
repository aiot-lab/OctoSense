"""Builtin assembly entry for the WidarGait dataset definition."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from octosense.core.describe import DescribeNode
from octosense.datasets.base import resolve_dataset_root
from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import (
    get_dataset_binding_payload,
    get_dataset_card,
)
from octosense.datasets.core.manifest import manifest_from_rows
from octosense.datasets.core.member_fields import metadata_int
from octosense.datasets.core.packaged_metadata import (
    acquire_public_or_require_local_root,
    build_snapshot_view,
    read_packaged_parquet,
)
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.datasets.core.task_binding import (
    canonical_task_semantics,
    materialize_dataset_target_schema,
    resolve_dataset_task_binding_payload,
)
from octosense.datasets.views.dataset_view import DatasetView

from .ingest import DATASET_ID, OfficialRawDataset, WidarGaitDataset

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

_METADATA_DIR = Path(__file__).parent / "metadata"
_SOURCE_ISSUES_PATH = Path(__file__).parent / "sources" / "source_issues.json"
_ALLOWED_OPTIONS: frozenset[str] = frozenset()


@lru_cache(maxsize=1)
def _known_empty_source_paths() -> frozenset[str]:
    payload = json.loads(_SOURCE_ISSUES_PATH.read_text(encoding="utf-8"))
    return frozenset(
        str(alias) for entry in payload["entries"] for alias in entry["paths"]
    )


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit WidarGait DatasetView for the requested stream and task."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("WidarGait card is unavailable")

    if request.modalities:
        modality = request.require_single_modality(owner="WidarGait")
    else:
        modality = card.default.modality

    unknown_options = sorted(set(request.options) - _ALLOWED_OPTIONS)
    if unknown_options:
        raise ValueError(f"Unsupported WidarGait options: {', '.join(unknown_options)}")

    variant = request.variant or card.default.variant
    representation = str(request.representation or card.default.representation)
    task = request.task or card.default.task

    resolve_sources(card, variant=variant, modality=modality, representation=representation)

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="WidarGait")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"WidarGait task '{task}'",
    )
    raw_leakage = binding_payload.get("leakage_keys")
    leakage_keys = (
        tuple(str(k) for k in raw_leakage)
        if isinstance(raw_leakage, (list, tuple))
        else None
    )

    csi_params = card.modalities["wifi"].representations["raw_csi"].params
    allow_unknown_frequency = bool(csi_params.get("allow_unknown_frequency", True))

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        raw_rows = read_packaged_parquet(_METADATA_DIR / f"{representation}.parquet")
        known_empty = _known_empty_source_paths()
        rows: list[dict[str, Any]] = []
        for raw_row in raw_rows:
            row = dict(raw_row)
            row["label_name"] = f"user{row['user_id']}"
            row["source_status"] = "empty" if str(row["sample_id"]) in known_empty else "present"
            rows.append(row)
        label_mapping = {
            str(row["label_name"]): metadata_int(row["label"])
            for row in sorted(rows, key=lambda item: metadata_int(item["label"]))
        }
        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=("wifi",),
            name="WidarGait",
            sample_count=len(rows),
            users=sorted({metadata_int(row["user_id"]) for row in rows}),
            collection_dates=sorted({str(row["date"]) for row in rows}),
            device_type="IWL5300",
            extra={
                "variant": variant,
                "representation": representation,
                "task": task,
                "source_layout": "official_raw",
                "sample_unit": "receiver_recording",
                "label_source": "README_Gait.pdf page 1 filename user ID",
            },
        )
        sample_describe_node = DescribeNode(
            kind="dataset_sample_schema",
            name="sample",
            fields={
                "dataset": DATASET_ID,
                "modality": "wifi",
                "variant": variant,
                "representation": representation,
                "sample_unit": "receiver_recording",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, 1, 3],
                "reader_id": "wifi/iwl5300",
            },
        )
        return build_snapshot_view(
            dataset_id=DATASET_ID,
            variant=variant,
            rows=rows,
            dataset_metadata=dataset_metadata,
            task_id=task_id,
            acquire_root_fn=lambda: acquire_public_or_require_local_root(
                DATASET_ID,
                variant=variant,
                modalities=("wifi",),
                representation=representation,
                source_root=request.source_root,
            ),
            materialize_dataset_fn=lambda root: WidarGaitDataset(
                root,
                variant=variant,
                representation=representation,
                task=task,
                allow_unknown_frequency=allow_unknown_frequency,
            ),
            label_mapping=label_mapping,
            target_schema=target_schema,
            sample_describe_node=sample_describe_node,
            leakage_keys=leakage_keys,
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    dataset = OfficialRawDataset(
        dataset_root,
        variant=variant,
        representation=representation,
        task=task,
        allow_unknown_frequency=allow_unknown_frequency,
    )
    metadata_rows = dataset.metadata_rows()
    manifest = manifest_from_rows(metadata_rows, dataset_id=DATASET_ID, variant=variant)
    return DatasetView(
        dataset,
        list(range(len(dataset))),
        dataset_id=DATASET_ID,
        variant=variant,
        split="all",
        task_id=task_id,
        label_mapping=dataset.get_label_mapping(),
        target_schema=target_schema,
        dataset_metadata=dataset.dataset_metadata,
        metadata_rows=metadata_rows,
        _manifest=manifest,
    )


__all__ = [
    "DATASET_ID",
    "OfficialRawDataset",
    "WidarGaitDataset",
    "build_population",
]
