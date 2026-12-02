"""Builtin assembly entry for the Widar3 dataset definition."""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
    task_vocabulary_labels,
)
from octosense.datasets.views.dataset_view import DatasetView

from .ingest import DATASET_ID, Widar3Dataset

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


def _sample_describe_node(representation: str) -> dict[str, object]:
    if representation == "bvp":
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


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit Widar3 DatasetView for the requested variant/representation/task."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("Widar3 card is unavailable")

    if request.modalities:
        modality = request.require_single_modality(owner="Widar3")
    else:
        modality = card.default.modality

    unknown_options = sorted(set(request.options) - _ALLOWED_OPTIONS)
    if unknown_options:
        raise ValueError(f"Unsupported Widar3 options: {', '.join(unknown_options)}")

    variant = request.variant or card.default.variant
    representation = str(request.representation or card.default.representation)
    task = request.task or card.default.task

    # Validate stream compatibility against card before touching dataset_root
    sources = resolve_sources(
        card, variant=variant, modality=modality, representation=representation
    )

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="Widar3")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"Widar3 task '{task}'",
    )
    raw_leakage = binding_payload.get("leakage_keys")
    leakage_keys = (
        tuple(str(k) for k in raw_leakage)
        if isinstance(raw_leakage, (list, tuple))
        else None
    )

    csi_params = card.modalities["wifi"].representations["raw_csi"].params
    channel = int(csi_params.get("channel", 165))

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        names = task_vocabulary_labels(task_binding, owner=f"Widar3 task '{task}'")
        label_mapping = {str(name): index for index, name in enumerate(names)}
        full_binding = (
            task_binding
            if task == "gesture22"
            else get_dataset_binding_payload(
                DATASET_ID,
                binding_kind="task",
                binding_id="gesture22",
            )
        )
        full_labels = task_vocabulary_labels(full_binding, owner="Widar3 task 'gesture22'")
        allowed_dates: set[str] | None = None
        if representation == "raw_csi":
            allowed_dates = {
                str(src.extra["date"]) for src in sources if src.extra.get("date") is not None
            }

        raw_rows = read_packaged_parquet(_METADATA_DIR / f"{representation}.parquet")
        known_empty = _known_empty_source_paths()
        projected_rows: list[dict[str, Any]] = []
        for row in raw_rows:
            if allowed_dates is not None and str(row["date"]) not in allowed_dates:
                continue
            label_name = str(full_labels[metadata_int(row["label"])])
            if label_name not in label_mapping:
                continue
            updated = dict(row)
            updated["label"] = label_mapping[label_name]
            updated["label_name"] = label_name
            updated["session_id"] = f"{row['date']}|room={row['room_id']}"
            updated["source_status"] = "empty" if str(row["sample_id"]) in known_empty else None
            if representation == "bvp":
                updated["rx_id"] = None
            projected_rows.append(updated)

        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=("wifi",),
            name="Widar3",
            sample_count=len(projected_rows),
            users=sorted({metadata_int(row["subject_id"]) for row in projected_rows}),
            gestures=list(label_mapping),
            rooms=sorted({metadata_int(row["room_id"]) for row in projected_rows}),
            collection_dates=sorted({str(row["date"]) for row in projected_rows}),
            device_type="IWL5300",
            extra={
                "variant": variant,
                "task": task,
                "representation": representation,
                "reader_channel": channel,
                "metadata_source": "widar3/sources/metas.csv",
                "observed_gestures": sorted(
                    {str(row["label_name"]) for row in projected_rows}
                ),
                "missing_gestures": sorted(
                    set(label_mapping) - {str(row["label_name"]) for row in projected_rows}
                ),
            },
        )
        return build_snapshot_view(
            dataset_id=DATASET_ID,
            variant=variant,
            rows=projected_rows,
            dataset_metadata=dataset_metadata,
            task_id=task_id,
            acquire_root_fn=lambda: acquire_public_or_require_local_root(
                DATASET_ID,
                variant=variant,
                modalities=("wifi",),
                representation=representation,
                source_root=request.source_root,
            ),
            materialize_dataset_fn=lambda root: Widar3Dataset(
                root,
                channel=channel,
                variant=variant,
                representation=representation,
                task=task,
            ),
            label_mapping=label_mapping,
            target_schema=target_schema,
            sample_describe_node=_sample_describe_node(representation),
            leakage_keys=leakage_keys,
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    dataset = Widar3Dataset(
        dataset_root,
        channel=channel,
        variant=variant,
        representation=representation,
        task=task,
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
    "Widar3Dataset",
    "build_population",
]
