"""Builtin assembly entry for the MM-Fi dataset definition."""

from __future__ import annotations

import os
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

from .ingest import (
    MMFiDataset,
    _mmfi_dataset_instance_name,
    _mmfi_modality_profile,
)

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

DATASET_ID = "mmfi"
_METADATA_DIR = Path(__file__).resolve().parent / "metadata"


def _selected_modality(request: DatasetLoadRequest, *, default_modality: str) -> str:
    if not request.modalities:
        return default_modality
    if len(request.modalities) != 1:
        raise ValueError(
            "MM-Fi supports loading one modality per DatasetView in Phase 2; "
            f"received modalities={list(request.modalities)!r}."
        )
    return str(request.modalities[0]).strip()


def _resolve_request_max_points(request: DatasetLoadRequest) -> int | None:
    payload = getattr(request, "options", None)
    if not isinstance(payload, dict):
        return None
    max_points = payload.get("max_points")
    if max_points is None:
        return None
    resolved = int(max_points)
    if resolved <= 0:
        raise ValueError("MM-Fi dataset options.max_points must be a positive integer.")
    return resolved


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit MM-Fi DatasetView for one modality,
    variant, representation, and task.
    """
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("MM-Fi card is unavailable")

    modality = _selected_modality(request, default_modality=card.default.modality)
    if modality not in card.modalities:
        raise ValueError(
            f"Unsupported modality {modality!r} for dataset '{DATASET_ID}'. "
            f"Supported modalities: {sorted(card.modalities)}"
        )

    variant = request.variant or card.default.variant
    raw_representation = request.representation
    if raw_representation:
        representation = str(raw_representation).strip()
    elif modality == card.default.modality:
        representation = card.default.representation
    else:
        representation = next(iter(card.modalities[modality].representations))
    task = request.task or card.default.task

    resolve_sources(
        card,
        variant=variant,
        modality=modality,
        representation=representation,
    )

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="MM-Fi")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"MM-Fi task '{task}'",
    )
    max_points = _resolve_request_max_points(request)

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        rows = read_packaged_parquet(_METADATA_DIR / f"{modality}.parquet")
        names = list(task_vocabulary_labels(task_binding, owner=f"MM-Fi task '{task}'"))
        label_mapping = {name: index for index, name in enumerate(names)}
        if task != "action27":
            filtered_rows: list[dict[str, Any]] = []
            for row in rows:
                action = str(row["action"])
                if action in label_mapping:
                    updated = dict(row)
                    updated["label"] = int(label_mapping[action])
                    updated["label_name"] = action
                    filtered_rows.append(updated)
            rows = filtered_rows
        else:
            for row in rows:
                row["label_name"] = str(row["action"])

        profile = _mmfi_modality_profile(modality)
        environments = sorted({str(row["environment_id"]) for row in rows})
        rooms = [int(env[1:]) for env in environments if env[1:].isdigit()]
        users = sorted({str(row["subject_id"]) for row in rows})
        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=(modality,),
            name=_mmfi_dataset_instance_name(modality),
            sample_count=len(rows),
            users=users,
            rooms=rooms,
            device_type=profile.device_type,
            center_freq=profile.center_freq_hz,
            bandwidth=profile.bandwidth_hz,
            nominal_sample_rate=profile.nominal_sample_rate_hz,
            variant=variant,
            representation=representation,
            label_names=list(label_mapping),
            task=task,
            extra={
                "environments": environments,
                "max_points": max_points,
            },
        )
        sample_fields: dict[str, object] = {
            "dataset": "MMFi",
            "modality": modality,
            "variant": variant,
            "representation": representation,
            "sample_count": len(rows),
            "reader_id": profile.reader_id,
            "axis_schema": list(profile.axis_schema),
            "coord_units": dict(profile.coord_units),
            "sample_subdir": profile.sample_subdir,
            "signal_modality": profile.signal_modality,
            "materialization": (
                "lazy frame mat read" if modality == "wifi" else "lazy sample directory read"
            ),
        }
        if modality == "wifi":
            sample_fields["shape"] = [3, 114, 10]
        sample_describe_node = DescribeNode(
            kind="dataset_sample_schema",
            name="sample",
            fields=sample_fields,
        )
        return build_snapshot_view(
            dataset_id=DATASET_ID,
            variant=variant,
            rows=rows,
            dataset_metadata=dataset_metadata,
            task_id=task_id,
            label_mapping=label_mapping,
            target_schema=target_schema,
            sample_describe_node=sample_describe_node,
            acquire_root_fn=lambda: acquire_public_or_require_local_root(
                DATASET_ID,
                variant=variant,
                modalities=(modality,),
                representation=representation,
                source_root=request.source_root,
            ),
            materialize_dataset_fn=lambda root: MMFiDataset(
                root,
                modality=modality,
                variant=variant,
                representation=representation,
                task=task,
                max_points=max_points,
            ),
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    dataset = MMFiDataset(
        dataset_root,
        modality=modality,
        variant=variant,
        representation=representation,
        task=task,
        max_points=max_points,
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
    "MMFiDataset",
    "build_population",
]
