"""Builtin assembly entry for the CSI-Bench dataset definition."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING, Any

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
from octosense.datasets.views.dataset_view import DatasetView, deferred_sample_describe_node

from .ingest import (
    CSI_BENCH_WIFI_BANDWIDTH,
    CSI_BENCH_WIFI_CENTER_FREQ,
    CSI_BENCH_WIFI_NOMINAL_SAMPLE_RATE,
    DATASET_ID,
    CSIBenchDataset,
    _csi_bench_reader_id_prefix,
    _csi_bench_signal_profile,
    _require_string,
    _resolve_task_root,
    localization_target_layout,
    resolve_csi_bench_storage_root,
)

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

_METADATA_DIR = Path(__file__).resolve().parent / "metadata"

_COHORT_LABEL_COLUMNS: dict[str, str] = {
    "human-activity-recognition": "label_har",
    "human-identification": "label_hid",
    "proximity-recognition": "label_prox",
}


def _packaged_parquet_path(task: str) -> Path:
    if task in _COHORT_LABEL_COLUMNS:
        return _METADATA_DIR / "human-cohort.parquet"
    return _METADATA_DIR / f"{task}.parquet"


def _snapshot_label_mapping(binding: dict[str, Any]) -> dict[str, int]:
    """Read this task's packaged class mapping from its label metadata."""
    task = binding["binding_id"]
    labels = task_vocabulary_labels(binding, owner=f"CSI-Bench task {task!r}")
    if not labels:
        raise ValueError(f"CSI-Bench task {task!r} must reference a packaged label vocabulary.")
    return {name: index for index, name in enumerate(labels)}


def population_cache_files(request: DatasetLoadRequest) -> tuple[Path, ...]:
    """Track task metadata and split manifests used to materialize a population."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("CSI-Bench card is unavailable")
    task = request.task or card.default.task
    binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        return (_packaged_parquet_path(task),)
    root = resolve_csi_bench_storage_root(
        resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    )
    task_root = _resolve_task_root(root, str(binding["task_name"]))
    return (
        task_root / "metadata" / "sample_metadata.csv",
        task_root / "metadata" / "label_mapping.json",
    )


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit CSI-Bench DatasetView for the requested task."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("CSI-Bench card is unavailable")

    if request.modalities and len(request.modalities) != 1:
        raise ValueError(
            "CSI-Bench loads one modality per view; "
            f"received modalities={list(request.modalities)!r}."
        )
    modality = request.modalities[0] if request.modalities else card.default.modality
    if modality not in card.modalities:
        raise ValueError(
            f"Unsupported modality {modality!r} for CSI-Bench. "
            f"Supported modalities: {sorted(card.modalities)}."
        )

    variant = request.variant or card.default.variant
    representation = str(request.representation or card.default.representation)
    task = request.task or card.default.task

    resolve_sources(card, variant=variant, modality=modality, representation=representation)

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    task_name = str(task_binding.get("task_name") or "").strip()
    if not task_name:
        raise ValueError(f"CSI-Bench task '{task}' must define task_name.")

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        parquet_path = _packaged_parquet_path(task)
        raw_rows = read_packaged_parquet(parquet_path)
        if task == "localization" and raw_rows and isinstance(raw_rows[0].get("label"), list):
            coord_dim = len(raw_rows[0]["label"])
            task_binding = {
                **task_binding,
                "task_id": "localization/position",
                "target_binding": {
                    "source": "metadata_rows",
                    "fields": {"position": "label"},
                    "shape_source": {"position": {"source": "inline", "value": [coord_dim]}},
                },
            }

        binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="CSI-Bench")
        task_id = str(binding_payload["task_id"])
        task_kind, target_kind = canonical_task_semantics(task_id)
        target_schema = materialize_dataset_target_schema(
            binding_payload,
            task_binding=task_binding,
            owner=f"CSI-Bench task '{task}'",
            include_slots_and_leakage=True,
        )

        is_categorical = str(target_kind).strip() == "categorical_label"
        label_mapping = _snapshot_label_mapping(task_binding) if is_categorical else None
        idx_to_label = (
            {idx: name for name, idx in label_mapping.items()}
            if label_mapping is not None
            else {}
        )
        cohort_label_col = _COHORT_LABEL_COLUMNS.get(task)

        clean_rows: list[dict[str, Any]] = []
        for raw_row in raw_rows:
            row = dict(raw_row)
            if cohort_label_col is not None:
                label_value = row[cohort_label_col]
                for col in _COHORT_LABEL_COLUMNS.values():
                    row.pop(col, None)
                row["label"] = label_value
            if is_categorical:
                label_idx = int(row["label"])
                label_name = idx_to_label.get(label_idx)
                if label_name is None:
                    raise ValueError(
                        f"Unknown packaged label index {label_idx} for CSI-Bench task {task!r}."
                    )
                raw_label_name = row.get("label_name")
                if raw_label_name is not None:
                    existing_name = str(raw_label_name).strip()
                    if label_mapping is None or existing_name not in label_mapping:
                        raise ValueError(
                            f"Unknown packaged label_name {existing_name!r} for CSI-Bench "
                            f"task {task!r}."
                        )
                    if label_mapping[existing_name] != label_idx:
                        raise ValueError(
                            f"Packaged label_name {existing_name!r} disagrees with label index "
                            f"{label_idx} for CSI-Bench task {task!r}."
                        )
                row["label_name"] = label_name
                if task == "proximity-recognition":
                    row["distance"] = label_name
            row["subject_id"] = str(row["user"])
            clean_rows.append(row)

        population_ids = frozenset(str(row["sample_id"]) for row in clean_rows)
        users = sorted({str(row["user"]) for row in clean_rows})
        structured_target_kind = (
            "coordinates" if str(target_kind).strip() == "coordinates" else None
        )
        label_shape = target_schema.get("label")
        dataset_local_target_schema: dict[str, object] = (
            {"label": list(label_shape) if isinstance(label_shape, list) else []}
            if structured_target_kind == "coordinates"
            else {}
        )
        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name=f"CSI-Bench {task_name}",
            modalities=("wifi",),
            sample_count=len(clean_rows),
            users=users,
            gestures=sorted(label_mapping.keys()) if label_mapping is not None else [],
            device_type=_require_string(
                _csi_bench_signal_profile(),
                "device_type",
                owner="CSI-Bench schema.yaml signal_profile",
            ),
            center_freq=CSI_BENCH_WIFI_CENTER_FREQ,
            bandwidth=CSI_BENCH_WIFI_BANDWIDTH,
            nominal_sample_rate=CSI_BENCH_WIFI_NOMINAL_SAMPLE_RATE,
            extra={
                "variant": variant,
                "representation": representation,
                "task": task,
                "task_name": task_name,
                "target_kind": structured_target_kind,
                "target_schema": dataset_local_target_schema,
            },
        )
        sample_describe_node = deferred_sample_describe_node(
            schema_source="csi_bench/schema.yaml",
            fields={
                "dataset": DATASET_ID,
                "variant": variant,
                "representation": representation,
                "modality": "wifi",
                "reader_id": _csi_bench_reader_id_prefix(),
            },
        )
        leakage_keys = (
            tuple(str(k) for k in task_binding["leakage_keys"])
            if "leakage_keys" in task_binding
            else None
        )

        def _acquire_root() -> Path:
            return acquire_public_or_require_local_root(
                DATASET_ID,
                variant=variant,
                modalities=(modality,),
                representation=representation,
                source_root=request.source_root,
            )

        def _materialize_dataset(resolved_root: Path) -> CSIBenchDataset:
            return CSIBenchDataset(
                resolved_root,
                variant=variant,
                representation=representation,
                task=task,
                task_name=task_name,
                canonical_label_mapping=label_mapping,
            )

        return build_snapshot_view(
            dataset_id=DATASET_ID,
            variant=variant,
            rows=clean_rows,
            dataset_metadata=dataset_metadata,
            task_id=task_id,
            acquire_root_fn=_acquire_root,
            materialize_dataset_fn=_materialize_dataset,
            label_mapping=label_mapping,
            target_schema=target_schema,
            sample_describe_node=sample_describe_node,
            leakage_keys=leakage_keys,
            extra_dataset_attrs={
                "_population_sample_ids": population_ids,
                "task_name": task_name,
            },
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    if task == "localization":
        loc_task_id, target_shape = localization_target_layout(dataset_root)
        semantic_field = "class_label" if loc_task_id == "classification/location" else "position"
        task_binding = {
            **task_binding,
            "task_id": loc_task_id,
            "target_binding": {
                "source": "metadata_rows",
                "fields": {semantic_field: "label"},
                "shape_source": {semantic_field: {"source": "inline", "value": target_shape}},
            },
        }

    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="CSI-Bench")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"CSI-Bench task '{task}'",
        include_slots_and_leakage=True,
    )

    dataset = CSIBenchDataset(
        dataset_root,
        variant=variant,
        representation=representation,
        task=task,
        task_name=task_name,
    )
    metadata_rows = dataset.metadata_rows()
    manifest = manifest_from_rows(metadata_rows, dataset_id=DATASET_ID, variant=variant)
    label_mapping = (
        dataset.get_label_mapping() if str(target_kind).strip() == "categorical_label" else None
    )
    return DatasetView(
        dataset,
        list(range(len(dataset))),
        dataset_id=DATASET_ID,
        variant=variant,
        split="all",
        task_id=task_id,
        label_mapping=label_mapping,
        target_schema=target_schema,
        dataset_metadata=dataset.dataset_metadata,
        metadata_rows=metadata_rows,
        _manifest=manifest,
    )


__all__ = [
    "CSIBenchDataset",
    "DATASET_ID",
    "build_population",
    "population_cache_files",
]
