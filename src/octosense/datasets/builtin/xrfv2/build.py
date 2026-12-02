"""Builtin assembly entry for the XRF V2 dataset definition."""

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
from octosense.datasets.views.dataset_view import DatasetView

from .ingest import DATASET_ID, XRFV2Dataset, _local_metadata_csv_files, _resolve_raw_root

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

_PACKAGED_WIFI_PARQUET = Path(__file__).parent / "metadata" / "wifi.parquet"


def population_cache_files(request: DatasetLoadRequest) -> tuple[Path, ...]:
    """Identify local CSV and packaged Parquet inputs whose contents affect sample metadata."""
    files: list[Path] = []
    if _PACKAGED_WIFI_PARQUET.is_file():
        files.append(_PACKAGED_WIFI_PARQUET)
    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        return tuple(files)
    try:
        root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
        raw_root = _resolve_raw_root(root)
    except (ValueError, FileNotFoundError):
        return tuple(files)
    catalog = raw_root / "file_records.csv"
    if catalog.is_file():
        files.append(catalog)
    files.extend(_local_metadata_csv_files(root, raw_root))
    return tuple(files)


def population_cache_token(request: DatasetLoadRequest) -> object:
    """Capture lightweight recording inventory (name, size, mtime_ns) without reading HDF5 bytes."""
    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        return None
    try:
        root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
        raw_root = _resolve_raw_root(root)
    except (ValueError, FileNotFoundError):
        return None
    wifi_dir = raw_root / "wifi"
    if not wifi_dir.is_dir():
        return ()
    inventory: list[tuple[str, int, int]] = []
    for path in sorted(wifi_dir.glob("*.h5")):
        if path.is_file():
            stat = path.stat()
            inventory.append((path.name, stat.st_size, stat.st_mtime_ns))
    return tuple(inventory)


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit XRF V2 DatasetView for the requested stream and task."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("XRF V2 card is unavailable")

    modalities = request.modalities or (card.default.modality,)
    if len(modalities) != 1:
        raise ValueError(
            "XRF V2 currently materializes one modality per DatasetView; "
            f"received modalities={list(modalities)!r}."
        )
    modality = str(modalities[0])
    if modality not in card.modalities:
        raise ValueError(
            f"Unsupported modality {modality!r} for dataset '{DATASET_ID}'. "
            f"Supported modalities: {sorted(card.modalities)}"
        )

    variant = request.variant or card.default.variant
    representation = str(request.representation or card.default.representation)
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
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="XRFV2")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"XRFV2 task '{task}'",
    )

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        raw_rows = read_packaged_parquet(_PACKAGED_WIFI_PARQUET)
        names = list(task_vocabulary_labels(task_binding, owner=f"XRF V2 task '{task}'"))
        label_mapping = {name: idx for idx, name in enumerate(names)}
        full_binding = (
            task_binding
            if task == "activity30"
            else get_dataset_binding_payload(
                DATASET_ID,
                binding_kind="task",
                binding_id="activity30",
            )
        )
        full_labels = task_vocabulary_labels(full_binding, owner="XRF V2 task 'activity30'")
        rows: list[dict[str, Any]] = []
        for raw in raw_rows:
            raw_label = int(raw["label"])
            action_name = full_labels[raw_label]
            if task != "activity30" and action_name not in label_mapping:
                continue
            rows.append(
                {
                    "sample_id": str(raw["sample_id"]),
                    "source_file": str(raw["source_file"]),
                    "scene_id": raw["scene_id"],
                    "volunteer_id": raw["volunteer_id"],
                    "segment_index": int(raw["segment_index"]),
                    "start": int(raw["start"]),
                    "end": int(raw["end"]),
                    "action_id": int(raw["action_id"]),
                    "action_group_id": raw["action_group_id"],
                    "action_name": action_name,
                    "label": raw_label if task == "activity30" else label_mapping[action_name],
                }
            )
        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            modalities=("wifi",),
            name=card.display_name,
            sample_count=len(rows),
            gestures=list(label_mapping),
            device_type="Wi-Fi",
            center_freq=None,
            bandwidth=None,
            extra={
                "layout": "raw_wwadl_open",
                "variant": variant,
                "task": task,
                "representation": representation,
                "observed_actions": sorted({str(row["action_name"]) for row in rows}),
            },
        )
        sample_describe_node: dict[str, object] = {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": representation,
                "modality": "wifi",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, 3, 3],
                "reader_id": "xrfv2/h5",
            },
        }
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
            materialize_dataset_fn=lambda root: XRFV2Dataset(
                root,
                variant=variant,
                representation=representation,
                task=task,
            ),
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    dataset = XRFV2Dataset(
        dataset_root,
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
    "XRFV2Dataset",
    "build_population",
]
