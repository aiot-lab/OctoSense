"""Builtin assembly entry for the XRF55 dataset definition."""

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

from .ingest import DATASET_ID, XRF55Dataset

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

_METADATA_DIR = Path(__file__).parent / "metadata"


def _sample_describe_node(
    *,
    modality: str,
    representation: str,
    source_format: str | None,
) -> dict[str, object]:
    if representation == "raw_csi":
        raw_reader_id = (
            "xrf55/wifi_mat_capture" if source_format == "mat" else "wifi/iwl5300"
        )
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": "raw_csi",
                "modality": "wifi",
                "axes": ["time", "subc", "tx", "rx"],
                "shape": ["variable", 30, "variable", "variable"],
                "reader_id": raw_reader_id,
            },
        }
    if modality == "mmwave":
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": "preprocessed",
                "modality": "mmwave",
                "axes": ["channel", "height", "width"],
                "shape": [17, "variable", "variable"],
                "reader_id": "xrf55/mmwave_preprocessed",
            },
        }
    return {
        "kind": "dataset_sample_schema",
        "name": "sample",
        "fields": {
            "representation": "preprocessed",
            "modality": "wifi",
            "axes": ["channel", "time"],
            "shape": [270, 1000],
            "reader_id": "xrf55/wifi_preprocessed",
        },
    }


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit XRF55 DatasetView for one modality/representation/task."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("XRF55 card is unavailable")

    modalities = request.modalities or (card.default.modality,)
    if len(modalities) != 1:
        raise ValueError(
            "XRF55 currently materializes one modality per DatasetView; "
            f"received modalities={list(modalities)!r}."
        )
    modality = str(modalities[0])
    mod_spec = card.modalities.get(modality)
    if mod_spec is None:
        raise ValueError(
            f"Unsupported modality {modality!r} for dataset '{DATASET_ID}'. "
            f"Supported modalities: {sorted(card.modalities)}"
        )

    variant = request.variant or card.default.variant
    raw_rep = request.representation
    if raw_rep is not None:
        representation = str(raw_rep)
    elif modality == card.default.modality:
        representation = card.default.representation
    elif len(mod_spec.representations) == 1:
        representation = next(iter(mod_spec.representations))
    else:
        raise ValueError(
            f"Dataset '{DATASET_ID}' modality '{modality}' requires an explicit representation."
        )
    task = request.task or card.default.task

    resolve_sources(
        card,
        variant=variant,
        modality=modality,
        representation=representation,
    )

    source_format = request.options.get("source_format")
    if source_format is not None and representation != "raw_csi":
        raise ValueError("XRF55 source_format is only supported for wifi raw_csi")
    if representation == "raw_csi" and source_format not in {None, "dat", "mat"}:
        raise ValueError("XRF55 source_format must be 'dat' or 'mat', or omitted")

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="XRF55")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"XRF55 task '{task}'",
    )

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        parquet_path = (
            _METADATA_DIR / "preprocessed.parquet"
            if representation == "preprocessed"
            else _METADATA_DIR / f"{modality}_{representation}.parquet"
        )
        raw_rows = read_packaged_parquet(parquet_path)
        names = list(task_vocabulary_labels(task_binding, owner=f"XRF55 task '{task}'"))
        label_mapping = {name: idx for idx, name in enumerate(names)}
        full_binding = (
            task_binding
            if task == "activity55"
            else get_dataset_binding_payload(
                DATASET_ID,
                binding_kind="task",
                binding_id="activity55",
            )
        )
        full_labels = task_vocabulary_labels(full_binding, owner="XRF55 task 'activity55'")
        rows: list[dict[str, Any]] = []
        for raw in raw_rows:
            if source_format is not None and raw.get("source_format") != source_format:
                continue
            sample_id = str(raw["sample_id"])
            if representation == "preprocessed" and modality == "mmwave":
                sample_id = sample_id.replace("/WiFi/", "/mmWave/")
            raw_label = int(raw["label"])
            label_name = full_labels[raw_label]
            if task != "activity55" and label_name not in label_mapping:
                continue
            label = raw_label if task == "activity55" else label_mapping[label_name]
            row: dict[str, Any] = {
                "sample_id": sample_id,
                "relative_path": sample_id.split("|", 1)[0],
                "action_id": int(raw["action_id"]),
                "label_name": label_name,
                "label": label,
                "subject_id": str(raw["subject_id"]),
                "source_partition": str(raw["source_partition"]),
            }
            if representation == "raw_csi":
                row["receiver_position"] = str(raw["receiver_position"])
            row["repeat_id"] = str(raw["repeat_id"])
            if representation == "raw_csi":
                row["source_format"] = str(raw["source_format"])
            rows.append(row)

        device_type = (
            "XRF55 WiFi capture" if representation == "raw_csi" else f"XRF55 scene {modality} array"
        )
        extra: dict[str, object] = {
            "variant": variant,
            "task": task,
            "representation": representation,
            "rf_profile_source": "unverified_scene_capture"
            if representation == "preprocessed"
            else "unverified_raw_capture",
            "observed_actions": sorted({str(row["label_name"]) for row in rows}),
        }
        if representation == "raw_csi":
            extra["format_alignment"] = "DAT antenna ports and MAT stored slots are not equated"
        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name=(
                f"{card.display_name} raw WiFi captures"
                if representation == "raw_csi"
                else f"{card.display_name} {modality}"
            ),
            modalities=(modality,),
            sample_count=len(rows),
            gestures=list(label_mapping),
            device_type=device_type,
            center_freq=None,
            bandwidth=None,
            extra=extra,
        )
        return build_snapshot_view(
            dataset_id=DATASET_ID,
            variant=variant,
            rows=rows,
            dataset_metadata=dataset_metadata,
            task_id=task_id,
            label_mapping=label_mapping,
            target_schema=target_schema,
            sample_describe_node=_sample_describe_node(
                modality=modality,
                representation=representation,
                source_format=source_format,
            ),
            acquire_root_fn=lambda: acquire_public_or_require_local_root(
                DATASET_ID,
                variant=variant,
                modalities=(modality,),
                representation=representation,
                source_root=request.source_root,
            ),
            materialize_dataset_fn=lambda root: XRF55Dataset(
                root,
                modality=modality,
                variant=variant,
                representation=representation,
                task=task,
                source_format=source_format,
            ),
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    dataset = XRF55Dataset(
        dataset_root,
        modality=modality,
        variant=variant,
        representation=representation,
        task=task,
        source_format=source_format,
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
    "XRF55Dataset",
    "build_population",
]
