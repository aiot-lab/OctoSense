"""Builtin assembly entry for the HuPR dataset definition."""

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
    require_gated_local_source,
)
from octosense.datasets.core.schema import builtin_dataset_metadata
from octosense.datasets.core.task_binding import (
    canonical_task_semantics,
    materialize_dataset_target_schema,
    resolve_dataset_task_binding_payload,
)
from octosense.datasets.views.dataset_view import DatasetView

from .ingest import (
    DEFAULT_AZIMUTH_BINS,
    DEFAULT_ELEVATION_BINS,
    DEFAULT_NUM_ADC_SAMPLES,
    DEFAULT_NUM_CHIRPS_PER_FRAME,
    DEFAULT_NUM_RX,
    DEFAULT_RANGE_BINS,
    VIEW_NAMES,
    HuPRRadarMapPoseDataset,
    HuPRRawPoseDataset,
)

DATASET_ID = "hupr"
_METADATA_DIR = Path(__file__).resolve().parent / "metadata"

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest


def _target_field_bridge(
    *,
    task_binding: dict[str, Any],
    owner: str,
) -> dict[str, str]:
    target_binding = task_binding.get("target_binding")
    if not isinstance(target_binding, dict):
        raise TypeError(f"{owner} must define mapping field 'target_binding'.")
    field_mapping = target_binding.get("fields")
    if not isinstance(field_mapping, dict):
        raise TypeError(f"{owner} must define mapping field 'target_binding.fields'.")
    bridge: dict[str, str] = {}
    for semantic_field, concrete_field_value in field_mapping.items():
        semantic_name = str(semantic_field or "").strip()
        concrete_name = str(concrete_field_value or "").strip()
        if not semantic_name or not concrete_name:
            raise ValueError(f"{owner} must not contain empty target_binding.fields entries.")
        bridge[semantic_name] = concrete_name
    if not bridge:
        raise ValueError(f"{owner} must declare at least one target_binding.fields entry.")
    return bridge


def _hupr_sample_describe_node(representation: str) -> dict[str, object]:
    if representation == "raw_adc":
        return {
            "kind": "dataset_sample_schema",
            "name": "sample",
            "fields": {
                "representation": representation,
                "axes": ["view", "rx", "chirp", "adc"],
                "shape": [
                    len(VIEW_NAMES),
                    DEFAULT_NUM_RX,
                    DEFAULT_NUM_CHIRPS_PER_FRAME,
                    DEFAULT_NUM_ADC_SAMPLES,
                ],
                "dtype": "complex64",
                "reader_id": "hupr/raw_adc",
                "capture_device": "IWR1843Boost",
            },
        }
    return {
        "kind": "dataset_sample_schema",
        "name": "sample",
        "fields": {
            "representation": representation,
            "axes": ["range", "azimuth", "elevation", "view"],
            "shape": [
                DEFAULT_RANGE_BINS,
                DEFAULT_AZIMUTH_BINS,
                DEFAULT_ELEVATION_BINS,
                len(VIEW_NAMES),
            ],
            "dtype": "complex64",
            "reader_id": "hupr/radar_map",
            "capture_device": "IWR1843Boost",
        },
    }


def population_cache_files(request: DatasetLoadRequest) -> tuple[Path, ...]:
    """Invalidate annotation-based indexes when a label file is edited or replaced."""
    if request.options.get("index_captures") is None:
        return ()
    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        return ()
    root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    return tuple(
        parent / f"hrnet_annot_{name}.json"
        for parent in (root / "annotations", root)
        for name in ("train", "val", "test")
    )


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit HuPR DatasetView for the requested variant/representation/task."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("HuPR card is unavailable")

    if len(request.modalities) > 1:
        raise ValueError(
            f"HuPR supports loading one modality at a time; received {list(request.modalities)!r}."
        )
    modality = request.modalities[0] if request.modalities else card.default.modality
    if modality != "mmwave":
        raise ValueError(f"Unsupported modality {modality!r} for HuPR; expected 'mmwave'.")

    variant = request.variant or card.default.variant
    representation = str(request.representation or card.default.representation)
    task = request.task or card.default.task

    # Validate stream compatibility against card
    resolve_sources(card, variant=variant, modality=modality, representation=representation)

    if representation not in {"raw_adc", "radar_map"}:
        raise ValueError(
            f"Unsupported representation {representation!r} for HuPR; "
            "expected 'raw_adc' or 'radar_map'."
        )

    raw_cache = request.options.get("cache_captures", 2)
    index_captures = request.options.get("index_captures")
    if index_captures is not None:
        if representation != "radar_map":
            raise ValueError("HuPR index_captures is only available for radar_map")
        if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
            raise ValueError("HuPR index_captures requires a local path with annotations")
    if representation == "radar_map":
        if isinstance(raw_cache, bool) or not isinstance(raw_cache, int) or raw_cache < 1:
            raise ValueError(
                f"HuPR option 'cache_captures' must be an int >= 1, got {raw_cache!r}."
            )

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="HuPR")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_field_bridge = _target_field_bridge(
        task_binding=task_binding,
        owner=f"HuPR task '{task}'",
    )
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"HuPR task '{task}'",
        require_nonempty_fields=True,
    )

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        rows = read_packaged_parquet(_METADATA_DIR / "samples.parquet")

        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name="HuPR",
            modalities=("mmwave",),
            sample_count=len(rows),
            device_type="IWR1843Boost",
            task=task,
            extra={
                "variant": variant,
                "representation": representation,
                "task": task,
                "dataset_target_layout": {"joints": [14, 2], "bbox": [4]},
            },
        )
        return build_snapshot_view(
            dataset_id=DATASET_ID,
            variant=variant,
            rows=rows,
            dataset_metadata=dataset_metadata,
            task_id=task_id,
            target_schema=target_schema,
            sample_describe_node=_hupr_sample_describe_node(representation),
            acquire_root_fn=lambda: acquire_public_or_require_local_root(
                DATASET_ID,
                variant=variant,
                modalities=(modality,),
                representation=representation,
                source_root=request.source_root,
            ),
            materialize_dataset_fn=lambda root: (
                HuPRRawPoseDataset(
                    root,
                    variant=variant,
                    representation=representation,
                    task=task,
                )
                if representation == "raw_adc"
                else HuPRRadarMapPoseDataset(
                    root,
                    variant=variant,
                    representation=representation,
                    task=task,
                    cache_captures=raw_cache,
                )
            ),
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    require_gated_local_source(DATASET_ID, dataset_root, representation=representation)

    if representation == "raw_adc":
        dataset: HuPRRawPoseDataset | HuPRRadarMapPoseDataset = HuPRRawPoseDataset(
            dataset_root,
            variant=variant,
            representation=representation,
            task=task,
        )
    else:
        dataset = HuPRRadarMapPoseDataset(
            dataset_root,
            variant=variant,
            representation=representation,
            task=task,
            cache_captures=raw_cache,
            index_captures=index_captures,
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
        label_mapping=None,
        target_schema=target_schema,
        target_field_bridge=target_field_bridge,
        dataset_metadata=dataset.dataset_metadata,
        metadata_rows=metadata_rows,
        _manifest=manifest,
        sample_describe_tree=dataset.sample_describe_tree(),
    )


__all__ = [
    "DATASET_ID",
    "HuPRRadarMapPoseDataset",
    "HuPRRawPoseDataset",
    "build_population",
]
