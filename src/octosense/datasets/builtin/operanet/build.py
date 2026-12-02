"""Builtin assembly entry for the OPERAnet dataset definition."""

from __future__ import annotations

import os
from pathlib import Path
from typing import TYPE_CHECKING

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
)
from octosense.datasets.views.dataset_view import DatasetView

from .ingest import (
    DATASET_ID,
    UWB_SYSTEMS,
    WIFI_DEVICE_NAME,
    WIFI_SYSTEMS,
    OfficialUWBDataset,
    OperanetWifiDataset,
    task_activity_labels,
)

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

_METADATA_DIR = Path(__file__).resolve().parent / "metadata"


def population_cache_files(request: DatasetLoadRequest) -> tuple[Path, ...]:
    """Track packaged Parquet metadata when loading OPERAnet without a local root."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("OPERAnet card is unavailable")
    modality = str(request.modalities[0]).strip() if request.modalities else card.default.modality
    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        return (_METADATA_DIR / f"{modality}.parquet",)
    return ()


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit OPERAnet DatasetView for one modality and representation."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("OPERAnet card is unavailable")

    if len(request.modalities) > 1:
        raise ValueError(
            "OPERAnet loads one modality per DatasetView in Phase 2; "
            f"received modalities={list(request.modalities)!r}."
        )
    modality = str(request.modalities[0]).strip() if request.modalities else card.default.modality
    if modality not in card.modalities:
        raise ValueError(
            f"Unsupported modality {modality!r} for OPERAnet; "
            f"expected one of {sorted(card.modalities)}."
        )

    variant = request.variant or card.default.variant
    default_rep = (
        card.default.representation
        if modality == card.default.modality
        else next(iter(card.modalities[modality].representations))
    )
    representation = str(request.representation or default_rep)
    task = request.task or card.default.task

    # Validate (variant, modality, representation) compatibility against card.
    resolve_sources(card, variant=variant, modality=modality, representation=representation)

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="OPERAnet")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"OPERAnet task '{task}'",
    )

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        parquet_path = _METADATA_DIR / f"{modality}.parquet"
        raw_rows = read_packaged_parquet(parquet_path)
        task_labels = task_activity_labels(task)
        label_mapping = {name: idx for idx, name in enumerate(task_labels)}
        rows = [
            {
                **raw_row,
                "activity": task_labels[int(raw_row["label"])],
            }
            for raw_row in raw_rows
        ]
        users = sorted({str(row["person_id"]) for row in rows})
        leakage_keys = (
            tuple(str(k) for k in task_binding["leakage_keys"])
            if "leakage_keys" in task_binding
            else None
        )

        if modality == "uwb":
            systems = list(UWB_SYSTEMS)
            dataset_metadata = builtin_dataset_metadata(
                DATASET_ID,
                modalities=("uwb",),
                name="OPERAnet",
                sample_count=len(rows),
                users=users,
                gestures=list(label_mapping),
                center_freq=None,
                bandwidth=None,
                extra={
                    "variant": variant,
                    "representation": representation,
                    "task": task,
                    "systems": systems,
                    "source_layout": "official_csv",
                    "sample_unit": "directed_link_activity_run",
                    "activity_task_labels": list(label_mapping),
                    "annotation_policy": (
                        "exact_seven_class_activity_labels; other "
                        "source annotations retained for inspection"
                    ),
                    "task_protocol": (
                        "framework_six_actions_plus_noactivity; not the "
                        "author six-action WiFi/Kinect/PWR baseline"
                    ),
                },
            )
            sample_describe_node: dict[str, object] = {
                "kind": "dataset_sample_schema",
                "name": "sample",
                "fields": {
                    "representation": representation,
                    "axes": ["time", "cir_tap"],
                    "shape": ["variable", "variable"],
                    "reader_id": "operanet/uwb_csv",
                    "systems": systems,
                },
            }
        else:
            systems = list(WIFI_SYSTEMS)
            dataset_metadata = builtin_dataset_metadata(
                DATASET_ID,
                name="OPERAnet",
                modalities=("wifi",),
                sample_count=len(rows),
                users=users,
                gestures=list(label_mapping),
                device_type=WIFI_DEVICE_NAME,
                nominal_sample_rate=None,
                extra={
                    "modality": "wifi",
                    "variant": variant,
                    "representation": representation,
                    "task": task,
                    "systems": systems,
                    "window_policy": "maximal continuous person/room/activity/experiment segments",
                    "annotation_policy": (
                        "exclude complete crowd-counting exp_028 and localization exp_034..054, "
                        "exp_044b, exp_045b experiments; exclude background or missing "
                        "activity/subject/room from HAR; reject labels outside each experiment's "
                        "declared task vocabulary"
                    ),
                },
            )
            sample_describe_node = {
                "kind": "dataset_sample_schema",
                "name": "sample",
                "fields": {
                    "representation": representation,
                    "axes": ["time", "subc", "tx", "rx"],
                    "shape": ["variable", 30, 3, 3],
                    "reader_id": "operanet/wifi_mat",
                    "systems": systems,
                },
            }

        def _acquire_root() -> Path:
            return acquire_public_or_require_local_root(
                DATASET_ID,
                variant=variant,
                modalities=(modality,),
                representation=representation,
                source_root=request.source_root,
            )

        def _materialize_dataset(
            resolved_root: Path,
        ) -> OfficialUWBDataset | OperanetWifiDataset:
            if modality == "uwb":
                return OfficialUWBDataset(
                    resolved_root,
                    variant=variant,
                    representation=representation,
                    task=task,
                )
            return OperanetWifiDataset(
                resolved_root,
                variant=variant,
                representation=representation,
                task=task,
            )

        return build_snapshot_view(
            dataset_id=DATASET_ID,
            variant=variant,
            rows=rows,
            dataset_metadata=dataset_metadata,
            task_id=task_id,
            acquire_root_fn=_acquire_root,
            materialize_dataset_fn=_materialize_dataset,
            label_mapping=label_mapping,
            target_schema=target_schema,
            sample_describe_node=sample_describe_node,
            leakage_keys=leakage_keys,
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    dataset: OfficialUWBDataset | OperanetWifiDataset
    if modality == "uwb":
        dataset = OfficialUWBDataset(
            dataset_root,
            variant=variant,
            representation=representation,
            task=task,
        )
    else:
        dataset = OperanetWifiDataset(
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
    "OfficialUWBDataset",
    "OperanetWifiDataset",
    "build_population",
    "population_cache_files",
]
