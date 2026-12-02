"""Builtin assembly entry for the SignFi dataset definition."""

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
from octosense.datasets.views.dataset_view import DatasetView, deferred_sample_describe_node

from .ingest import (
    _SIGNFI_TENSOR_CACHE_VERSION,
    _STREAM_SPECS,
    DATASET_ID,
    SIGNFI_BANDWIDTH,
    SIGNFI_CENTER_FREQ,
    SIGNFI_NOMINAL_SAMPLE_RATE,
    SignFiDataset,
    _require_string,
    _signfi_label_metadata,
    _signfi_signal_profile,
)

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

_METADATA_DIR = Path(__file__).resolve().parent / "metadata"


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit SignFi DatasetView for the requested variant/representation/task."""
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("SignFi card is unavailable")

    if request.modalities:
        if len(request.modalities) != 1:
            raise ValueError(
                f"SignFi only supports loading a single modality at a time; "
                f"got {list(request.modalities)!r}."
            )
        if request.modalities[0] != "wifi":
            raise ValueError(
                f"SignFi only supports modality 'wifi'; got {request.modalities[0]!r}."
            )

    variant = request.variant or card.default.variant
    representation = str(request.representation or card.default.representation)
    task = request.task or card.default.task

    # Validate stream compatibility against card
    sources = resolve_sources(card, variant=variant, modality="wifi", representation=representation)
    spec = _STREAM_SPECS.get((variant, representation))
    if spec is None:
        raise ValueError(
            f"Unsupported SignFi stream ({variant!r}, {representation!r})."
        )

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="SignFi")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"SignFi task '{task}'",
    )

    tensor_cache_root = request.options.get("tensor_cache_root")
    allow_tensor_cache_write = bool(request.options.get("allow_tensor_cache_write", False))
    preload_tensor_cache = bool(request.options.get("preload_tensor_cache", False))

    if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
        rows = read_packaged_parquet(_METADATA_DIR / f"{variant}.parquet")
        environment = "home" if variant == "home" else "lab"
        is_uplink = representation == "uplink_csi"
        direction = "uplink" if is_uplink else "downlink"
        label_names = _signfi_label_metadata(task_binding, variant, spec.class_count)["labels"]
        for row in rows:
            if is_uplink:
                row["sample_id"] = str(row["sample_id"]).replace(
                    "|dir=downlink|", "|dir=uplink|"
                )
            row["label_name"] = label_names[int(row["label"])]
            row["environment"] = environment
            row["direction"] = direction

        label_mapping = {name: index for index, name in enumerate(label_names)}

        if spec.data_keys is not None:
            data_keys = list(spec.data_keys)
        elif rows and "source_array_key" in rows[0]:
            data_keys = [str(rows[0]["source_array_key"])]
        else:
            assert spec.preferred_key is not None
            data_keys = [f"{spec.preferred_key}{spec.environment}"]
        data_key = data_keys[0] if len(data_keys) == 1 else None
        assembly_policy = (
            "ordered_arrays_with_consecutive_label_blocks"
            if len(data_keys) > 1
            else "single_array"
        )
        label_key = "label" if variant == "lab150" else f"label_{variant}"
        norm_cache_root = (
            None
            if tensor_cache_root is None or tensor_cache_root == ""
            else str(Path(tensor_cache_root).expanduser())
        )
        dataset_metadata = builtin_dataset_metadata(
            DATASET_ID,
            name="SignFi",
            modalities=("wifi",),
            sample_count=len(rows),
            gestures=sorted({str(row["label_name"]) for row in rows}),
            device_type=_require_string(
                _signfi_signal_profile(),
                "device_type",
                owner="SignFi schema.yaml signal_profile",
            ),
            center_freq=SIGNFI_CENTER_FREQ,
            bandwidth=SIGNFI_BANDWIDTH,
            nominal_sample_rate=SIGNFI_NOMINAL_SAMPLE_RATE,
            task=task,
            extra={
                "variant": variant,
                "representation": representation,
                "task": task,
                "environment": spec.environment,
                "direction": spec.direction,
                "mat_path": f"csi/{sources[0].filename}",
                "data_key": data_key,
                "data_keys": data_keys,
                "assembly_policy": assembly_policy,
                "label_key": label_key,
                "tensor_cache_root": norm_cache_root,
                "tensor_cache_version": _SIGNFI_TENSOR_CACHE_VERSION,
            },
        )
        sample_describe_node = deferred_sample_describe_node(
            schema_source="signfi/schema.yaml",
            fields={
                "dataset": DATASET_ID,
                "variant": variant,
                "representation": representation,
                "modality": "wifi",
            },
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
                modalities=("wifi",),
                representation=representation,
                source_root=request.source_root,
            ),
            materialize_dataset_fn=lambda root: SignFiDataset(
                root,
                variant=variant,
                representation=representation,
                task=task,
                tensor_cache_root=tensor_cache_root,
                allow_tensor_cache_write=allow_tensor_cache_write,
                preload_tensor_cache=preload_tensor_cache,
            ),
        )

    dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
    dataset = SignFiDataset(
        dataset_root,
        variant=variant,
        representation=representation,
        task=task,
        tensor_cache_root=tensor_cache_root,
        allow_tensor_cache_write=allow_tensor_cache_write,
        preload_tensor_cache=preload_tensor_cache,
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
    "SignFiDataset",
    "build_population",
]
