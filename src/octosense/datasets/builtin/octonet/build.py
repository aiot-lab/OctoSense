"""Builtin assembly entry for the OctoNet dataset definition."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from octosense.datasets.base import (
    resolve_allow_unsafe_pickle_option,
    resolve_dataset_root,
)
from octosense.datasets.card import resolve_sources
from octosense.datasets.catalog import (
    get_dataset_binding_payload,
    get_dataset_card,
)
from octosense.datasets.core.manifest import manifest_from_rows
from octosense.datasets.core.packaged_metadata import (
    acquire_public_or_require_local_root,
    build_snapshot_view,
    default_release_cache_root,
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
    OctonetMultiNodeDataset,
    OctonetWiFiDataset,
    detect_octonet_node_id,
)
from .ingest.full_release import build_full_release_dataset
from .ingest.labels import activity_label_mapping, activity_labels, tutorial_activities
from .ingest.tutorial import (
    REPOSITORY,
    REVISION,
    _default_tutorial_manifest_sha256,
    build_tutorial_dataset,
)
from .ingest.wifi import _has_local_s2_layout

if TYPE_CHECKING:
    from octosense.datasets.base import DatasetLoadRequest

DATASET_ID = "octonet"
_METADATA_DIR = Path(__file__).parent / "metadata"

_CSV_FILENAMES = ("cut_manual.csv", "meta_data_with_cut_points.csv", "meta_data.csv")
_CSV_OPTION_KEYS = frozenset(
    {
        "node_id",
        "node_ids",
        "users",
        "activities",
        "target_time",
        "target_points",
        "diagnostics_dir",
        "subject_id_column",
        "subject_id_mapping",
        "experiment_ids",
        "mmwave_materialize_target_sizes",
        "allow_unsafe_pickle",
        "radar_source",
    }
)
_TUTORIAL_ALLOWED_OPTIONS: frozenset[str] = frozenset()
_FULL_HF_ALLOWED_OPTIONS: frozenset[str] = frozenset()
_FORBIDDEN_ROW_KEYS = frozenset(
    {"split", "assigned_split", "partitions", "official_partition", "source_split"}
)


def _request_node_id(options: Mapping[str, Any]) -> int | None:
    raw_value = options.get("node_id")
    if raw_value is None or raw_value == "":
        return None
    return int(raw_value)


def _request_node_ids(options: Mapping[str, Any]) -> list[int] | None:
    raw = options.get("node_ids")
    if raw is None or raw == "":
        return None
    values = [int(x) for x in (raw.split(",") if isinstance(raw, str) else raw)]
    if not values or len(values) != len(set(values)):
        raise ValueError("OctoNet node_ids must be non-empty and unique")
    return values


def _request_activities(options: Mapping[str, Any]) -> list[str] | None:
    raw_value = options.get("activities")
    if raw_value is None or raw_value == "":
        return None
    if isinstance(raw_value, str):
        values = [item.strip() for item in raw_value.split(",")]
    else:
        values = [str(item).strip() for item in raw_value]
    return [value for value in values if value]


def _request_subject_id_mapping(options: Mapping[str, Any]) -> dict[int, int] | None:
    raw = options.get("subject_id_mapping")
    if raw is None:
        return None
    if not isinstance(raw, Mapping) or not raw:
        raise ValueError("OctoNet subject_id_mapping must be a non-empty mapping")
    normalized: dict[int, int] = {}
    for experiment_id, participant_id in raw.items():
        if isinstance(experiment_id, bool) or isinstance(participant_id, bool):
            raise ValueError("OctoNet subject_id_mapping keys and values must be integers")
        try:
            experiment = int(experiment_id)
            participant = int(participant_id)
        except (TypeError, ValueError) as exc:
            raise ValueError("OctoNet subject_id_mapping keys and values must be integers") from exc
        if experiment in normalized and normalized[experiment] != participant:
            raise ValueError(
                f"OctoNet subject_id_mapping contains conflicting entries for {experiment}"
            )
        normalized[experiment] = participant
    return normalized


def _request_experiment_ids(options: Mapping[str, Any]) -> list[int] | None:
    raw = options.get("experiment_ids")
    if raw is None:
        return None
    if not isinstance(raw, (list, tuple)) or not raw:
        raise ValueError(
            "OctoNet experiment_ids must be a nonempty list of integer source user_id values"
        )
    if any(isinstance(value, bool) or not str(value).lstrip("-").isdigit() for value in raw):
        raise ValueError("OctoNet experiment_ids must contain integers")
    return sorted({int(value) for value in raw})


_MMWAVE_MATERIALIZE_ALLOWED_AXES = frozenset({"range", "azimuth", "txrx", "adc", "time"})


def _request_mmwave_materialize_target_sizes(options: Mapping[str, Any]) -> dict[str, int] | None:
    raw_value = options.get("mmwave_materialize_target_sizes")
    if raw_value is None:
        return None
    if not isinstance(raw_value, Mapping):
        raise ValueError(
            "OctoNet mmwave_materialize_target_sizes must be "
            "a mapping of axis names to positive integers."
        )
    sizes: dict[str, int] = {}
    for axis_name, value in raw_value.items():
        axis = str(axis_name)
        if axis not in _MMWAVE_MATERIALIZE_ALLOWED_AXES:
            raise ValueError(
                f"Unknown axis {axis!r} in OctoNet mmwave_materialize_target_sizes; "
                f"expected one of {sorted(_MMWAVE_MATERIALIZE_ALLOWED_AXES)}."
            )
        if isinstance(value, bool):
            raise ValueError(
                f"OctoNet mmwave_materialize_target_sizes[{axis!r}] must be a positive integer."
            )
        size = int(value)
        if size < 1:
            raise ValueError(f"OctoNet mmwave_materialize_target_sizes[{axis!r}] must be positive.")
        sizes[axis] = size
    return sizes or None


def _is_csv_layout(dataset_root: Path, options: Mapping[str, Any]) -> bool:
    if options.get("download") == "lazy":
        return False
    if any((dataset_root / name).is_file() for name in _CSV_FILENAMES):
        return True
    if any(key in options for key in _CSV_OPTION_KEYS):
        return True
    if _has_local_s2_layout(dataset_root):
        return True
    return False


def _validate_rows_v2(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    cleaned: list[dict[str, object]] = []
    for row in rows:
        forbidden = _FORBIDDEN_ROW_KEYS.intersection(row)
        if forbidden:
            raise ValueError(
                f"OctoNet v2 metadata row contains forbidden split key(s): {sorted(forbidden)}"
            )
        cleaned.append(row)
    return cleaned


def build_population(request: DatasetLoadRequest) -> DatasetView:
    """Build the whole unsplit OctoNet DatasetView for one (variant,
    modality, [sensor,] rep, task).
    """
    card = get_dataset_card(DATASET_ID)
    if card is None:
        raise RuntimeError("OctoNet card is unavailable")

    modalities = tuple(request.modalities or (card.default.modality,))
    if len(modalities) != 1:
        raise ValueError(
            f"OctoNet loads one modality per DatasetView; received modalities={list(modalities)!r}."
        )
    modality = str(modalities[0])
    if modality not in card.modalities:
        raise ValueError(
            f"Unsupported OctoNet modality {modality!r}; expected one of {sorted(card.modalities)}."
        )

    variant = request.variant or card.default.variant
    mod_spec = card.modalities[modality]

    sensor_raw = request.sensor
    sensor = None if sensor_raw in {None, ""} else str(sensor_raw).strip()
    if mod_spec.sensors and sensor is None and modality == card.default.modality:
        sensor = card.default.sensor

    rep_raw = request.representation
    if rep_raw in {None, ""}:
        if modality == card.default.modality:
            representation = card.default.representation
        else:
            representation = next(iter(mod_spec.representations))
    else:
        representation = str(rep_raw).strip()

    task = request.task or card.default.task

    # Validate stream compatibility against card
    resolve_sources(
        card,
        variant=variant,
        modality=modality,
        representation=representation,
        sensor=sensor,
    )

    task_binding = get_dataset_binding_payload(
        DATASET_ID,
        binding_kind="task",
        binding_id=task,
    )
    binding_payload = resolve_dataset_task_binding_payload(task_binding, owner="OctoNet")
    task_id = str(binding_payload["task_id"])
    task_kind, target_kind = canonical_task_semantics(task_id)
    target_schema = materialize_dataset_target_schema(
        binding_payload,
        task_binding=task_binding,
        owner=f"OctoNet task '{task}'",
    )

    if variant == "tutorial":
        unsupported = set(request.options) - _TUTORIAL_ALLOWED_OPTIONS
        if unsupported:
            raise ValueError(f"Unsupported OctoNet tutorial options: {sorted(unsupported)}")
        if request.options.get("release_revision", REVISION) != REVISION:
            raise ValueError(f"OctoNet tutorial requires release_revision={REVISION!r}")
        if request.dataset_root is None and not os.environ.get("OCTOSENSE_DATASETS_ROOT"):
            activities = list(tutorial_activities())
            vocabulary = activity_labels()
            label_mapping = activity_label_mapping()
            raw_rows = read_packaged_parquet(_METADATA_DIR / "tutorial_fmcw.parquet")
            rows = _validate_rows_v2(
                [
                    {
                        "sample_id": str(r["sample_id"]),
                        "source_user_id": str(r["source_user_id"]),
                        "trial_id": str(r["trial_id"]),
                        "source_filename_timestamp": str(r["source_filename_timestamp"]),
                        "label": int(r["label"]),
                        "activity": vocabulary[int(r["label"])],
                    }
                    for r in raw_rows
                ]
            )
            dataset_metadata = builtin_dataset_metadata(
                DATASET_ID,
                name="OctoNet record files",
                sample_count=len(rows),
                modalities=("mmwave",),
                gestures=activities,
                extra={
                    "source_revision": REVISION,
                    "variant": "tutorial",
                    "sensor": "fmcw",
                    "representation": "point_cloud",
                    "task": task,
                    "source_repository": REPOSITORY,
                    "source_manifest_sha256": _default_tutorial_manifest_sha256(),
                },
            )
            sample_describe_node: dict[str, object] = {
                "kind": "dataset_sample_schema",
                "name": "sample",
                "fields": {
                    "representation": "point_cloud",
                    "sensor": "fmcw",
                    "axes": ["node", "time", "point", "feature"],
                    "shape": [5, "variable", "variable", 4],
                    "reader_id": "octonet/fmcw_tutorial",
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
                    sensor=sensor,
                    source_root=request.source_root,
                ),
                materialize_dataset_fn=lambda root: build_tutorial_dataset(root, task=task),
            )
        dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
        dataset: Any = build_tutorial_dataset(dataset_root, task=task)
    elif (
        request.dataset_root is None
        and not os.environ.get("OCTOSENSE_DATASETS_ROOT")
        and not any(key in request.options for key in _CSV_OPTION_KEYS)
    ):
        unsupported = set(request.options) - _FULL_HF_ALLOWED_OPTIONS
        if unsupported:
            raise ValueError(f"Unsupported OctoNet full options: {sorted(unsupported)}")
        if request.options.get("release_revision", REVISION) != REVISION:
            raise ValueError(f"OctoNet full requires release_revision={REVISION!r}")
        effective_sensor = sensor if modality == "mmwave" else modality
        assert effective_sensor is not None
        dataset_root = request.source_root or default_release_cache_root(DATASET_ID)
        dataset = build_full_release_dataset(
            dataset_root,
            sensor=effective_sensor,
            task=task,
            lazy_download=True,
        )
    else:
        dataset_root = resolve_dataset_root(DATASET_ID, override=request.dataset_root)
        if _is_csv_layout(dataset_root, request.options):
            radar_source = sensor if modality == "mmwave" else None
            explicit_radar = request.options.get("radar_source")
            if explicit_radar is not None:
                if modality != "mmwave":
                    raise ValueError("OctoNet radar_source requires modalities=['mmwave']")
                if str(explicit_radar) != radar_source:
                    raise ValueError(
                        f"OctoNet radar_source={explicit_radar!r} conflicts with sensor={sensor!r}"
                    )
            selected_node_ids = _request_node_ids(request.options)
            activities = _request_activities(request.options)
            label_mapping = activity_label_mapping(activities)
            if selected_node_ids is not None:
                if modality not in {"wifi", "mmwave"}:
                    raise ValueError(
                        f"OctoNet multi-node loading supports 'wifi' or 'mmwave', got {modality!r}."
                    )
                if radar_source == "vayyar":
                    raise ValueError("OctoNet Vayyar uses single node_id, not FMCW node_ids")
                if request.options.get("experiment_ids") is not None:
                    raise ValueError("OctoNet experiment_ids currently requires a single node_id")
                allow_unsafe_pickle = resolve_allow_unsafe_pickle_option(request.options)
                if not allow_unsafe_pickle:
                    raise PermissionError(
                        "Refusing to deserialize OctoNet pickle files without an explicit trust "
                        "decision. Pass allow_unsafe_pickle=True only for data you trust."
                    )
                dataset = OctonetMultiNodeDataset(
                    str(dataset_root),
                    modality=modality,
                    node_ids=selected_node_ids,
                    users=[int(x) for x in request.options.get("users", [])],
                    activities=list(label_mapping),
                    label_mapping=label_mapping,
                    target_time=int(request.options.get("target_time", 420)),
                    target_points=int(request.options.get("target_points", 150)),
                    diagnostics_dir=request.options.get("diagnostics_dir"),
                    subject_id_column=str(request.options.get("subject_id_column", "subject_id")),
                    subject_id_mapping=_request_subject_id_mapping(request.options),
                    allow_unsafe_pickle=allow_unsafe_pickle,
                )
                dataset.dataset_metadata.extra.update(
                    variant=variant,
                    representation=representation,
                    task=task,
                    **({"sensor": sensor} if sensor is not None else {}),
                )
            else:
                selected_node_id = _request_node_id(request.options) or detect_octonet_node_id(
                    dataset_root,
                    modality=modality,
                    radar_source=radar_source,
                )
                dataset = OctonetWiFiDataset(
                    str(dataset_root),
                    subject_id_column=str(request.options.get("subject_id_column", "subject_id")),
                    subject_id_mapping=_request_subject_id_mapping(request.options),
                    modality=modality,
                    node_id=selected_node_id,
                    radar_source=radar_source,
                    activities=activities,
                    label_mapping=label_mapping,
                    experiment_ids=_request_experiment_ids(request.options),
                    mmwave_materialize_target_sizes=_request_mmwave_materialize_target_sizes(
                        request.options
                    ),
                    allow_unsafe_pickle=resolve_allow_unsafe_pickle_option(request.options),
                )
                dataset.dataset_metadata.extra.update(
                    variant=variant,
                    representation=representation,
                    task=task,
                    **({"sensor": sensor} if sensor is not None else {}),
                )
        else:
            unsupported = set(request.options) - _FULL_HF_ALLOWED_OPTIONS
            if unsupported:
                raise ValueError(f"Unsupported OctoNet full options: {sorted(unsupported)}")
            if request.options.get("release_revision", REVISION) != REVISION:
                raise ValueError(f"OctoNet full requires release_revision={REVISION!r}")
            effective_sensor = sensor if modality == "mmwave" else modality
            assert effective_sensor is not None
            dataset = build_full_release_dataset(
                dataset_root,
                sensor=effective_sensor,
                task=task,
                lazy_download=(request.download == "lazy"),
            )

    metadata_rows = _validate_rows_v2(dataset.metadata_rows())
    manifest = manifest_from_rows(metadata_rows, dataset_id=DATASET_ID, variant=variant)
    sample_describe_fn = getattr(dataset, "sample_describe_tree", None)
    sample_describe_tree = sample_describe_fn() if callable(sample_describe_fn) else None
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
        sample_describe_tree=sample_describe_tree,
    )


__all__ = [
    "DATASET_ID",
    "build_population",
]
