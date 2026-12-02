"""Load datasets, import tensors, and save portable dataset views."""

from __future__ import annotations

import copy
import hashlib
import math
import os
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import torch

from octosense.datasets.base import (
    DatasetLoadRequest,
    freeze_public_dataset_options_for_cache,
    resolve_dataset_root,
)
from octosense.datasets.core.builder import annotate_split_rows
from octosense.datasets.core.schema import DatasetMetadata
from octosense.datasets.views.dataset_view import (
    DatasetView,
    copy_dataset_metadata,
)
from octosense.datasets.views.in_memory import (
    InMemoryClassificationDataset,
    radiotensor_samples_from_tensor_input,
)
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.tensor import RadioTensor

_DEFAULT_FROM_TENSOR_SEED = 41
_DEFAULT_FROM_TENSOR_TRAIN_RATIO = 0.8


def _validate_from_tensor_split_controls(
    *,
    seed: int,
    train_ratio: float,
) -> tuple[int, float]:
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise TypeError(
            f"datasets.from_tensor(...) expects an integer 'seed', got {type(seed).__name__}."
        )
    if isinstance(train_ratio, bool) or not isinstance(train_ratio, (int, float)):
        raise TypeError(
            "datasets.from_tensor(...) expects a numeric 'train_ratio', "
            f"got {type(train_ratio).__name__}."
        )
    resolved_train_ratio = float(train_ratio)
    if not math.isfinite(resolved_train_ratio) or not 0.0 < resolved_train_ratio < 1.0:
        raise ValueError(
            "datasets.from_tensor(...) requires finite 0.0 < train_ratio < 1.0, "
            f"got {train_ratio!r}."
        )
    return seed, resolved_train_ratio


def _normalize_from_tensor_modalities(
    modalities: Sequence[str] | None,
) -> tuple[str, ...]:
    if modalities is None:
        return ()
    if isinstance(modalities, str):
        raise TypeError(
            "datasets.from_tensor(..., modalities=...) expects a sequence of modality names."
        )
    normalized: list[str] = []
    for item in modalities:
        candidate = str(item).strip()
        if not candidate:
            continue
        if candidate in normalized:
            raise ValueError(
                "datasets.from_tensor(..., modalities=...) received duplicate modality entries."
            )
        normalized.append(candidate)
    return tuple(normalized)


def _stratified_train_val_indices(
    labels: Sequence[int],
    *,
    train_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(labels):
        by_label[label].append(idx)

    rng = np.random.default_rng(seed)
    train_indices: list[int] = []
    val_indices: list[int] = []
    for _, indices in sorted(by_label.items()):
        shuffled = list(indices)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            train_indices.extend(shuffled)
            continue
        train_count = int(round(len(shuffled) * train_ratio))
        train_count = max(1, min(len(shuffled) - 1, train_count))
        train_indices.extend(shuffled[:train_count])
        val_indices.extend(shuffled[train_count:])

    if not val_indices and len(train_indices) > 1:
        val_indices.append(train_indices.pop())

    train_indices.sort()
    val_indices.sort()
    return train_indices, val_indices


def _infer_label_mapping_and_targets(
    targets: Sequence[int | str] | torch.Tensor,
) -> tuple[list[int], dict[str, int]]:
    if torch.is_tensor(targets):
        if targets.dtype == torch.bool:
            raise TypeError(
                "Classification targets must be integer or string labels, not boolean tensors."
            )
        if targets.is_floating_point() or targets.is_complex():
            raise TypeError(
                "Classification targets must be integer or string labels, not "
                f"{targets.dtype} tensors."
            )
        target_values = targets.detach().cpu().tolist()
    elif isinstance(targets, np.ndarray):
        if np.issubdtype(targets.dtype, np.bool_):
            raise TypeError(
                "Classification targets must be integer or string labels, not boolean arrays."
            )
        if np.issubdtype(targets.dtype, np.floating) or np.issubdtype(
            targets.dtype, np.complexfloating
        ):
            raise TypeError(
                "Classification targets must be integer or string labels, not "
                f"{targets.dtype} arrays."
            )
        target_values = targets.tolist()
    else:
        target_values = list(targets)
    if not target_values:
        raise ValueError("targets must not be empty")

    if all(isinstance(value, str) for value in target_values):
        label_mapping: dict[str, int] = {}
        encoded: list[int] = []
        for value in target_values:
            key = str(value)
            if key not in label_mapping:
                label_mapping[key] = len(label_mapping)
            encoded.append(label_mapping[key])
        return encoded, label_mapping

    encoded = []
    for value in target_values:
        if isinstance(value, (bool, np.bool_)):
            raise TypeError("Classification targets must be integer or string labels, not bool.")
        if isinstance(value, (float, np.floating)):
            raise TypeError(
                "Classification targets must be integer or string labels, not floating-point."
            )
        if not isinstance(value, (int, np.integer)):
            raise TypeError(
                "Classification targets must be all strings or all integers, "
                f"got {type(value).__name__}."
            )
        encoded.append(int(value))
    unique_labels = sorted(set(encoded))
    return encoded, {str(label): int(label) for label in unique_labels}


def _stratified_trainval_test_indices(
    targets: Sequence[int],
    *,
    test_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    if isinstance(test_ratio, bool) or not isinstance(test_ratio, (int, float)):
        raise TypeError(f"test_ratio must be numeric, got {type(test_ratio).__name__}")
    resolved_test_ratio = float(test_ratio)
    if not math.isfinite(resolved_test_ratio) or not 0.0 <= resolved_test_ratio < 1.0:
        raise ValueError(f"test_ratio must be finite and in [0, 1), got {test_ratio!r}")

    by_label: dict[int, list[int]] = defaultdict(list)
    for idx, label in enumerate(targets):
        by_label[int(label)].append(idx)

    rng = np.random.default_rng(seed)
    trainval_indices: list[int] = []
    test_indices: list[int] = []
    largest_label: int | None = None
    largest_size = -1

    for label, indices in sorted(by_label.items()):
        shuffled = list(indices)
        rng.shuffle(shuffled)
        if len(shuffled) > largest_size:
            largest_label = int(label)
            largest_size = len(shuffled)

        if len(shuffled) >= 3 and test_ratio > 0.0:
            proposed = int(round(len(shuffled) * test_ratio))
            test_count = max(1, min(len(shuffled) - 2, proposed))
        else:
            test_count = 0

        if test_count > 0:
            test_indices.extend(shuffled[:test_count])
            trainval_indices.extend(shuffled[test_count:])
        else:
            trainval_indices.extend(shuffled)

    if not test_indices and test_ratio > 0.0 and len(targets) >= 3 and largest_label is not None:
        source = by_label[largest_label]
        moved_index = int(source[0])
        if moved_index in trainval_indices:
            trainval_indices.remove(moved_index)
        test_indices.append(moved_index)

    trainval_indices.sort()
    test_indices.sort()
    return trainval_indices, test_indices


def from_tensor(
    tensor: RadioTensor | torch.Tensor | Sequence[RadioTensor],
    targets: Sequence[int | str] | torch.Tensor,
    *,
    axis_names: Sequence[str] | None = None,
    metadata: SignalMetadata | None = None,
    modalities: Sequence[str] | None = None,
    dataset_id: str = "custom",
    variant: str = "from_tensor",
    train_ratio: float = _DEFAULT_FROM_TENSOR_TRAIN_RATIO,
    test_ratio: float | None = 0.1,
    seed: int = _DEFAULT_FROM_TENSOR_SEED,
) -> DatasetView:
    """Build a classification view in input order with stratified partitions."""
    resolved_modalities = _normalize_from_tensor_modalities(modalities)
    effective_metadata = metadata
    if torch.is_tensor(tensor):
        if effective_metadata is None:
            if len(resolved_modalities) == 1:
                effective_metadata = SignalMetadata(modality=resolved_modalities[0])
        else:
            meta_modality = str(effective_metadata.modality or "").strip()
            if meta_modality and meta_modality != "unknown":
                if not resolved_modalities:
                    resolved_modalities = (meta_modality,)
                elif meta_modality not in resolved_modalities:
                    raise ValueError(
                        "datasets.from_tensor(...) received conflicting modalities="
                        f"{list(resolved_modalities)!r} and metadata.modality={meta_modality!r}."
                    )
            elif len(resolved_modalities) == 1:
                effective_metadata = effective_metadata.copy()
                effective_metadata.modality = resolved_modalities[0]
    samples = radiotensor_samples_from_tensor_input(
        tensor,
        axis_names=axis_names,
        metadata=effective_metadata,
    )
    concrete_sample_modalities = tuple(
        dict.fromkeys(
            mod
            for sample in samples
            for mod in (str(sample.metadata.modality or "").strip(),)
            if mod and mod != "unknown"
        )
    )
    if not resolved_modalities and concrete_sample_modalities:
        resolved_modalities = concrete_sample_modalities
    elif resolved_modalities and concrete_sample_modalities:
        mismatched = [mod for mod in concrete_sample_modalities if mod not in resolved_modalities]
        if mismatched:
            raise ValueError(
                "datasets.from_tensor(...) received conflicting modalities="
                f"{list(resolved_modalities)!r} and sample metadata.modality={mismatched!r}."
            )
    elif len(resolved_modalities) == 1:
        aligned_samples: list[RadioTensor] = []
        for sample in samples:
            sample_mod = str(sample.metadata.modality or "").strip()
            if not sample_mod or sample_mod == "unknown":
                copied_meta = sample.metadata.copy()
                copied_meta.modality = resolved_modalities[0]
                aligned_samples.append(
                    RadioTensor(sample.as_tensor(), sample.axis_schema, copied_meta)
                )
            else:
                aligned_samples.append(sample)
        samples = aligned_samples

    encoded_targets, label_mapping = _infer_label_mapping_and_targets(targets)
    if len(samples) != len(encoded_targets):
        raise ValueError(
            f"dataset.from_tensor length mismatch: {len(samples)} samples vs "
            f"{len(encoded_targets)} targets"
        )
    dataset = InMemoryClassificationDataset(
        samples,
        encoded_targets,
        label_mapping=label_mapping,
        dataset_metadata=DatasetMetadata(
            name=dataset_id,
            sample_count=len(samples),
            modalities=resolved_modalities,
            extra={
                "variant": variant,
                "source": "dataset.from_tensor",
            },
        ),
    )
    resolved_seed, resolved_train_ratio = _validate_from_tensor_split_controls(
        seed=seed,
        train_ratio=train_ratio,
    )
    resolved_test_ratio: float | None = None
    if test_ratio is not None:
        if isinstance(test_ratio, bool) or not isinstance(test_ratio, (int, float)):
            raise TypeError(
                "datasets.from_tensor(..., test_ratio=...) expects a numeric value or None, "
                f"got {type(test_ratio).__name__}."
            )
        resolved_test_ratio = float(test_ratio)
        if not math.isfinite(resolved_test_ratio) or resolved_test_ratio >= 1.0:
            raise ValueError(
                "datasets.from_tensor(..., test_ratio=...) must be finite and < 1.0, "
                f"got {test_ratio!r}."
            )
    metadata_rows = dataset.metadata_rows()

    trainval_indices = list(range(len(dataset)))
    test_indices: list[int] = []
    if resolved_test_ratio is not None and resolved_test_ratio > 0.0 and len(dataset) >= 3:
        trainval_indices, test_indices = _stratified_trainval_test_indices(
            encoded_targets,
            test_ratio=resolved_test_ratio,
            seed=resolved_seed,
        )
    trainval_labels = [encoded_targets[index] for index in trainval_indices]
    split_train_indices, split_val_indices = _stratified_train_val_indices(
        trainval_labels,
        train_ratio=resolved_train_ratio,
        seed=resolved_seed,
    )
    train_indices = [trainval_indices[index] for index in split_train_indices]
    val_indices = [trainval_indices[index] for index in split_val_indices]

    ordered_splits: list[tuple[str, list[int]]] = [
        ("train", train_indices),
        ("val", val_indices),
    ]
    if test_indices:
        ordered_splits.append(("test", test_indices))

    for split_name, indices in ordered_splits:
        annotated = annotate_split_rows(
            [metadata_rows[index] for index in indices], split=split_name
        )
        for index, row in zip(indices, annotated, strict=True):
            metadata_rows[index] = row

    root_split = "all" if test_indices else "train+val"
    root_view = DatasetView(
        dataset,
        range(len(dataset)),
        dataset_id=dataset_id,
        variant=variant,
        split=root_split,
        label_mapping=label_mapping,
        target_schema=dataset.get_target_schema(),
        dataset_metadata=copy_dataset_metadata(dataset, sample_count=len(dataset)),
        metadata_rows=metadata_rows or None,
        sample_describe_tree=dataset.sample_describe_tree(),
    )
    return root_view


def _file_cache_digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except FileNotFoundError:
        return "missing"


_FORBIDDEN_LOAD_OPTIONS = frozenset(
    {
        "sensor",
        "representation",
        "download",
        "split_manifest_path",
        "neutral_contract_validation",
        "neutral_group_field",
        "neutral_group_disjoint_splits",
    }
)


def _request_cache_key(request: DatasetLoadRequest) -> tuple[object, ...]:
    normalized_root = (
        str(request.dataset_root.expanduser().resolve())
        if request.dataset_root is not None
        else None
    )
    normalized_source_root = (
        str(request.source_root.expanduser().resolve()) if request.source_root is not None else None
    )
    return (
        request.dataset_id,
        request.modalities,
        request.variant,
        request.task,
        request.sensor,
        request.representation,
        request.download,
        normalized_root,
        normalized_source_root,
        freeze_public_dataset_options_for_cache(request.options),
    )


def _view_cache_key(request: DatasetLoadRequest, build_module: Any) -> tuple[object, ...]:
    key = _request_cache_key(request)
    parts: list[object] = list(key)
    cache_files = getattr(build_module, "population_cache_files", None)
    if cache_files is not None:
        parts.append(tuple((str(path), _file_cache_digest(path)) for path in cache_files(request)))
    cache_token = getattr(build_module, "population_cache_token", None)
    if callable(cache_token):
        parts.append(cache_token(request))
    return tuple(parts)


class _DatasetNamespace:
    """Load registered dataset views or wrap decoded samples for classification."""

    def __init__(self) -> None:
        """Create an empty process-local cache of resolved dataset views."""
        self._view_cache: dict[tuple[object, ...], DatasetView] = {}

    def clear_cache(self) -> None:
        """Clear cached views and open OctoSense package caches.

        This releases process-local cache entries; it does not delete downloaded
        data, persisted packages, or files on disk.
        """
        from octosense.datasets.storage.octosense import clear_cache

        self._view_cache.clear()
        clear_cache()

    def _load_from_card(
        self,
        card: Any,
        *,
        modalities: Sequence[str] | None,
        variant: str | None,
        task: str | None,
        path: str | Path | None,
        sensor: str | None,
        download: str | None,
        representation: str | None,
        options: Mapping[str, object] | None,
    ) -> DatasetView:
        from importlib import import_module

        from octosense.datasets.base import normalize_public_dataset_options
        from octosense.datasets.card import resolve_sources
        from octosense.datasets.catalog import resolve_dataset_task

        normalized_options = normalize_public_dataset_options(options)
        forbidden = sorted(_FORBIDDEN_LOAD_OPTIONS.intersection(normalized_options))
        if forbidden:
            raise ValueError(
                f"datasets.load(..., options=...) does not accept top-level selector or "
                f"removed manifest keys {forbidden!r}; pass sensor/representation/download as "
                "top-level arguments and apply custom splits via view.split_by_sample_ids(...)."
            )

        if download not in {None, "all", "lazy"}:
            raise ValueError(
                f"Unsupported download mode {download!r} for dataset '{card.dataset_id}'; "
                "expected None, 'all', or 'lazy'."
            )

        resolved_variant = card.default.variant if variant is None else str(variant).strip()
        if resolved_variant not in card.variants:
            raise ValueError(
                f"Unsupported variant {variant!r} for dataset '{card.dataset_id}'. "
                f"Supported variants: {sorted(card.variants)}"
            )

        download_mod = None
        if card.access.kind == "public_download":
            download_module_name = f"octosense.datasets.builtin.{card.dataset_id}.download"
            try:
                download_mod = import_module(download_module_name)
            except ModuleNotFoundError as exc:
                if exc.name != download_module_name:
                    raise
        lazy_variants = (
            tuple(getattr(download_mod, "LAZY_VARIANTS", ())) if download_mod is not None else ()
        )
        if download == "lazy" and resolved_variant not in lazy_variants:
            raise ValueError(
                f"Dataset '{card.dataset_id}' variant {resolved_variant!r} does not support "
                "download='lazy'; use download='all' or omit download."
            )
        lazy = download == "lazy" or (download is None and resolved_variant in lazy_variants)

        if modalities is None:
            resolved_modalities: tuple[str, ...] = (card.default.modality,)
        else:
            if isinstance(modalities, str):
                raise TypeError(
                    "datasets.load(..., modalities=...) expects a sequence of modality names"
                )
            normalized_mods = [str(item).strip() for item in modalities if str(item).strip()]
            if not normalized_mods:
                raise ValueError(
                    f"datasets.load(..., modalities=...) requires at least one modality for "
                    f"dataset '{card.dataset_id}'."
                )
            if len(set(normalized_mods)) != len(normalized_mods):
                raise ValueError(
                    "datasets.load(..., modalities=...) received duplicate modality entries"
                )
            unknown_mods = [mod for mod in normalized_mods if mod not in card.modalities]
            if unknown_mods:
                raise ValueError(
                    f"Unsupported modalities {unknown_mods!r} for dataset '{card.dataset_id}'. "
                    f"Supported modalities: {sorted(card.modalities)}"
                )
            resolved_modalities = tuple(normalized_mods)

        primary_modality = resolved_modalities[0]
        primary_spec = card.modalities[primary_modality]
        if primary_spec.sensors:
            resolved_sensor = sensor
            if resolved_sensor is None and primary_modality == card.default.modality:
                resolved_sensor = card.default.sensor
            if resolved_sensor is None or resolved_sensor not in primary_spec.sensors:
                raise ValueError(
                    f"Dataset '{card.dataset_id}' modality '{primary_modality}' requires "
                    f"sensor in {list(primary_spec.sensors)}; got {sensor!r}."
                )
        else:
            if sensor is not None:
                raise ValueError(
                    f"Dataset '{card.dataset_id}' modality '{primary_modality}' does not "
                    f"declare sensors; got sensor={sensor!r}."
                )
            resolved_sensor = None

        if representation is None:
            variant_sources = card.variants[resolved_variant].sources
            variant_reps = [
                rep
                for rep in primary_spec.representations
                if (
                    f"{primary_modality}/{resolved_sensor}/{rep}"
                    if resolved_sensor is not None
                    else f"{primary_modality}/{rep}"
                )
                in variant_sources
            ]
            if (
                primary_modality == card.default.modality
                and resolved_sensor == card.default.sensor
                and card.default.representation in variant_reps
            ):
                resolved_representation = card.default.representation
            elif len(variant_reps) == 1:
                resolved_representation = variant_reps[0]
            elif (
                primary_modality == card.default.modality and resolved_sensor == card.default.sensor
            ):
                resolved_representation = card.default.representation
            elif len(primary_spec.representations) == 1:
                resolved_representation = next(iter(primary_spec.representations))
            elif not variant_reps:
                sensor_desc = f" with sensor '{resolved_sensor}'" if resolved_sensor else ""
                raise ValueError(
                    f"Dataset '{card.dataset_id}' variant '{resolved_variant}' does not "
                    f"provide modality '{primary_modality}'{sensor_desc}."
                )
            else:
                raise ValueError(
                    f"Dataset '{card.dataset_id}' modality '{primary_modality}' requires "
                    f"an explicit representation from {sorted(variant_reps)}."
                )
        else:
            resolved_representation = str(representation).strip()
            if resolved_representation not in primary_spec.representations:
                raise ValueError(
                    f"Unsupported representation {representation!r} for dataset "
                    f"'{card.dataset_id}' modality '{primary_modality}'. "
                    f"Supported representations: {sorted(primary_spec.representations)}"
                )

        resolved_task, _ = resolve_dataset_task(card.dataset_id, task, variant=resolved_variant)

        ordered_sources = []
        seen_source_ids: set[str] = set()
        for mod_name in resolved_modalities:
            mod_spec = card.modalities[mod_name]
            mod_sensor = resolved_sensor if mod_spec.sensors else None
            if resolved_representation in mod_spec.representations:
                mod_rep = resolved_representation
            elif len(mod_spec.representations) == 1:
                mod_rep = next(iter(mod_spec.representations))
            else:
                raise ValueError(
                    f"Representation {resolved_representation!r} is not supported by modality "
                    f"{mod_name!r} of dataset '{card.dataset_id}'."
                )
            for source_file in resolve_sources(
                card,
                variant=resolved_variant,
                modality=mod_name,
                representation=mod_rep,
                sensor=mod_sensor,
            ):
                if source_file.source_id not in seen_source_ids:
                    seen_source_ids.add(source_file.source_id)
                    ordered_sources.append(source_file)

        freeze_public_dataset_options_for_cache(normalized_options)

        resolved_download = download
        source_root: Path | None = None
        if path is not None:
            dataset_root: Path | None = Path(path).expanduser().resolve()
        elif os.environ.get("OCTOSENSE_DATASETS_ROOT"):
            dataset_root = resolve_dataset_root(card.dataset_id, override=None)
        elif download == "all":
            if card.access.kind != "public_download":
                url = card.access.application_url or card.access.release_url
                raise ValueError(
                    f"{card.dataset_id} requires publisher-authorized local data. "
                    f"Follow {url}, then pass path= to the extracted source root."
                )
            cache_base = Path(
                os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
            ).expanduser()
            cache_root = (
                cache_base / "octosense" / "datasets" / card.dataset_id / "release"
            ).resolve()
            if download_mod is None:
                download_mod = import_module(
                    f"octosense.datasets.builtin.{card.dataset_id}.download"
                )
            dataset_root = download_mod.acquire_sources(tuple(ordered_sources), cache_root)
        elif lazy:
            if card.access.kind != "public_download":
                url = card.access.application_url or card.access.release_url
                raise ValueError(
                    f"{card.dataset_id} requires publisher-authorized local data. "
                    f"Follow {url}, then pass path= to the extracted source root."
                )
            cache_base = Path(
                os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
            ).expanduser()
            cache_root = (
                cache_base / "octosense" / "datasets" / card.dataset_id / "release"
            ).resolve()
            cache_root.mkdir(parents=True, exist_ok=True)
            dataset_root = cache_root
            resolved_download = "lazy"
        else:
            dataset_root = None
            if card.access.kind == "public_download":
                cache_base = Path(
                    os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache"
                ).expanduser()
                source_root = (
                    cache_base / "octosense" / "datasets" / card.dataset_id / "release"
                ).resolve()

        build_request = DatasetLoadRequest(
            dataset_id=card.dataset_id,
            variant=resolved_variant,
            modalities=resolved_modalities,
            task=resolved_task,
            sensor=resolved_sensor,
            representation=resolved_representation,
            download=resolved_download,
            dataset_root=dataset_root,
            source_root=source_root,
            options=normalized_options,
        )
        build_mod = import_module(f"octosense.datasets.builtin.{card.dataset_id}.build")
        cache_key = _view_cache_key(build_request, build_mod)
        cached = self._view_cache.get(cache_key)
        if cached is not None:
            return cached

        view = build_mod.build_population(build_request)
        if not isinstance(view, DatasetView):
            raise TypeError(f"Dataset builder {card.dataset_id!r} returned an invalid population")
        portable_request = replace(
            build_request,
            dataset_root=(dataset_root if path is not None else None),
            source_root=(
                None
                if path is not None
                else (dataset_root if dataset_root is not None else source_root)
            ),
            options=copy.deepcopy(build_request.options),
        )
        if view.load_request is None:
            view.load_request = portable_request
        elif path is None and view.load_request.dataset_root is not None:
            view.load_request = replace(
                view.load_request,
                dataset_root=None,
                source_root=view.load_request.source_root or dataset_root,
            )

        self._view_cache[cache_key] = view
        return view

    def load(
        self,
        dataset_id: str,
        *,
        modalities: Sequence[str] | None = None,
        variant: str | None = None,
        task: str | None = None,
        path: str | Path | None = None,
        sensor: str | None = None,
        download: str | None = None,
        representation: str | None = None,
        options: Mapping[str, object] | None = None,
    ) -> DatasetView:
        """Load a registered dataset population with its declared data and task contracts."""
        from octosense.datasets.catalog import get_dataset_card

        card = get_dataset_card(dataset_id)
        return self._load_from_card(
            card,
            modalities=modalities,
            variant=variant,
            task=task,
            path=path,
            sensor=sensor,
            download=download,
            representation=representation,
            options=options,
        )


dataset = _DatasetNamespace()


def load(
    dataset_id: str | None = None,
    *,
    backend: str = "source",
    modalities: Sequence[str] | None = None,
    variant: str | None = None,
    task: str | None = None,
    path: str | Path | None = None,
    sensor: str | None = None,
    download: str | None = None,
    representation: str | None = None,
    options: Mapping[str, object] | None = None,
) -> DatasetView:
    """Load a dataset from source files or an exported OctoSense package.

    Always returns an unsplit or package-backed :class:`DatasetView`. Partition
    it with ``view.split(scheme)`` or ``view.split_by_sample_ids(...)``.
    """
    if backend == "octosense":
        if any(value is not None for value in (sensor, download, representation)):
            raise ValueError("Source selectors require backend='source'")
        from octosense.datasets.storage.octosense import load_view

        if path is None:
            raise ValueError("backend='octosense' requires an explicit package path")
        return load_view(
            dataset_id,
            path,
            modalities=modalities,
            variant=variant,
            task=task,
            options=options,
        )
    if backend != "source":
        raise ValueError(f"Unknown dataset backend: {backend!r}; expected 'source' or 'octosense'")
    if dataset_id is None or not str(dataset_id).strip():
        raise ValueError("backend='source' requires a non-empty dataset_id")
    return dataset.load(
        str(dataset_id),
        sensor=sensor,
        download=download,
        representation=representation,
        modalities=modalities,
        variant=variant,
        task=task,
        path=path,
        options=options,
    )


def save(
    view: DatasetView,
    path: str | Path,
    *,
    data_version: str | None = None,
    chunk_length: int | None = None,
) -> Path:
    """Persist a dataset view as a portable OctoSense dataset package."""
    from octosense.datasets.storage.octosense import save_view

    return save_view(
        view,
        path,
        data_version=data_version,
        chunk_length=chunk_length,
    )


def download(
    dataset_id: str,
    *,
    root: str | Path | None = None,
    part: str | None = None,
    force: bool = False,
) -> Path:
    """Fetch a dataset release or a named part and return its local directory.

    Args:
        dataset_id (str): Registered dataset identifier.
        root (str or Path, optional): Destination directory for this dataset.
            When omitted, use the dataset's directory under
            ``OCTOSENSE_DATASETS_ROOT``.
        part (str, optional): Release part listed on the dataset page. Some
            datasets require a selection. Others provide a default release.
        force (bool, optional): Request a fresh transfer even when the selected
            data is present. Defaults to ``False``.

    Returns:
        Path: The local dataset root. Follow the dataset's preparation steps
        before passing this directory to :func:`octosense.datasets.load`.

    Raises:
        ValueError: If acquisition is unavailable, a required selection is
            missing, or the destination cannot be resolved.
    """
    from octosense.datasets.storage.downloader import download_dataset

    return download_dataset(dataset_id, root=root, part=part, force=force)


__all__ = [
    "download",
    "from_tensor",
    "load",
    "save",
]
