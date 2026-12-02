"""Semantic validation for benchmark specs."""

from __future__ import annotations

from octosense.specs.schemas.benchmark import (
    BENCHMARK_SPEC_KIND,
    DEFAULT_BENCHMARK_API_VERSION,
    BenchmarkSpec,
)


def _require_non_blank(value: str | None, *, field_name: str) -> str:
    normalized = str(value or "").strip()
    if not normalized:
        raise ValueError(f"{field_name} is required")
    return normalized


def validate_semantics(spec: BenchmarkSpec) -> BenchmarkSpec:
    """Validate benchmark semantics without reaching into runtime owners."""

    if spec.kind != BENCHMARK_SPEC_KIND:
        raise ValueError(f"BenchmarkSpec.kind must be {BENCHMARK_SPEC_KIND!r}, got {spec.kind!r}")
    api_version = _require_non_blank(spec.api_version, field_name="BenchmarkSpec.api_version")
    if api_version != DEFAULT_BENCHMARK_API_VERSION:
        raise ValueError(
            f"BenchmarkSpec.api_version must be {DEFAULT_BENCHMARK_API_VERSION!r}, "
            f"got {spec.api_version!r}"
        )

    dataset = spec.dataset
    dataset_id = _require_non_blank(
        dataset.dataset_id, field_name="BenchmarkSpec.dataset.dataset_id"
    )
    if not dataset.modalities:
        raise ValueError("BenchmarkSpec.dataset.modalities must be a non-empty list")
    if any(not str(item).strip() for item in dataset.modalities):
        raise ValueError("BenchmarkSpec.dataset.modalities cannot contain blank entries")
    if len(set(dataset.modalities)) != len(dataset.modalities):
        raise ValueError("BenchmarkSpec.dataset.modalities must not contain duplicates")

    _require_non_blank(spec.task, field_name="BenchmarkSpec.task")
    from octosense.datasets.catalog import dataset_cards

    if dataset_id in dataset_cards():
        _require_non_blank(dataset.task, field_name="BenchmarkSpec.dataset.task")

    transform = spec.transform
    has_preset = bool(str(transform.preset_id or "").strip())
    has_steps = bool(transform.steps)
    if has_preset and has_steps:
        raise ValueError("TransformSpec cannot declare both preset_id and steps")
    if not has_preset and transform.params:
        raise ValueError("TransformSpec.params is only allowed when preset_id is used")
    if has_steps:
        for index, step in enumerate(transform.steps):
            if not str(step.operator_id).strip():
                raise ValueError(f"TransformSpec.steps[{index}].operator_id is required")

    model = spec.model
    _require_non_blank(model.model_id, field_name="BenchmarkSpec.model.model_id")

    runtime = spec.runtime
    if runtime.batch_size <= 0:
        raise ValueError("RuntimeSpec.batch_size must be positive")
    if runtime.epochs <= 0:
        raise ValueError("RuntimeSpec.epochs must be positive")
    if runtime.num_workers < 0:
        raise ValueError("RuntimeSpec.num_workers must be >= 0")
    if runtime.max_samples_per_split is not None and runtime.max_samples_per_split <= 0:
        raise ValueError("RuntimeSpec.max_samples_per_split must be positive when provided")
    for split_name, limit in runtime.max_samples_by_split.items():
        if not str(split_name).strip() or int(limit) <= 0:
            raise ValueError(
                "RuntimeSpec.max_samples_by_split requires non-empty split names "
                "and positive limits"
            )
    if runtime.training is not None:
        training = runtime.training
        if training.scheduler is None and training.scheduler_params:
            raise ValueError("RuntimeSpec.training.scheduler_params requires a scheduler")
        if training.scheduler_params.get("step", "per_epoch") != "per_epoch":
            raise ValueError("RuntimeSpec.training.scheduler_params.step must be 'per_epoch'")
        early_stopping = training.early_stopping
        if early_stopping is not None:
            unknown = early_stopping.keys() - {"monitor", "mode", "patience"}
            if unknown:
                raise ValueError(f"Unsupported early_stopping parameters: {sorted(unknown)}")
            if (
                early_stopping.get("monitor", "val_loss") != "val_loss"
                or early_stopping.get("mode", "min") != "min"
            ):
                raise ValueError("early_stopping requires monitor='val_loss' and mode='min'")
            patience = early_stopping.get("patience")
            if type(patience) is not int or patience <= 0:
                raise ValueError("RuntimeSpec.training.early_stopping.patience must be positive")
        if training.checkpoint is not None and training.checkpoint not in {"best", "final"}:
            raise ValueError("RuntimeSpec.training.checkpoint must be 'best' or 'final'")
    if runtime.seed < 0:
        raise ValueError("RuntimeSpec.seed must be >= 0")
    _require_non_blank(runtime.device, field_name="RuntimeSpec.device")
    return spec


__all__ = ["validate_semantics"]
