"""Dataset-owned task-binding/materialization helpers."""

from __future__ import annotations

import copy
from collections.abc import Mapping
from typing import Any


def _binding_string_list(
    payload: Any,
    *,
    field_name: str,
    owner: str,
) -> list[str]:
    if payload is None or payload == "":
        return []
    if not isinstance(payload, list):
        raise TypeError(f"{owner} field '{field_name}' must be a list.")
    return [str(value) for value in payload]


def _binding_mapping(
    payload: Any,
    *,
    field_name: str,
    owner: str,
) -> dict[str, Any]:
    if payload is None or payload == "":
        return {}
    if not isinstance(payload, dict):
        raise TypeError(f"{owner} field '{field_name}' must be a mapping.")
    return {str(key): value for key, value in payload.items()}


def _binding_shape_value(
    payload: Any,
    *,
    field_name: str,
    owner: str,
) -> list[object]:
    if payload is None or payload == "":
        return []
    if not isinstance(payload, list):
        raise TypeError(f"{owner} field '{field_name}' must be a list.")
    return list(payload)


def _default_dataset_slot_shape(*, target_kind: str) -> list[object] | None:
    if str(target_kind).strip() == "categorical_label":
        return []
    return None


def task_vocabulary_labels(
    task_binding: Mapping[str, Any],
    *,
    owner: str = "task binding",
) -> tuple[str, ...]:
    """Return declared ordered class labels from a task definition payload."""
    raw_labels = task_binding.get("labels")
    if raw_labels is not None and raw_labels != "":
        return tuple(_binding_string_list(raw_labels, field_name="labels", owner=owner))

    label_space = task_binding.get("label_space")
    if label_space is None or label_space == "":
        return ()
    if not isinstance(label_space, Mapping):
        raise TypeError(f"{owner} field 'label_space' must be a mapping.")

    nested_labels = label_space.get("labels")
    if nested_labels is not None and nested_labels != "":
        return tuple(
            _binding_string_list(nested_labels, field_name="label_space.labels", owner=owner)
        )

    vocabulary = label_space.get("vocabulary")
    if vocabulary is None or vocabulary == "":
        return ()
    if not isinstance(vocabulary, Mapping):
        raise TypeError(f"{owner} field 'label_space.vocabulary' must be a mapping.")
    vocab_labels = vocabulary.get("labels")
    if vocab_labels is None or vocab_labels == "":
        return ()
    return tuple(
        _binding_string_list(
            vocab_labels,
            field_name="label_space.vocabulary.labels",
            owner=owner,
        )
    )


def _normalize_leakage_keys(
    leakage_keys: list[str],
    *,
    owner: str,
) -> list[str]:
    normalized: list[str] = []
    seen: set[str] = set()
    for raw_key in leakage_keys:
        key = str(raw_key).strip()
        if not key:
            raise ValueError(f"{owner} leakage_keys entries must be non-empty strings.")
        if key in seen:
            continue
        seen.add(key)
        normalized.append(key)
    return normalized


def resolve_dataset_task_binding_payload(
    task_binding: dict[str, Any],
    *,
    owner: str,
) -> dict[str, object]:
    """Compile dataset-local binding payload without duplicating canonical task semantics."""

    from octosense.tasks.definitions import load as load_task_definition

    binding_id = str(task_binding.get("binding_id") or "").strip()
    if not binding_id:
        raise ValueError(f"{owner} task_binding payload is missing binding_id.")
    task_id = str(task_binding.get("task_id") or "").strip()
    if not task_id:
        raise ValueError(f"{owner} task binding '{binding_id}' must declare canonical task_id.")

    task_spec = load_task_definition(task_id)
    semantic_schema = task_spec.target_schema

    labels = list(
        task_vocabulary_labels(
            task_binding,
            owner=f"{owner} task binding '{binding_id}'",
        )
    )

    target_binding = task_binding.get("target_binding", {})
    if target_binding is None or target_binding == "":
        target_binding = {}
    if not isinstance(target_binding, dict):
        raise TypeError(
            f"{owner} task binding '{binding_id}' field 'target_binding' must be a mapping."
        )

    field_mapping = _binding_mapping(
        target_binding.get("fields"),
        field_name="target_binding.fields",
        owner=f"{owner} task binding '{binding_id}'",
    )
    shape_source = _binding_mapping(
        target_binding.get("shape_source"),
        field_name="target_binding.shape_source",
        owner=f"{owner} task binding '{binding_id}'",
    )
    slots: dict[str, object] = {}
    dataset_target_schema: dict[str, object] = {}
    for semantic_field in semantic_schema.fields:
        concrete_field = field_mapping.get(semantic_field)
        if concrete_field is None or concrete_field == "":
            raise ValueError(
                f"{owner} task binding '{binding_id}' must declare target_binding.fields."
                f"{semantic_field} for canonical task_id '{task_id}'."
            )
        concrete_field_name = str(concrete_field)
        slot_payload: dict[str, object] = {"concrete_field": concrete_field_name}
        slot_shape = _default_dataset_slot_shape(target_kind=semantic_schema.target_kind)
        if semantic_field in shape_source:
            raw_shape_source = shape_source[semantic_field]
            if raw_shape_source is not None and raw_shape_source != "":
                if not isinstance(raw_shape_source, dict):
                    raise TypeError(
                        f"{owner} task binding '{binding_id}' field "
                        f"'target_binding.shape_source.{semantic_field}' must be a mapping."
                    )
                resolved_shape_source = copy.deepcopy(raw_shape_source)
                slot_payload["shape_source"] = resolved_shape_source
                if "value" in resolved_shape_source:
                    slot_shape = _binding_shape_value(
                        resolved_shape_source.get("value"),
                        field_name=f"target_binding.shape_source.{semantic_field}.value",
                        owner=f"{owner} task binding '{binding_id}'",
                    )
        if slot_shape is not None:
            slot_payload["shape"] = list(slot_shape)
            dataset_target_schema[concrete_field_name] = list(slot_shape)
        slots[semantic_field] = slot_payload

    concrete_schema: dict[str, object] = {"slots": slots}
    binding_payload: dict[str, object] = {
        "task": binding_id,
        "task_id": task_id,
        "target_schema": concrete_schema,
    }

    if labels:
        binding_payload["labels"] = labels

    leakage_keys = _normalize_leakage_keys(
        _binding_string_list(
            task_binding.get("leakage_keys"),
            field_name="leakage_keys",
            owner=f"{owner} task binding '{binding_id}'",
        ),
        owner=f"{owner} task binding '{binding_id}'",
    )
    if leakage_keys:
        binding_payload["leakage_keys"] = leakage_keys

    if dataset_target_schema:
        binding_payload["dataset_target_schema"] = dataset_target_schema
    return binding_payload


def resolve_materialized_task_identity(
    materialization: Mapping[str, Any],
    *,
    owner: str,
) -> tuple[str, dict[str, object]]:
    """Resolve canonical task identity plus dataset-local target layout."""

    task_id = str(materialization.get("task_id", "")).strip()
    if not task_id:
        raise ValueError(f"{owner} is missing canonical task_id.")
    target_schema = materialization.get("target_schema")
    if target_schema is None or target_schema == "":
        return task_id, {}
    if not isinstance(target_schema, Mapping):
        raise ValueError(f"{owner} is missing dataset-local target_schema.")

    return task_id, {str(key): value for key, value in target_schema.items()}


def canonical_task_semantics(task_id: str) -> tuple[str, str]:
    """Resolve canonical task/target semantics from ``octosense.tasks`` only."""

    from octosense.tasks.definitions import load as load_task_definition

    task_spec = load_task_definition(task_id)
    return str(task_spec.kind), str(task_spec.target_schema.target_kind)


def _resolve_target_field_bridge_payload(
    binding_payload: Mapping[str, Any],
    *,
    owner: str,
) -> dict[str, str]:
    target_binding = binding_payload.get("target_binding")
    if not isinstance(target_binding, dict):
        raise TypeError(f"{owner} task binding must define mapping field 'target_binding'.")
    field_mapping = target_binding.get("fields")
    if not isinstance(field_mapping, dict):
        raise TypeError(f"{owner} task binding must define mapping field 'target_binding.fields'.")

    bridge = {
        str(semantic_field): str(concrete_field)
        for semantic_field, concrete_field in field_mapping.items()
        if str(semantic_field).strip() and str(concrete_field).strip()
    }
    if not bridge:
        raise ValueError(
            f"{owner} task binding must declare at least one target_binding.fields entry."
        )
    return bridge


def resolve_target_field_bridge_from_task_binding(
    dataset_id: str,
    task_binding: str,
    *,
    owner: str,
) -> dict[str, str]:
    """Resolve canonical->dataset target field mapping from a dataset task binding."""

    from octosense.datasets.catalog import get_dataset_binding_payload

    resolved_dataset_id = str(dataset_id)
    resolved_binding_id = str(task_binding)
    try:
        binding_payload = get_dataset_binding_payload(
            resolved_dataset_id,
            binding_kind="task",
            binding_id=resolved_binding_id,
        )
    except KeyError as exc:
        message = str(exc)
        if message.startswith("'") and message.endswith("'"):
            message = message[1:-1]
        raise ValueError(
            f"Unsupported binding_id {resolved_binding_id!r} while resolving {owner}. {message}"
        ) from exc
    return _resolve_target_field_bridge_payload(binding_payload, owner=owner)


def materialize_dataset_target_schema(
    binding_payload: Mapping[str, object],
    *,
    task_binding: Mapping[str, Any],
    owner: str,
    include_slots_and_leakage: bool = False,
    require_nonempty_fields: bool = False,
) -> dict[str, object]:
    """Build the dataset-local target schema mapping from a resolved task binding."""

    dataset_target_schema = binding_payload.get("dataset_target_schema")
    resolved_shapes = (
        dict(dataset_target_schema) if isinstance(dataset_target_schema, dict) else {}
    )
    target_binding = task_binding.get("target_binding")
    if not isinstance(target_binding, dict):
        raise TypeError(f"{owner} must define mapping field 'target_binding'.")
    field_mapping = target_binding.get("fields")
    if not isinstance(field_mapping, dict):
        raise TypeError(f"{owner} must define mapping field 'target_binding.fields'.")
    if require_nonempty_fields:
        if not field_mapping:
            raise ValueError(f"{owner} must declare at least one target_binding.fields entry.")
        for semantic_field, concrete_field_value in field_mapping.items():
            if not str(semantic_field or "").strip() or not str(concrete_field_value or "").strip():
                raise ValueError(f"{owner} must not contain empty target_binding.fields entries.")

    materialized_schema: dict[str, object] = {}
    for concrete_field_value in field_mapping.values():
        concrete_field = str(concrete_field_value or "").strip()
        if not concrete_field:
            raise ValueError(f"{owner} must not contain empty concrete target fields.")
        shape = resolved_shapes.get(concrete_field, [])
        if not isinstance(shape, list):
            raise TypeError(
                f"{owner} dataset_target_schema.{concrete_field} must resolve to a list shape."
            )
        materialized_schema[concrete_field] = list(shape)

    if include_slots_and_leakage:
        concrete_schema = binding_payload.get("target_schema")
        if isinstance(concrete_schema, dict) and isinstance(concrete_schema.get("slots"), dict):
            materialized_schema["slots"] = concrete_schema["slots"]
        leakage_keys = task_binding.get("leakage_keys")
        if leakage_keys is not None:
            materialized_schema["leakage_keys"] = list(leakage_keys)
    return materialized_schema


__all__ = [
    "canonical_task_semantics",
    "materialize_dataset_target_schema",
    "resolve_target_field_bridge_from_task_binding",
    "resolve_dataset_task_binding_payload",
    "resolve_materialized_task_identity",
    "task_vocabulary_labels",
]
