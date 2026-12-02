"""Shared classification and structured-output task-head helpers for canonical models."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch

TargetSchema = dict[str, tuple[int, ...]]

_POSE_JOINT_KEYS = frozenset({"num_joints", "joint_dims", "predict_bbox"})
_POSE_KEYPOINT_KEYS = frozenset({"num_keypoints", "keypoint_dims"})
TASK_HEAD_OVERRIDE_KEYS = (
    frozenset({"num_classes", "target_schema"}) | _POSE_JOINT_KEYS | _POSE_KEYPOINT_KEYS
)


def _positive_int(value: object, *, key: str, owner: str) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{owner} {key} must be a positive int, got {value!r}")
    if value <= 0:
        raise ValueError(f"{owner} {key} must be a positive int, got {value!r}")
    return int(value)


def normalize_target_schema(
    entry_overrides: Mapping[str, object],
    *,
    owner: str = "model",
) -> TargetSchema | None:
    """Normalize explicit ``target_schema`` or pose shorthand keys into a canonical schema.

    Returns ``None`` when no structured target specification is complete yet.
    Raises ``ValueError`` if ``num_classes`` is combined with structured target keys
    or if any dimension is non-positive.
    """
    has_num_classes = entry_overrides.get("num_classes") is not None
    raw_schema = entry_overrides.get("target_schema")
    has_joint_shorthand = any(entry_overrides.get(k) is not None for k in _POSE_JOINT_KEYS)
    has_keypoint_shorthand = any(entry_overrides.get(k) is not None for k in _POSE_KEYPOINT_KEYS)
    has_any_structured = raw_schema is not None or has_joint_shorthand or has_keypoint_shorthand

    if has_num_classes and has_any_structured:
        raise ValueError(
            f"{owner} accepts either num_classes or target_schema/pose fields, not both."
        )
    if not has_any_structured:
        return None
    if raw_schema is not None and (has_joint_shorthand or has_keypoint_shorthand):
        raise ValueError(
            f"{owner} accepts either target_schema or pose shorthand fields, not both."
        )
    if has_joint_shorthand and has_keypoint_shorthand:
        raise ValueError(
            f"{owner} cannot combine num_joints/joint_dims with num_keypoints/keypoint_dims."
        )

    if raw_schema is not None:
        if not isinstance(raw_schema, Mapping) or not raw_schema:
            raise ValueError(
                f"{owner} target_schema must be a non-empty mapping of field -> positive int shape."
            )
        normalized: TargetSchema = {}
        for field_name, raw_dims in raw_schema.items():
            name = str(field_name).strip()
            if not name:
                raise ValueError(f"{owner} target_schema keys must be non-empty strings.")
            if (
                isinstance(raw_dims, (str, bytes))
                or not isinstance(raw_dims, Sequence)
                or not raw_dims
            ):
                raise ValueError(
                    f"{owner} target_schema[{name!r}] must be a non-empty sequence of "
                    f"positive ints, got {raw_dims!r}."
                )
            dims = tuple(
                _positive_int(dim, key=f"target_schema[{name!r}]", owner=owner) for dim in raw_dims
            )
            normalized[name] = dims
        return normalized

    if has_joint_shorthand:
        raw_num_joints = entry_overrides.get("num_joints")
        if raw_num_joints is None:
            return None
        num_joints = _positive_int(raw_num_joints, key="num_joints", owner=owner)
        raw_joint_dims = entry_overrides.get("joint_dims")
        joint_dims = (
            2
            if raw_joint_dims is None
            else _positive_int(raw_joint_dims, key="joint_dims", owner=owner)
        )
        predict_bbox = bool(entry_overrides.get("predict_bbox", False))
        schema: TargetSchema = {"joints": (num_joints, joint_dims)}
        if predict_bbox:
            schema["bbox"] = (4,)
        return schema

    raw_num_keypoints = entry_overrides.get("num_keypoints")
    if raw_num_keypoints is None:
        return None
    num_keypoints = _positive_int(raw_num_keypoints, key="num_keypoints", owner=owner)
    raw_keypoint_dims = entry_overrides.get("keypoint_dims")
    keypoint_dims = (
        2
        if raw_keypoint_dims is None
        else _positive_int(raw_keypoint_dims, key="keypoint_dims", owner=owner)
    )
    return {"joints": (num_keypoints, keypoint_dims)}


def target_schema_total_dim(target_schema: Mapping[str, Sequence[int]]) -> int:
    """Return the flattened prediction width required by ``target_schema``."""
    return sum(math.prod(int(dim) for dim in dims) for dims in target_schema.values())


def resolve_task_head_spec(
    *,
    num_classes: int | None = None,
    target_schema: Mapping[str, Sequence[int]] | None = None,
    num_joints: int | None = None,
    joint_dims: int | None = None,
    predict_bbox: bool | None = None,
    num_keypoints: int | None = None,
    keypoint_dims: int | None = None,
    owner: str = "model",
) -> tuple[int | None, TargetSchema | None, int]:
    """Validate and resolve either classification logits or a structured regression head."""
    raw: dict[str, object] = {}
    if num_classes is not None:
        raw["num_classes"] = num_classes
    if target_schema is not None:
        raw["target_schema"] = target_schema
    if num_joints is not None:
        raw["num_joints"] = num_joints
    if joint_dims is not None:
        raw["joint_dims"] = joint_dims
    if predict_bbox is not None:
        raw["predict_bbox"] = predict_bbox
    if num_keypoints is not None:
        raw["num_keypoints"] = num_keypoints
    if keypoint_dims is not None:
        raw["keypoint_dims"] = keypoint_dims

    resolved_schema = normalize_target_schema(raw, owner=owner)
    if resolved_schema is not None:
        return None, resolved_schema, target_schema_total_dim(resolved_schema)

    if num_classes is None:
        raise ValueError(
            f"{owner} requires either num_classes or target_schema (or num_joints/num_keypoints)."
        )
    resolved_classes = _positive_int(num_classes, key="num_classes", owner=owner)
    return resolved_classes, None, resolved_classes


def split_structured_outputs(
    flat: torch.Tensor,
    target_schema: Mapping[str, tuple[int, ...]],
) -> dict[str, torch.Tensor]:
    """Slice and reshape a flat ``(batch, total_dim)`` prediction into structured outputs."""
    if flat.ndim != 2:
        raise ValueError(
            f"Expected 2D flat predictions (batch, dim), got shape {tuple(flat.shape)}"
        )
    expected_total = target_schema_total_dim(target_schema)
    if int(flat.shape[1]) != expected_total:
        raise ValueError(
            f"Structured output width mismatch: expected {expected_total}, got {int(flat.shape[1])}"
        )
    batch_size = int(flat.shape[0])
    outputs: dict[str, torch.Tensor] = {}
    offset = 0
    for field_name, dims in target_schema.items():
        width = math.prod(dims)
        outputs[field_name] = flat[:, offset : offset + width].reshape(batch_size, *dims)
        offset += width
    return outputs


__all__ = [
    "TASK_HEAD_OVERRIDE_KEYS",
    "TargetSchema",
    "normalize_target_schema",
    "resolve_task_head_spec",
    "split_structured_outputs",
    "target_schema_total_dim",
]
