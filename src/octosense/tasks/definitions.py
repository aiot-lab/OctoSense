"""Canonical task definitions and task-owned semantic schema types."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from octosense.core.contracts import TaskOutputSpec

TaskKind = Literal["classification", "pose", "localization", "respiration", "gait"]
LabelSchemaKind = Literal["categorical", "structured", "continuous"]


def _freeze_strings(values: Sequence[str] | None) -> tuple[str, ...]:
    if not values:
        return ()
    return tuple(str(value) for value in values)


def _require_declared_task_id(task_id: str, *, kind: TaskKind | None = None) -> str:
    if not isinstance(task_id, str):
        raise TypeError("Task identity must be provided as a canonical task_id string.")
    if not task_id:
        raise ValueError("Task identity must be a non-empty canonical task id.")
    if kind is not None and not task_id.startswith(f"{kind}/"):
        raise ValueError(f"Task '{task_id}' does not match declared kind '{kind}'.")
    return task_id


@dataclass(frozen=True)
class LabelSpaceSpec:
    """Task-owned semantic label namespace.

    Concrete dataset-local label ids, names, vocabularies, and payload fields
    are owned by dataset task declarations, not by ``octosense.tasks``.
    """

    namespace: str
    schema_kind: LabelSchemaKind
    description: str = ""


@dataclass(frozen=True)
class TargetSchemaSpec:
    """Task-owned semantic target contract.

    ``fields`` and ``shape`` describe canonical semantic slots only. Dataset
    task declarations own concrete metadata columns, payload fields, and tensor
    shapes used to instantiate these semantics.
    """

    target_kind: str
    fields: tuple[str, ...] = ()
    shape: tuple[str | int, ...] = ()
    description: str = ""


@dataclass(frozen=True, init=False)
class TaskSpec:
    """Canonical task schema owned by ``octosense.tasks``."""

    task_id: str
    kind: TaskKind
    label_space: LabelSpaceSpec
    target_schema: TargetSchemaSpec
    output_schema: TaskOutputSpec
    default_metrics: tuple[str, ...]
    display_name: str

    def __init__(
        self,
        *,
        task_id: str,
        kind: TaskKind,
        label_space: LabelSpaceSpec,
        target_schema: TargetSchemaSpec,
        output_schema: TaskOutputSpec,
        default_metrics: Sequence[str] | None = None,
        display_name: str = "",
    ) -> None:
        resolved_task_id = _require_declared_task_id(task_id, kind=kind)
        resolved_metrics = default_metrics or (output_schema.primary_metric,)
        object.__setattr__(self, "task_id", resolved_task_id)
        object.__setattr__(self, "kind", kind)
        object.__setattr__(self, "label_space", label_space)
        object.__setattr__(self, "target_schema", target_schema)
        object.__setattr__(self, "output_schema", output_schema)
        object.__setattr__(self, "default_metrics", _freeze_strings(resolved_metrics))
        object.__setattr__(self, "display_name", display_name or resolved_task_id)

    @property
    def owner_scope(self) -> tuple[str, ...]:
        """Return the semantic fields owned by the canonical task definition."""
        return (
            "task_id",
            "label_space",
            "target_schema",
            "output_schema",
            "default_metrics",
        )


TASK_DEFINITIONS: dict[str, TaskSpec] = {
    "classification/location": TaskSpec(
        task_id="classification/location",
        kind="classification",
        display_name="Location Category Classification",
        label_space=LabelSpaceSpec(
            namespace="location",
            schema_kind="categorical",
            description="Source-defined discrete location or room-occupancy vocabulary.",
        ),
        target_schema=TargetSchemaSpec(
            target_kind="categorical_label",
            fields=("class_label",),
            shape=(),
            description="Discrete location or room-occupancy category from the source vocabulary.",
        ),
        output_schema=TaskOutputSpec(
            task_type="classification",
            output_kind="logits",
            primary_metric="accuracy",
        ),
    ),
    "classification/sign": TaskSpec(
        task_id="classification/sign",
        kind="classification",
        display_name="Sign Classification",
        label_space=LabelSpaceSpec(
            namespace="sign",
            schema_kind="categorical",
            description="Sign-language class labels defined by the dataset task declaration.",
        ),
        target_schema=TargetSchemaSpec(
            target_kind="categorical_label",
            fields=("class_label",),
            shape=(),
            description="Single sign-language class label.",
        ),
        output_schema=TaskOutputSpec(
            task_type="classification",
            output_kind="logits",
            primary_metric="accuracy",
        ),
    ),
    "classification/gesture": TaskSpec(
        task_id="classification/gesture",
        kind="classification",
        display_name="Gesture Classification",
        label_space=LabelSpaceSpec(
            namespace="gesture",
            schema_kind="categorical",
            description=(
                "Gesture label semantics only. Dataset task declarations own concrete "
                "gesture vocabularies and metadata/payload fields."
            ),
        ),
        target_schema=TargetSchemaSpec(
            target_kind="categorical_label",
            fields=("class_label",),
            shape=(),
            description=(
                "Single gesture-class semantic label. Dataset task declarations own the "
                "concrete id/name/value fields that materialize this slot."
            ),
        ),
        output_schema=TaskOutputSpec(
            task_type="classification",
            output_kind="logits",
            primary_metric="accuracy",
        ),
    ),
    "classification/activity": TaskSpec(
        task_id="classification/activity",
        kind="classification",
        display_name="Activity Classification",
        label_space=LabelSpaceSpec(
            namespace="activity",
            schema_kind="categorical",
            description=(
                "Activity label semantics only. Dataset task declarations own concrete "
                "activity/action vocabularies and field names."
            ),
        ),
        target_schema=TargetSchemaSpec(
            target_kind="categorical_label",
            fields=("class_label",),
            shape=(),
            description=(
                "Single activity-class semantic label. Dataset task declarations own the "
                "concrete activity/action field names."
            ),
        ),
        output_schema=TaskOutputSpec(
            task_type="classification",
            output_kind="logits",
            primary_metric="accuracy",
        ),
    ),
    "pose/human_pose": TaskSpec(
        task_id="pose/human_pose",
        kind="pose",
        display_name="Human Pose Estimation",
        label_space=LabelSpaceSpec(
            namespace="human_pose",
            schema_kind="structured",
            description=(
                "Human-pose semantic namespace only. Dataset task declarations own "
                "joint vocabularies, ids, and payload field mappings."
            ),
        ),
        target_schema=TargetSchemaSpec(
            target_kind="structured_pose",
            fields=("pose_keypoints", "pose_extent"),
            shape=("joint_axis", "coordinate_axis"),
            description=(
                "Human-pose semantic target slots. Dataset task declarations own the "
                "concrete joint payload fields and exact tensor layout."
            ),
        ),
        output_schema=TaskOutputSpec(
            task_type="pose",
            output_kind="joint_coordinates",
            primary_metric="mpjpe",
        ),
    ),
    "localization/position": TaskSpec(
        task_id="localization/position",
        kind="localization",
        display_name="Position Localization",
        label_space=LabelSpaceSpec(
            namespace="position",
            schema_kind="continuous",
            description=(
                "Continuous position semantics only. Dataset task declarations own the "
                "concrete coordinate fields and identifiers."
            ),
        ),
        target_schema=TargetSchemaSpec(
            target_kind="coordinates",
            fields=("position",),
            shape=("coordinate_axis",),
            description=(
                "Continuous position semantic target. Dataset task declarations own the "
                "concrete coordinate field names and dimensionality source."
            ),
        ),
        output_schema=TaskOutputSpec(
            task_type="localization",
            output_kind="coordinates",
            primary_metric="mae",
        ),
    ),
    "respiration/rate": TaskSpec(
        task_id="respiration/rate",
        kind="respiration",
        display_name="Respiration Estimation",
        label_space=LabelSpaceSpec(
            namespace="respiration",
            schema_kind="continuous",
            description=(
                "Respiration semantics only. Dataset task declarations own concrete "
                "rate/waveform field names and payload layout."
            ),
        ),
        target_schema=TargetSchemaSpec(
            target_kind="respiration_signal",
            fields=("respiration_signal",),
            shape=("time_axis",),
            description=(
                "Respiration semantic target. Dataset task declarations own whether the "
                "instantiation exposes rate, waveform, or both."
            ),
        ),
        output_schema=TaskOutputSpec(
            task_type="respiration",
            output_kind="waveform",
            primary_metric="rmse",
        ),
    ),
    "gait/identification": TaskSpec(
        task_id="gait/identification",
        kind="gait",
        display_name="Gait Identification",
        label_space=LabelSpaceSpec(
            namespace="identity",
            schema_kind="categorical",
            description=(
                "Identity-label semantics only. Dataset task declarations own subject "
                "or track vocabularies and metadata field mappings."
            ),
        ),
        target_schema=TargetSchemaSpec(
            target_kind="categorical_label",
            fields=("identity_label",),
            shape=(),
            description=(
                "Identity-class semantic label. Dataset task declarations own the "
                "concrete subject/track metadata fields."
            ),
        ),
        output_schema=TaskOutputSpec(
            task_type="gait",
            output_kind="identity_logits",
            primary_metric="accuracy",
        ),
    ),
}

TASK_IDS: tuple[str, ...] = tuple(sorted(TASK_DEFINITIONS))


def supported_task_ids() -> tuple[str, ...]:
    """Return all registered canonical task IDs in sorted order."""
    return TASK_IDS


def load(task_id: str) -> TaskSpec:
    """Return the registered semantic definition of a task.

    Args:
        task_id: Exact registered task identifier, such as
            ``"classification/activity"`` or ``"pose/human_pose"``.

    Returns:
        TaskSpec: Shared task definition containing its semantic label
        namespace, target and output contracts, and default metric names.

    Raises:
        TypeError: If ``task_id`` is not a string.
        ValueError: If ``task_id`` is empty or unregistered.
    """
    resolved = _require_declared_task_id(task_id)
    if resolved not in TASK_DEFINITIONS:
        supported = ", ".join(TASK_IDS)
        raise ValueError(
            f"Unsupported canonical task identity '{task_id}'. Supported canonical ids: {supported}"
        )
    return TASK_DEFINITIONS[resolved]


__all__ = [
    "LabelSchemaKind",
    "LabelSpaceSpec",
    "TASK_DEFINITIONS",
    "TASK_IDS",
    "TargetSchemaSpec",
    "TaskKind",
    "TaskSpec",
    "load",
    "supported_task_ids",
]
