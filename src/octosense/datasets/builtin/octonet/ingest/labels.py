"""OctoNet activity vocabularies for the full release and explicit CSV cohorts."""

from __future__ import annotations

from collections.abc import Iterable
from functools import lru_cache

from octosense.datasets.catalog import get_dataset_binding_payload, get_dataset_label_metadata
from octosense.datasets.core.task_binding import task_vocabulary_labels

_TASK_ID = "activity"


@lru_cache(maxsize=1)
def activity_labels() -> tuple[str, ...]:
    """Return the ordered activity names referenced by the activity task."""
    payload = get_dataset_binding_payload("octonet", binding_kind="task", binding_id=_TASK_ID)
    labels = task_vocabulary_labels(payload, owner="octonet/metadata/full-label.yaml")
    if not labels or len(set(labels)) != len(labels):
        raise ValueError("octonet/metadata/full-label.yaml must declare unique, non-empty labels")
    return labels


def activity_label_mapping(activities: Iterable[str] | None = None) -> dict[str, int]:
    """Encode the full vocabulary or an explicitly ordered activity selection."""
    if activities is None:
        labels = activity_labels()
    else:
        labels = tuple(activities)
        if not labels or len(set(labels)) != len(labels):
            raise ValueError("OctoNet activities must be non-empty and unique")
        require_known_activities(labels)
    return {name: index for index, name in enumerate(labels)}


def require_known_activities(activities: Iterable[str]) -> None:
    """Reject activity names that are absent from the declared vocabulary."""
    known = set(activity_labels())
    unknown = sorted({str(name) for name in activities} - known)
    if unknown:
        raise ValueError(
            f"OctoNet activities {unknown} are not declared in octonet/metadata/full-label.yaml"
        )


def tutorial_activities() -> tuple[str, ...]:
    """Return the tutorial cohort in its declared order, using global activity IDs."""
    task = get_dataset_binding_payload("octonet", binding_kind="task", binding_id=_TASK_ID)
    payload = get_dataset_label_metadata("octonet", task["label_files"]["tutorial"])
    if payload.get("label_file") != task["label_file"]:
        raise ValueError("OctoNet tutorial labels must reference the activity task label_file")
    activities = payload.get("activities")
    if (
        not isinstance(activities, list)
        or not activities
        or any(not isinstance(name, str) or not name.strip() for name in activities)
        or len(set(activities)) != len(activities)
    ):
        raise ValueError("OctoNet tutorial-label.yaml must declare unique, non-empty activities")
    require_known_activities(activities)
    return tuple(activities)


__all__ = [
    "activity_label_mapping",
    "activity_labels",
    "require_known_activities",
    "tutorial_activities",
]
