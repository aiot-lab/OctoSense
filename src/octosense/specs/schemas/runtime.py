"""Runtime schema owned by ``octosense.specs``.

The public runtime contract deliberately keeps training controls below
``runtime.training``.  This makes a benchmark recipe self-contained without
creating a second, top-level training schema on :class:`BenchmarkSpec`.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(slots=True)
class TrainingSpec:
    """Optional controls for explicit trainer and loader construction."""

    optimizer: str | None = None
    optimizer_params: dict[str, Any] = field(default_factory=dict)
    loss: str | None = None
    loss_params: dict[str, Any] = field(default_factory=dict)
    scheduler: str | None = None
    scheduler_params: dict[str, Any] = field(default_factory=dict)
    early_stopping: dict[str, Any] | None = None
    checkpoint: str | None = None
    drop_last: bool | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize configured training controls and copy parameter mappings.

        Unset scalar controls and empty parameter dictionaries are omitted.
        """
        payload: dict[str, object] = {}
        for key, value in (
            ("optimizer", self.optimizer),
            ("loss", self.loss),
            ("scheduler", self.scheduler),
            ("checkpoint", self.checkpoint),
            ("drop_last", self.drop_last),
        ):
            if value is not None:
                payload[key] = value
        if self.optimizer_params:
            payload["optimizer_params"] = dict(self.optimizer_params)
        if self.loss_params:
            payload["loss_params"] = dict(self.loss_params)
        if self.scheduler_params:
            payload["scheduler_params"] = dict(self.scheduler_params)
        if self.early_stopping is not None:
            payload["early_stopping"] = dict(self.early_stopping)
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object] | None) -> TrainingSpec:
        """Parse typed training controls.

        Args:
            payload: Training mapping, or ``None`` for defaults. Learning rates
                are specified via ``optimizer_params.lr``. Scheduler and early
                stopping are optional.

        Returns:
            TrainingSpec: Typed execution controls with copied parameter mappings.

        Raises:
            TypeError: If mappings or booleans have the wrong types.
            ValueError: If fields are unknown or the scheduler uses a retired sentinel.
        """
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise TypeError("RuntimeSpec.training must be a mapping")
        payload = dict(payload)
        allowed = {
            "optimizer",
            "optimizer_params",
            "loss",
            "loss_params",
            "scheduler",
            "scheduler_params",
            "early_stopping",
            "checkpoint",
            "drop_last",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(
                "RuntimeSpec.training contains unsupported fields: "
                f"{', '.join(sorted(str(key) for key in unknown))}. "
                "epochs and batch_size belong to RuntimeSpec."
            )
        scheduler = _optional_str(payload.get("scheduler"))
        if scheduler is not None and scheduler.casefold() == "none":
            raise ValueError("RuntimeSpec.training.scheduler accepts null to disable scheduling")
        early_stopping = payload.get("early_stopping")
        return cls(
            optimizer=_optional_str(payload.get("optimizer")),
            optimizer_params=_mapping(payload.get("optimizer_params"), "optimizer_params"),
            loss=_optional_str(payload.get("loss")),
            loss_params=_mapping(payload.get("loss_params"), "loss_params"),
            scheduler=scheduler,
            scheduler_params=_mapping(payload.get("scheduler_params"), "scheduler_params"),
            early_stopping=(
                None if early_stopping is None else _mapping(early_stopping, "early_stopping")
            ),
            checkpoint=_optional_str(payload.get("checkpoint")),
            drop_last=_optional_bool(payload.get("drop_last"), "drop_last"),
        )


@dataclass(slots=True)
class RuntimeSpec:
    """Execution-time overrides for a benchmark run."""

    device: str = "cpu"
    batch_size: int = 32
    epochs: int = 1
    seed: int = 41
    num_workers: int = 0
    deterministic: bool = False
    max_samples_per_split: int | None = None
    max_samples_by_split: dict[str, int] = field(default_factory=dict)
    training: TrainingSpec | None = None

    def to_dict(self) -> dict[str, object]:
        """Serialize runtime settings, emitting optional controls only when set."""
        payload: dict[str, object] = {
            "device": self.device,
            "batch_size": self.batch_size,
            "epochs": self.epochs,
            "seed": self.seed,
            "num_workers": self.num_workers,
        }
        if self.deterministic:
            payload["deterministic"] = True
        if self.max_samples_per_split is not None:
            payload["max_samples_per_split"] = self.max_samples_per_split
        if self.max_samples_by_split:
            payload["max_samples_by_split"] = dict(self.max_samples_by_split)
        if self.training is not None:
            payload["training"] = self.training.to_dict()
        return payload

    @classmethod
    def from_dict(cls, payload: dict[str, object] | None) -> RuntimeSpec:
        """Parse runtime controls and enforce integer and range constraints.

        Args:
            payload: Runtime mapping, or ``None`` for defaults. Integer fields
                accept integers and decimal integer strings, but not booleans.
                ``batch_size``, ``epochs``, and sample limits must be positive;
                ``num_workers`` must be non-negative.

        Returns:
            RuntimeSpec: Parsed runtime settings, including optional training
            controls. Device availability is not checked here.

        Raises:
            TypeError: If the payload or numeric, boolean, or mapping fields have invalid types.
            ValueError: If unknown fields are supplied or a range constraint or nested training
                rule is violated.
        """
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise TypeError("RuntimeSpec payload must be a mapping")
        allowed = {
            "device",
            "batch_size",
            "epochs",
            "seed",
            "num_workers",
            "deterministic",
            "max_samples_per_split",
            "max_samples_by_split",
            "training",
        }
        unknown = set(payload) - allowed
        if unknown:
            raise ValueError(
                "RuntimeSpec contains unsupported fields: "
                f"{', '.join(sorted(str(key) for key in unknown))}"
            )
        return cls(
            deterministic=(
                _optional_bool(payload.get("deterministic", False), "deterministic") or False
            ),
            device=str(payload.get("device", "cpu") or "cpu"),
            batch_size=_runtime_int(payload.get("batch_size", 32), "batch_size", minimum=1),
            epochs=_runtime_int(payload.get("epochs", 1), "epochs", minimum=1),
            seed=_runtime_int(payload.get("seed", 41), "seed"),
            num_workers=_runtime_int(payload.get("num_workers", 0), "num_workers", minimum=0),
            max_samples_per_split=(
                None
                if payload.get("max_samples_per_split") is None
                else _runtime_int(
                    payload["max_samples_per_split"], "max_samples_per_split", minimum=1
                )
            ),
            max_samples_by_split={
                str(key): _runtime_int(value, f"max_samples_by_split[{key!r}]", minimum=1)
                for key, value in _mapping(
                    payload.get("max_samples_by_split"), "max_samples_by_split"
                ).items()
            },
            training=(
                None
                if payload.get("training") is None
                else TrainingSpec.from_dict(_mapping(payload.get("training"), "training"))
            ),
        )


def _runtime_int(value: object, field_name: str, *, minimum: int | None = None) -> int:
    """Parse legacy numeric strings while rejecting bool and opaque objects."""

    if isinstance(value, bool):
        raise TypeError(f"runtime.{field_name} must be an integer, not bool.")
    if isinstance(value, int):
        parsed = value
    elif isinstance(value, str):
        try:
            parsed = int(value)
        except ValueError as exc:
            raise TypeError(f"runtime.{field_name} must be an integer.") from exc
    else:
        raise TypeError(f"runtime.{field_name} must be an integer.")
    if minimum is not None and parsed < minimum:
        raise ValueError(f"runtime.{field_name} must be >= {minimum}.")
    return parsed


def _optional_str(value: object) -> str | None:
    if value is None:
        return None
    normalized = str(value).strip()
    return normalized or None


def _mapping(value: object, field_name: str) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"RuntimeSpec.{field_name} must be a mapping")
    return dict(value)


def _optional_bool(value: object, field_name: str) -> bool | None:
    if value is None:
        return None
    if not isinstance(value, bool):
        raise TypeError(f"RuntimeSpec.{field_name} must be a boolean when provided")
    return value


__all__ = ["RuntimeSpec", "TrainingSpec"]
