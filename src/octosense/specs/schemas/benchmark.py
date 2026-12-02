"""Benchmark schema owned by ``octosense.specs``."""

from __future__ import annotations

from dataclasses import dataclass, field

from octosense.specs.schemas.dataset import DatasetSpec
from octosense.specs.schemas.model import ModelSpec
from octosense.specs.schemas.runtime import RuntimeSpec
from octosense.specs.schemas.transform import TransformSpec

BENCHMARK_SPEC_KIND = "BenchmarkSpec"
DEFAULT_BENCHMARK_API_VERSION = "octosense.benchmarks/v2"
_BENCHMARK_ALLOWED_FIELDS = frozenset(
    {
        "api_version",
        "kind",
        "dataset",
        "task",
        "transform",
        "model",
        "runtime",
        "protocol",
    }
)


@dataclass(slots=True)
class BenchmarkSpec:
    """Declarative benchmark request."""

    api_version: str = DEFAULT_BENCHMARK_API_VERSION
    kind: str = BENCHMARK_SPEC_KIND
    dataset: DatasetSpec = field(default_factory=DatasetSpec)
    task: str | None = None
    transform: TransformSpec = field(default_factory=TransformSpec)
    model: ModelSpec = field(default_factory=ModelSpec)
    runtime: RuntimeSpec = field(default_factory=RuntimeSpec)
    protocol: dict[str, object] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        """Serialize all component specs and shallow-copy the protocol mapping."""
        return {
            "api_version": self.api_version,
            "kind": self.kind,
            "dataset": self.dataset.to_dict(),
            "task": self.task,
            "transform": self.transform.to_dict(),
            "model": self.model.to_dict(),
            "runtime": self.runtime.to_dict(),
            "protocol": dict(self.protocol),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object] | None) -> BenchmarkSpec:
        """Build a benchmark request from its nested serialized components."""
        if payload is None:
            return cls()
        if not isinstance(payload, dict):
            raise TypeError("BenchmarkSpec payload must be a mapping")
        unknown = set(payload) - _BENCHMARK_ALLOWED_FIELDS
        if unknown:
            raise ValueError(
                "BenchmarkSpec contains unsupported fields: "
                f"{', '.join(sorted(str(key) for key in unknown))}"
            )
        if "api_version" not in payload or payload["api_version"] is None:
            api_version = DEFAULT_BENCHMARK_API_VERSION
        else:
            raw_api_version = payload["api_version"]
            if not isinstance(raw_api_version, str):
                raise ValueError(
                    f"BenchmarkSpec.api_version must be {DEFAULT_BENCHMARK_API_VERSION!r}, "
                    f"got {raw_api_version!r}"
                )
            api_version = raw_api_version.strip()
            if api_version != DEFAULT_BENCHMARK_API_VERSION:
                raise ValueError(
                    f"BenchmarkSpec.api_version must be {DEFAULT_BENCHMARK_API_VERSION!r}, "
                    f"got {raw_api_version!r}"
                )
        raw_task = payload.get("task")
        if raw_task is None:
            task = None
        elif isinstance(raw_task, str):
            task = raw_task.strip() or None
        else:
            raise TypeError(
                f"BenchmarkSpec.task must be a task string or null, got {type(raw_task).__name__}"
            )
        return cls(
            api_version=api_version,
            kind=str(payload.get("kind", BENCHMARK_SPEC_KIND) or BENCHMARK_SPEC_KIND),
            dataset=DatasetSpec.from_dict(_mapping(payload.get("dataset"), "dataset")),
            task=task,
            transform=TransformSpec.from_dict(_mapping(payload.get("transform"), "transform")),
            model=ModelSpec.from_dict(_mapping(payload.get("model"), "model")),
            runtime=RuntimeSpec.from_dict(_mapping(payload.get("runtime"), "runtime")),
            protocol=_plain_mapping(payload.get("protocol"), "protocol"),
        )


def _mapping(value: object, field_name: str) -> dict[str, object] | None:
    if value is None:
        return None
    if not isinstance(value, dict):
        raise TypeError(f"BenchmarkSpec.{field_name} must be a mapping")
    return dict(value)


def _plain_mapping(value: object, field_name: str) -> dict[str, object]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError(f"BenchmarkSpec.{field_name} must be a mapping")
    return dict(value)


__all__ = [
    "BENCHMARK_SPEC_KIND",
    "DEFAULT_BENCHMARK_API_VERSION",
    "BenchmarkSpec",
]
