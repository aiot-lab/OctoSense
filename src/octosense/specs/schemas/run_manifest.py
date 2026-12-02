"""Manifest of files written by a completed component training run."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import asdict, dataclass, fields
from pathlib import PurePosixPath
from typing import Any, Self

RUN_MANIFEST_KIND = "RunManifest"
RUN_MANIFEST_ARTIFACT_SCHEMA_VERSION = 3
_REQUIRED_ARTIFACTS = {"result", "checkpoint"}
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True, slots=True)
class RunManifest:
    """Relative artifact paths and SHA-256 hashes for one finished training run."""

    run_id: str
    device: str
    checkpoint: str
    artifact_paths: dict[str, str]
    artifact_hashes: dict[str, str]
    kind: str = RUN_MANIFEST_KIND
    artifact_schema_version: int = RUN_MANIFEST_ARTIFACT_SCHEMA_VERSION
    status: str = "completed"

    def __post_init__(self) -> None:
        if self.kind != RUN_MANIFEST_KIND or self.status != "completed":
            raise ValueError("RunManifest must describe a completed training run")
        if self.artifact_schema_version != RUN_MANIFEST_ARTIFACT_SCHEMA_VERSION:
            raise ValueError(
                "RunManifest artifact_schema_version must be "
                f"{RUN_MANIFEST_ARTIFACT_SCHEMA_VERSION}"
            )
        for name in ("run_id", "device"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value.strip():
                raise ValueError(f"RunManifest {name} must be a nonempty string")
        if self.checkpoint not in ("best", "final"):
            raise ValueError("RunManifest checkpoint must be 'best' or 'final'")
        if not isinstance(self.artifact_paths, Mapping) or not isinstance(
            self.artifact_hashes, Mapping
        ):
            raise TypeError("RunManifest artifact_paths and artifact_hashes must be mappings")
        if set(self.artifact_paths) != _REQUIRED_ARTIFACTS or set(self.artifact_hashes) != (
            _REQUIRED_ARTIFACTS
        ):
            raise ValueError("RunManifest must register one result and one checkpoint with hashes")
        for name, path in self.artifact_paths.items():
            if not isinstance(path, str) or not path or "\\" in path or ":" in path:
                raise ValueError(f"RunManifest artifact {name!r} requires a relative POSIX path")
            relative = PurePosixPath(path)
            if relative.is_absolute() or ".." in relative.parts or not relative.parts:
                raise ValueError(f"RunManifest artifact {name!r} requires a relative POSIX path")
        if len({PurePosixPath(p) for p in self.artifact_paths.values()}) != len(
            self.artifact_paths
        ):
            raise ValueError("RunManifest artifact paths must be distinct")
        for name, digest in self.artifact_hashes.items():
            if not isinstance(digest, str) or not _SHA256.fullmatch(digest):
                raise ValueError(f"RunManifest artifact {name!r} requires a SHA-256 hex digest")

    def to_dict(self) -> dict[str, Any]:
        """Serialize run metadata, relative paths, and file digests."""
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: Mapping[str, Any]) -> Self:
        """Parse a complete manifest with an explicit schema version."""
        if not isinstance(payload, Mapping):
            raise TypeError("RunManifest must be a mapping")
        keys = {field.name for field in fields(cls)}
        if set(payload) != keys:
            missing = sorted(keys - set(payload))
            unexpected = sorted(set(payload) - keys, key=str)
            raise ValueError(f"RunManifest fields are invalid: {missing=}, {unexpected=}")
        return cls(**payload)
