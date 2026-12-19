"""Offline integrity verification for completed component training runs."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from octosense.benchmarks.artifacts.run_manifest import sha256_file
from octosense.specs.schemas.run_manifest import RunManifest

_REQUIRED_TIMING_FIELDS = frozenset({
    "first_batch_sec",
    "epoch_durations_sec",
    "peak_memory_mb",
})
_ALLOWED_TIMING_FIELDS = _REQUIRED_TIMING_FIELDS | {"termination_reason"}
_ALLOWED_TERMINATION_REASONS = frozenset({"epoch_budget", "early_stopping"})


def _read_json_object(path: Path) -> dict[str, Any]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Expected a JSON object at {path.name}")
    return payload


def _finite_number(value: Any) -> bool:
    return type(value) in (int, float) and math.isfinite(value)


def _validate_result(result: dict[str, Any]) -> None:
    if result.keys() != {"metrics", "timing", "split_manifest"}:
        raise ValueError("Result must contain metrics, timing, and split_manifest")
    metrics = result["metrics"]
    if not isinstance(metrics, dict) or not all(_finite_number(v) for v in metrics.values()):
        raise ValueError("Run metrics must be a flat mapping of finite numbers")
    timing = result["timing"]
    if (
        not isinstance(timing, dict)
        or not _REQUIRED_TIMING_FIELDS.issubset(timing.keys())
        or not set(timing.keys()).issubset(_ALLOWED_TIMING_FIELDS)
    ):
        raise ValueError("Run timing fields are missing or unexpected")
    if (
        "termination_reason" in timing
        and timing["termination_reason"] not in _ALLOWED_TERMINATION_REASONS
    ):
        raise ValueError(
            "Run timing termination_reason must be 'epoch_budget' or 'early_stopping'"
        )
    durations = timing["epoch_durations_sec"]
    peak = timing["peak_memory_mb"]
    if (
        not isinstance(durations, list)
        or not durations
        or not all(_finite_number(n) and n >= 0 for n in [timing["first_batch_sec"], *durations])
        or (peak is not None and (not _finite_number(peak) or peak < 0))
    ):
        raise ValueError("Run timing must contain finite, nonnegative measurements")
    manifest = result["split_manifest"]
    splits = manifest.get("splits") if isinstance(manifest, dict) else None
    if not isinstance(splits, dict) or "train" not in splits:
        raise ValueError("Run split_manifest must contain the explicit splits, including train")
    for name, entry in splits.items():
        if not name.strip() or not isinstance(entry, dict) or entry.keys() != {"sample_ids"}:
            raise ValueError(f"Invalid run split manifest entry: {name!r}")
        ids = entry["sample_ids"]
        if ids is not None and (
            not isinstance(ids, list)
            or any(not isinstance(value, str) or not value for value in ids)
        ):
            raise ValueError(f"Run sample IDs for split {name!r} must be strings or unknown (null)")
        if name != "train":
            for label in ("batches", "samples", "count"):
                value = metrics.get(f"{name}_{label}")
                if type(value) is not int or value < 0:
                    raise ValueError(f"Run metric {name}_{label} must be a nonnegative integer")
            accuracy = metrics.get(f"{name}_accuracy")
            if accuracy is not None and not 0 <= accuracy <= 1:
                raise ValueError(f"Run metric {name}_accuracy must be within [0, 1]")


def verify_run(manifest_path: str | Path) -> dict[str, Any]:
    """Check the manifest and file hashes and return the persisted training result."""
    if not isinstance(manifest_path, (str, Path)):
        raise TypeError("verify_run requires the path to run_manifest.json or its directory")
    path = Path(manifest_path).expanduser().absolute()
    if path.is_dir():
        path = path / "run_manifest.json"
    if path.name != "run_manifest.json" or not path.is_file() or path.is_symlink():
        raise ValueError("verify_run requires a run_manifest.json file")
    root = path.parent.resolve()
    manifest = RunManifest.from_dict(_read_json_object(path))
    verified_paths = {}
    for name, relative in manifest.artifact_paths.items():
        artifact = (root / relative).resolve()
        if not artifact.is_relative_to(root) or not artifact.is_file():
            raise ValueError(f"Run artifact {name!r} must be a file inside the output directory")
        if sha256_file(artifact) != manifest.artifact_hashes[name]:
            raise ValueError(f"Run artifact {name!r} failed SHA-256 verification")
        verified_paths[name] = artifact
    result = _read_json_object(verified_paths["result"])
    _validate_result(result)
    return {**result, "run_manifest": manifest.to_dict()}
