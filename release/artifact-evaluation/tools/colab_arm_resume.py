"""Persist and reuse completed paired arms across private Colab runs."""

from __future__ import annotations

import hashlib
import importlib.metadata
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any


def atomic_bytes(path: Path, content: bytes) -> None:
    """Publish a complete file without exposing a partially written receipt."""
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as handle:
            temporary = Path(handle.name)
            handle.write(content)
            handle.flush()
            os.fsync(handle.fileno())
        temporary.replace(path)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)


def _encoded(value: Any) -> bytes:
    return (json.dumps(value, sort_keys=True, indent=2) + "\n").encode("utf-8")


def selection_environment(env: dict[str, str]) -> dict[str, str]:
    return {
        key: value for key, value in sorted(env.items())
        if key.startswith("OCTOSENSE_T4_")
        or key in {"OCTOSENSE_SAMPLE_LIMIT", "OCTOSENSE_SEED"}
    }


def runtime_identity(hardware: dict[str, Any]) -> dict[str, Any]:
    """Keep performance results bound to the machine and numeric libraries used."""
    result = dict(hardware)
    result["cpu_count"] = os.cpu_count()
    cpu_info = Path("/proc/cpuinfo")
    if cpu_info.is_file():
        result["cpu_model"] = next(
            (line.split(":", 1)[1].strip() for line in cpu_info.read_text().splitlines()
             if line.startswith("model name")), None,
        )
    versions = {}
    for name in ("numpy", "scipy", "h5py", "pandas"):
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            versions[name] = None
    result["numeric_libraries"] = versions
    return result


def discover_inputs(
    pairs_root: Path,
    protocol: dict[str, Any],
    dataset_root: Path,
    env: dict[str, str],
    cache: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Use the reference's input-only entry point once per shared dataset selection."""
    split = dict(protocol["split"])
    if protocol["dataset"] == "hupr":
        for field in ("data_format", "model_input_shape", "preload_representation"):
            split.pop(field, None)
    cache_key = json.dumps({
        "dataset": protocol["dataset"], "root": str(dataset_root.resolve()),
        "split": split, "selection": selection_environment(env),
        "hupr_cache": env.get("OCTOSENSE_HUPR_CAPTURE_CACHE"),
        "hupr_archive": env.get("OCTOSENSE_HUPR_MAP_ARCHIVE"),
    }, sort_keys=True)
    if cache_key in cache:
        return cache[cache_key]
    with tempfile.TemporaryDirectory(prefix="octosense-paired-inputs-") as directory:
        manifest = Path(directory) / "inputs.json"
        completed = subprocess.run(
            [sys.executable, str(pairs_root / protocol["pair_key"] / "without_octosense.py"),
             "--dataset-path", str(dataset_root), "--output-dir", directory,
             "--device", "cpu", "--input-manifest", str(manifest)],
            env=env, capture_output=True, text=True, check=False,
        )
        if completed.returncode or not manifest.is_file():
            raise RuntimeError(
                f"Paired input verification failed for {protocol['pair_key']}: "
                f"{completed.stderr[-2000:]}"
            )
        source = json.loads(manifest.read_text(encoding="utf-8"))
    for field in ("source_sha256", "file_count", "split_sample_id_sha256", "sample_counts"):
        if not source.get(field):
            raise ValueError(f"Paired input manifest lacks {field}")
    # Model-specific reference imports are already covered by the candidate digest.
    source.pop("reference_modules", None)
    cache[cache_key] = source
    return source


def make_identity(
    *, candidate: str, protocol_sha: str, initial_state_sha: str,
    epochs: int, batch_size: int, workers: int, device: str,
    runtime: dict[str, Any], source: dict[str, Any], env: dict[str, str],
    framework_import: str | None,
) -> dict[str, Any]:
    return {
        "version": 1, "candidate_sha256": candidate, "protocol_sha256": protocol_sha,
        "initial_state_sha256": initial_state_sha, "epochs": epochs,
        "batch_size": batch_size, "num_workers": workers, "device": str(device),
        "runtime": runtime, "source": source, "selection": selection_environment(env),
        "framework_import": framework_import,
    }


def receipt_errors(payload, identity, protocol, protocol_sha, arm, compare) -> list[str]:
    errors = compare.receipt_errors(payload, protocol, protocol_sha, arm)
    for field in ("epochs", "batch_size", "initial_state_sha256"):
        if payload.get(field) != identity[field]:
            errors.append(field)
    for field in ("sample_counts", "split_sample_id_sha256"):
        if payload.get(field) != identity["source"][field]:
            errors.append(field)
    hardware = payload.get("hardware", {})
    if hardware.get("device") != identity["device"]:
        errors.append("device")
    for field in ("gpu_name", "machine", "python_version", "torch_version", "cuda_version", "cudnn_version"):
        if hardware.get(field) != identity["runtime"].get(field):
            errors.append(field)
    if payload.get("framework_import") != identity["framework_import"]:
        errors.append("framework_import")
    observed = payload.get("actual_epochs_completed")
    valid_budget = type(observed) is int and 0 < observed <= identity["epochs"]
    if not valid_budget or (
        observed < identity["epochs"]
        and not (protocol.get("early_stopping") and payload.get("termination_reason") == "early_stopping")
    ):
        errors.append("actual_epochs_completed")
    return errors


def find_completed(results: Path, pair_key: str, arm: str, identity, protocol, protocol_sha, compare):
    """Accept only a committed, intact receipt with matching effective execution inputs."""
    base = (results / "paired_ae").resolve()
    for marker in sorted(base.glob(f"*/{pair_key}/{arm}/resume.json"), reverse=True):
        try:
            if not marker.resolve().is_relative_to(base):
                continue
            record = json.loads(marker.read_text(encoding="utf-8"))
            result = marker.with_name("result.json")
            if record.get("identity") != identity or not result.resolve().is_relative_to(base):
                continue
            content = result.read_bytes()
            if hashlib.sha256(content).hexdigest() != record.get("sha256"):
                continue
            payload = json.loads(content)
            if receipt_errors(payload, identity, protocol, protocol_sha, arm, compare):
                continue
            return {"content": content, "source_run_id": record["run_id"]}
        except (OSError, ValueError, KeyError, TypeError, AttributeError):
            continue
    return None


def publish_completed(destination: Path, content: bytes, identity, run_id: str, source_run_id=None):
    """Commit the receipt first, then its reusable completion marker."""
    result = destination / "result.json"
    atomic_bytes(result, content)
    mode = "reused" if source_run_id is not None else "fresh"
    record = {
        "identity": identity, "run_id": run_id,
        "source_run_id": source_run_id or run_id, "execution_mode": mode,
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    atomic_bytes(destination / "resume.json", _encoded(record))
    return record
