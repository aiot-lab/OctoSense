"""Shared neutral harness for paired Artifact Evaluation runs.

This module MUST NEVER import ``octosense`` or ``demo``. It provides CLI setup,
deterministic seeding, synchronized timing (``Clock``), peak GPU memory reporting,
canonical split/state digests, protocol loading, and standardized ``result.json``
serialization shared fairly by both arms.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import platform
import random
import statistics
import sys
import time
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np  # noqa: E402
import torch  # noqa: E402

NEUTRAL_DIR = Path(__file__).resolve().parent
PAIRS_DIR = NEUTRAL_DIR.parent
AE_ROOT = PAIRS_DIR.parent
PROTOCOL_DIR = NEUTRAL_DIR / "protocol"

CANONICAL_PAIR_KEYS: tuple[str, ...] = (
    "widar3_stfnet",
    "widar3_rfnet",
    "widar3_units",
    "widargait_stfnet",
    "widargait_rfnet",
    "widargait_units",
    "mmfi_wifi_resnet18",
    "xrf55_wifi_resnet18",
    "octonet_mmwave_resnet18",
    "hupr_resnet18",
    "hupr_stfnet",
    "hupr_rfnet",
    "hupr_units",
)


def list_protocol_keys() -> list[str]:
    """Return the canonical Table 2 ordered list of pair keys that have protocol JSONs."""
    available = {path.stem for path in PROTOCOL_DIR.glob("*.json")}
    ordered = [key for key in CANONICAL_PAIR_KEYS if key in available]
    extras = sorted(available - set(ordered))
    return ordered + extras


def load_protocol(pair_key: str) -> tuple[dict[str, Any], str]:
    """Load ``protocol/<pair_key>.json`` and return ``(payload, sha256_hex)``."""
    protocol_path = PROTOCOL_DIR / f"{pair_key}.json"
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocol JSON not found for pair '{pair_key}': {protocol_path}")
    raw = protocol_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Protocol JSON must be a JSON object: {protocol_path}")
    return payload, hashlib.sha256(raw).hexdigest()


def set_determinism(seed: int) -> None:
    """Apply strict deterministic settings across Python, NumPy, and PyTorch."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    torch.use_deterministic_algorithms(True, warn_only=False)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    random.seed(int(seed))
    np.random.seed(int(seed))
    torch.manual_seed(int(seed))
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(int(seed))


def setup(
    pair_key: str,
    argv: Sequence[str] | None = None,
) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse common paired-experiment CLI arguments, load frozen protocol, and seed determinism."""
    parser = argparse.ArgumentParser(description=f"Paired AE workflow for {pair_key}")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--no-preload", action="store_true", default=False)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args(list(argv) if argv is not None else None)

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested (--device cuda) but is unavailable on this host"
        )

    protocol, protocol_sha = load_protocol(pair_key)
    cfg = copy.deepcopy(protocol)
    cfg["protocol_sha256"] = protocol_sha
    if args.epochs is not None:
        if int(args.epochs) <= 0:
            raise ValueError(f"--epochs must be positive, got {args.epochs}")
        cfg["epochs"] = int(args.epochs)
    if args.batch_size is not None:
        if int(args.batch_size) <= 0:
            raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
        cfg["batch_size"] = int(args.batch_size)

    set_determinism(int(cfg["seed"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    return args, cfg


def synchronize_device(device: str | torch.device | None) -> None:
    """Synchronize asynchronous device execution before taking timing boundaries."""
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)
    elif dev.type == "mps":
        sync = getattr(torch.mps, "synchronize", None)
        if callable(sync):
            sync()


def reset_peak_memory(device: str | torch.device | None) -> None:
    """Reset CUDA peak-memory counters when running on a CUDA device."""
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(dev)


def peak_memory_gb(device: str | torch.device | None) -> float | None:
    """Return peak allocated CUDA memory in GiB, or ``None`` on non-CUDA devices."""
    if device is None:
        return None
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        return float(torch.cuda.max_memory_allocated(dev)) / float(1024**3)
    return None


class Timer:
    """Context manager measuring synchronized wall-clock duration in seconds."""

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = device
        self._start: float = 0.0
        self.elapsed_sec: float = 0.0

    def __enter__(self) -> Timer:
        synchronize_device(self.device)
        self._start = time.perf_counter()
        return self

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        synchronize_device(self.device)
        self.elapsed_sec = time.perf_counter() - self._start


class Clock:
    """Synchronized first-batch and per-epoch timer for manual training loops."""

    def __init__(self, device: str | torch.device | None = None) -> None:
        self.device = device
        self.first_batch_sec: float | None = None
        self.epoch_times_sec: list[float] = []
        reset_peak_memory(device)

    @contextmanager
    def batch(self) -> Iterator[None]:
        if self.first_batch_sec is None:
            synchronize_device(self.device)
            started = time.perf_counter()
            yield
            synchronize_device(self.device)
            self.first_batch_sec = time.perf_counter() - started
        else:
            yield

    @contextmanager
    def epoch(self) -> Iterator[None]:
        synchronize_device(self.device)
        started = time.perf_counter()
        yield
        synchronize_device(self.device)
        self.epoch_times_sec.append(time.perf_counter() - started)


def summarize_epoch_times(epoch_times_sec: Sequence[float]) -> dict[str, float | None]:
    """Compute mean and median epoch duration in seconds."""
    values = [float(v) for v in epoch_times_sec]
    if not values:
        return {"mean_epoch_sec": None, "median_epoch_sec": None}
    return {
        "mean_epoch_sec": float(statistics.mean(values)),
        "median_epoch_sec": float(statistics.median(values)),
    }


def split_digest(split_to_ids: Mapping[str, Sequence[str]]) -> dict[str, str]:
    """Compute canonical SHA-256 digests over sorted sample IDs per split and overall."""
    canonical_splits: dict[str, list[str]] = {
        str(split): sorted(str(sample_id) for sample_id in ids)
        for split, ids in sorted(split_to_ids.items())
    }
    digests: dict[str, str] = {}
    for split, ids in canonical_splits.items():
        encoded = json.dumps(ids, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        digests[split] = hashlib.sha256(encoded).hexdigest()
    overall_encoded = json.dumps(
        canonical_splits, separators=(",", ":"), sort_keys=True, ensure_ascii=True
    ).encode("utf-8")
    digests["overall"] = hashlib.sha256(overall_encoded).hexdigest()
    return digests


def apply_prefix(
    state_dict: Mapping[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
    """Prepend ``prefix`` to every key in ``state_dict`` (no-op when prefix is empty)."""
    if not prefix:
        return {str(k): v for k, v in state_dict.items()}
    return {f"{prefix}{k}": v for k, v in state_dict.items()}


def strip_prefix(
    state_dict: Mapping[str, torch.Tensor], prefix: str
) -> dict[str, torch.Tensor]:
    """Remove leading ``prefix`` from keys in ``state_dict`` if present."""
    if not prefix:
        return {str(k): v for k, v in state_dict.items()}
    result: dict[str, torch.Tensor] = {}
    for key, value in state_dict.items():
        text = str(key)
        result[text.removeprefix(prefix)] = value
    return result


def state_digest(state_dict: Mapping[str, torch.Tensor]) -> str:
    """Compute a deterministic SHA-256 digest over tensor keys, metadata, and raw bytes."""
    hasher = hashlib.sha256()
    for key in sorted(state_dict):
        tensor = state_dict[key].detach().cpu().contiguous()
        header = f"{key}|{tensor.dtype}|{tuple(tensor.shape)}|".encode("utf-8")
        hasher.update(header)
        raw_bytes = tensor.reshape(-1).view(torch.uint8).numpy().tobytes()
        hasher.update(raw_bytes)
    return hasher.hexdigest()


def collect_hardware_info(device: str | torch.device) -> dict[str, Any]:
    """Collect neutral runtime hardware metadata."""
    dev = torch.device(device)
    gpu_name: str | None = None
    if dev.type == "cuda" and torch.cuda.is_available():
        gpu_name = torch.cuda.get_device_name(dev)
    return {
        "device": str(dev),
        "device_type": dev.type,
        "gpu_name": gpu_name,
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python_version": sys.version.split()[0],
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
    }


def write_result(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write a standardized paired result payload as formatted JSON."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, default=str) + "\n",
        encoding="utf-8",
    )
    return out_path


def record(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    *,
    split_ids: Mapping[str, Sequence[str]],
    metrics: Mapping[str, Any],
    first_batch_sec: float | None,
    epoch_times_sec: Sequence[float],
    peak_memory_gb: float | None,
    arm: str,
) -> dict[str, Any]:
    """Serialize standardized ``result.json`` and print a one-line summary."""
    epoch_list = [float(v) for v in epoch_times_sec]
    epoch_summary = summarize_epoch_times(epoch_list)
    primary_metric = str(cfg["primary_metric"])
    primary_split = str(cfg["primary_metric_split"])
    primary_key = f"{primary_split}_{primary_metric}"
    primary_value = metrics.get(primary_key, metrics.get(primary_metric))
    split_digests = split_digest(split_ids)

    payload: dict[str, Any] = {
        "pair_key": str(cfg["pair_key"]),
        "arm": str(arm),
        "seed": int(cfg["seed"]),
        "epochs": int(cfg["epochs"]),
        "batch_size": int(cfg["batch_size"]),
        "protocol_sha256": str(cfg["protocol_sha256"]),
        "split_sample_id_sha256": split_digests,
        "sample_counts": {str(k): len(v) for k, v in split_ids.items()},
        "primary_metric": primary_metric,
        "primary_metric_split": primary_split,
        "primary_metric_value": primary_value,
        "metrics": dict(metrics),
        "first_batch_sec": None if first_batch_sec is None else float(first_batch_sec),
        "epoch_times_sec": epoch_list,
        "mean_epoch_sec": epoch_summary["mean_epoch_sec"],
        "median_epoch_sec": epoch_summary["median_epoch_sec"],
        "peak_memory_gb": None if peak_memory_gb is None else float(peak_memory_gb),
        "hardware": collect_hardware_info(args.device),
    }
    write_result(Path(args.output_dir) / "result.json", payload)
    summary = {
        "pair_key": payload["pair_key"],
        "arm": payload["arm"],
        "epochs": payload["epochs"],
        "primary_metric_value": payload["primary_metric_value"],
        "first_batch_sec": payload["first_batch_sec"],
        "mean_epoch_sec": payload["mean_epoch_sec"],
        "peak_memory_gb": payload["peak_memory_gb"],
        "split_overall_sha": split_digests["overall"],
    }
    print(json.dumps(summary, sort_keys=True))
    return payload


def record_clock(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    clock: Clock,
    *,
    split_ids: Mapping[str, Sequence[str]],
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Record a ``without_octosense`` run measured by :class:`Clock`."""
    return record(
        args,
        cfg,
        split_ids=split_ids,
        metrics=metrics,
        first_batch_sec=clock.first_batch_sec,
        epoch_times_sec=clock.epoch_times_sec,
        peak_memory_gb=peak_memory_gb(args.device),
        arm="without_octosense",
    )


def record_octosense_run(
    args: argparse.Namespace,
    cfg: Mapping[str, Any],
    run: Mapping[str, Any],
) -> dict[str, Any]:
    """Record a ``with_octosense`` run from a plain pipeline result dictionary."""
    splits_raw = (run.get("split_manifest") or {}).get("splits") or {}
    split_ids = {
        str(name): [str(sid) for sid in payload.get("sample_ids", [])]
        for name, payload in splits_raw.items()
        if isinstance(payload, dict)
    }
    timing = run.get("timing") or {}
    first_batch_sec = timing.get("first_batch_sec")
    epoch_times_sec = [float(v) for v in timing.get("epoch_durations_sec") or []]
    peak_mb = timing.get("peak_memory_mb")
    peak_gb = (
        float(peak_mb) / 1024.0
        if (peak_mb is not None and torch.device(args.device).type == "cuda")
        else None
    )
    metrics_envelope = run.get("metrics") or {}
    metrics = (
        metrics_envelope.get("metrics")
        if isinstance(metrics_envelope, Mapping)
        and isinstance(metrics_envelope.get("metrics"), Mapping)
        else metrics_envelope
    )
    return record(
        args,
        cfg,
        split_ids=split_ids,
        metrics=metrics if isinstance(metrics, Mapping) else {},
        first_batch_sec=first_batch_sec,
        epoch_times_sec=epoch_times_sec,
        peak_memory_gb=peak_gb,
        arm="with_octosense",
    )


__all__ = [
    "AE_ROOT",
    "CANONICAL_PAIR_KEYS",
    "Clock",
    "NEUTRAL_DIR",
    "PAIRS_DIR",
    "PROTOCOL_DIR",
    "Timer",
    "apply_prefix",
    "collect_hardware_info",
    "list_protocol_keys",
    "load_protocol",
    "peak_memory_gb",
    "record",
    "record_clock",
    "record_octosense_run",
    "reset_peak_memory",
    "set_determinism",
    "setup",
    "split_digest",
    "state_digest",
    "strip_prefix",
    "summarize_epoch_times",
    "synchronize_device",
    "write_result",
]
