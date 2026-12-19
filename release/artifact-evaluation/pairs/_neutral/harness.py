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
import math
import os
import platform
import random
import runpy
import statistics
import sys
import time
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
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
RECEIPT_VERSION = 3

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


def load_protocol(
    pair_key: str, *, hupr_source: str | None = None
) -> tuple[dict[str, Any], str]:
    """Return the effective protocol and its digest, including the selected HuPR input."""
    protocol_path = PROTOCOL_DIR / f"{pair_key}.json"
    if not protocol_path.is_file():
        raise FileNotFoundError(f"Protocol JSON not found for pair '{pair_key}': {protocol_path}")
    raw = protocol_path.read_bytes()
    payload = json.loads(raw.decode("utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"Protocol JSON must be a JSON object: {protocol_path}")
    if hupr_source is not None:
        if payload["dataset"] != "hupr" or hupr_source not in {"raw_adc", "radar_map"}:
            raise ValueError("HuPR input selection requires a HuPR pair and a supported source")
        if payload["split"]["representation"] != hupr_source:
            payload["split"]["representation"] = hupr_source
            raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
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


def _colab_progress(pair_key: str, *, reference: bool) -> Callable[..., None] | None:
    if not (
        os.environ.get("OCTOSENSE_COLAB_EVENTS")
        or os.environ.get("OCTOSENSE_COLAB_EVENT_STREAM") == "1"
    ):
        return None

    emit = runpy.run_path(str(AE_ROOT / "tools" / "colab_events.py"))["emit"]
    arm = "without_octosense" if reference else "with_octosense"
    arm_label = "Without OctoSense" if reference else "With OctoSense"
    context = os.environ.get("OCTOSENSE_COLAB_CONTEXT") or f"Table 2 · {pair_key} · {arm_label}"

    def report(kind: str, label: str, **details: Any) -> None:
        emit(kind, label, context=context, pair=pair_key, arm=arm, **details)

    return report


def setup(
    pair_key: str,
    argv: Sequence[str] | None = None,
    *,
    reference: bool = False,
) -> tuple[argparse.Namespace, dict[str, Any]]:
    """Parse common paired-experiment CLI arguments, load frozen protocol, and seed determinism."""
    parser = argparse.ArgumentParser(description=f"Paired AE workflow for {pair_key}")
    parser.add_argument("--dataset-path", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=0)
    if pair_key.startswith("hupr_"):
        parser.add_argument("--hupr-source", choices=("raw_adc", "radar_map"))
    mode = parser.add_mutually_exclusive_group(required=True) if reference else parser
    mode.add_argument(
        "--initial-state",
        type=Path,
        required=not reference,
        help="Neutral model weights from make_initial_state.py",
    )
    if reference:
        mode.add_argument(
            "--input-manifest", type=Path, help="Inspect reference inputs and exit before training"
        )
    args = parser.parse_args(list(argv) if argv is not None else None)

    if str(args.device).startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA was requested (--device cuda) but is unavailable on this host"
        )

    protocol, protocol_sha = load_protocol(pair_key, hupr_source=getattr(args, "hupr_source", None))
    cfg = copy.deepcopy(protocol)
    cfg["protocol_sha256"] = protocol_sha
    if args.epochs is not None:
        if int(args.epochs) <= 0:
            raise ValueError(f"--epochs must be positive, got {args.epochs}")
        cfg["epochs"] = int(args.epochs)
        if cfg["scheduler"] == "warmup_cosine":
            scheduler_params = cfg["scheduler_params"]
            scheduler_params["total_epochs"] = max(
                int(scheduler_params["total_epochs"]), cfg["epochs"]
            )
    if (os.environ.get("OCTOSENSE_T4_PROFILE") == "1"
            and cfg["epochs"] < protocol["epochs"] and cfg["scheduler"] == "warmup_cosine"):
        cfg["scheduler_params"]["total_epochs"] = cfg["epochs"]
        cfg["scheduler_params"]["warmup_epochs"] = min(
            int(protocol["scheduler_params"]["warmup_epochs"]), cfg["epochs"] // 5
        )
    if args.batch_size is not None:
        if int(args.batch_size) <= 0:
            raise ValueError(f"--batch-size must be positive, got {args.batch_size}")
        cfg["batch_size"] = int(args.batch_size)

    set_determinism(int(cfg["seed"]))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.colab_progress = _colab_progress(pair_key, reference=reference)
    args.colab_train_options = {}
    if args.colab_progress is not None:
        args.colab_train_options["progress"] = args.colab_progress
        args.colab_progress("phase", "Preparing Table 2 inputs", stage="preparing")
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

    def __init__(
        self,
        device: str | torch.device | None = None,
        *,
        progress: Callable[..., None] | None = None,
        config: Mapping[str, Any] | None = None,
        loaders: Mapping[str, torch.utils.data.DataLoader[Any]] | None = None,
    ) -> None:
        self.device = device
        self.first_batch_sec: float | None = None
        self.epoch_times_sec: list[float] = []
        self.best_epoch: int | None = None
        self.evaluation_split: str | None = None
        self.progress = progress
        reset_peak_memory(device)
        if self.progress is not None:
            assert config is not None and loaders is not None
            self.config = config
            self.loaders = loaders
            self.epochs = int(config["epochs"])
            train = loaders["train"]
            self.batch_total = len(train)
            self.progress(
                "line",
                f"TRAIN · {config['with_model']['id']} · {self.epochs} epochs · "
                f"batch {train.batch_size} · {config['optimizer']} · base lr {config['lr']:g} · "
                f"seed {config['seed']} · {device}",
                stage="training",
            )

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
        if self.progress is not None:
            self.batch_number += 1
            now = time.monotonic()
            if now >= self.next_update_at:
                epoch = len(self.epoch_times_sec) + 1
                self.progress(
                    "progress",
                    f"Training · epoch {epoch}/{self.epochs} · "
                    f"batch {self.batch_number}/{self.batch_total}",
                    completed=epoch - 1,
                    total=self.epochs,
                    stage="training",
                    epoch=epoch,
                    batch=self.batch_number,
                    batch_total=self.batch_total,
                )
                self.next_update_at = now + 5

    @contextmanager
    def epoch(self) -> Iterator[None]:
        epoch = len(self.epoch_times_sec) + 1
        if self.progress is not None:
            self.batch_number = 0
            self.next_update_at = time.monotonic()
            self.progress(
                "phase",
                f"Training · epoch {epoch}/{self.epochs}",
                completed=epoch - 1,
                total=self.epochs,
                stage="training",
                epoch=epoch,
            )
        synchronize_device(self.device)
        started = time.perf_counter()
        yield
        synchronize_device(self.device)
        self.epoch_times_sec.append(time.perf_counter() - started)
        if self.progress is not None:
            self.progress(
                "progress",
                f"Training · epoch {epoch}/{self.epochs} complete",
                completed=epoch,
                total=self.epochs,
                stage="training",
                epoch=epoch,
            )

    def before_evaluation(self, split: str, *, inside_last_epoch: bool = False) -> None:
        if self.progress is None:
            return
        completed = len(self.epoch_times_sec)
        if completed < self.epochs and not inside_last_epoch:
            self.progress(
                "line",
                f"Stopped after {completed}/{self.epochs} epochs · early stopping",
                stage="training",
            )
        if inside_last_epoch and completed + 1 != self.epochs:
            return
        name = "TEST" if split == "test" else "EVAL"
        stage = "testing" if split == "test" else "evaluation"
        self.evaluation_split = split
        loader = self.loaders[split]
        checkpoint_epoch = self.best_epoch or (completed + int(inside_last_epoch))
        self.progress(
            "line",
            f"{name} · {split} split · {len(loader.dataset):,} split samples · "
            f"batch {loader.batch_size} · {self.config['checkpoint']} checkpoint, "
            f"epoch {checkpoint_epoch} · "
            f"{self.config['primary_metric']} · {self.device}",
            stage=stage,
        )
        self.progress("phase", f"Evaluating {split} split", completed=0, total=1, stage=stage)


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
    """Hash each split's ordered sample IDs and the complete split mapping."""
    canonical_splits = {}
    for split, ids in split_to_ids.items():
        if not isinstance(ids, Sequence) or isinstance(ids, str) or any(
            not isinstance(sample_id, str) or not sample_id for sample_id in ids
        ):
            raise ValueError(f"Split {split!r} requires ordered, nonempty string sample IDs")
        canonical_splits[split] = list(ids)
    digests: dict[str, str] = {}
    for split, ids in canonical_splits.items():
        encoded = json.dumps(ids, separators=(",", ":"), ensure_ascii=True).encode("utf-8")
        digests[split] = hashlib.sha256(encoded).hexdigest()
    overall_encoded = json.dumps(
        canonical_splits, separators=(",", ":"), sort_keys=True, ensure_ascii=True
    ).encode("utf-8")
    digests["overall"] = hashlib.sha256(overall_encoded).hexdigest()
    return digests


def files_digest(root: Path, files: Iterable[Path]) -> tuple[str, int]:
    """Hash selected paths and bytes, using relative names under the declared root."""
    unique = sorted(set(files))
    if not unique:
        raise ValueError("No input files selected")
    digest = hashlib.sha256()
    for source in unique:
        with source.open("rb") as handle:
            content_hash = hashlib.file_digest(handle, "sha256").hexdigest()
        name = source.relative_to(root) if source.is_relative_to(root) else source.resolve()
        row = [name.as_posix(), content_hash]
        digest.update(json.dumps(row, ensure_ascii=True).encode("ascii") + b"\n")
    return digest.hexdigest(), len(unique)


def write_input_manifest(
    path: Path, root: Path, files: Iterable[Path], split_ids: Mapping[str, Sequence[str]]
) -> None:
    """Record exactly the sources selected by this reference loader, before training."""
    digest, count = files_digest(root, files)
    reference_modules = [
        Path(module.__file__).resolve().relative_to(PAIRS_DIR).as_posix()
        for name, module in sys.modules.items()
        if name in {"_reference_models", "_hupr_reference", "_neutral.hupr_captures"}
        or name.startswith("_reference_models.")
    ]
    write_result(path, {
        "source_sha256": digest, "file_count": count,
        "split_sample_id_sha256": split_digest(split_ids),
        "sample_counts": {key: len(ids) for key, ids in split_ids.items()},
        "reference_modules": sorted(reference_modules),
    })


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


def load_initial_state(
    model: torch.nn.Module, path: Path, *, seed: int, prefix: str = ""
) -> str:
    """Strictly load and verify neutral weights before training starts."""
    state = torch.load(path, map_location="cpu", weights_only=True)
    expected_sha = state_digest(state)
    model.load_state_dict(apply_prefix(state, prefix), strict=True)
    actual_sha = state_digest(strip_prefix(model.state_dict(), prefix))
    if actual_sha != expected_sha:
        raise ValueError(f"Model state does not match the neutral weights at {path}")
    set_determinism(seed)
    return actual_sha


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
    initial_state_sha256: str,
    metrics: Mapping[str, Any],
    first_batch_sec: float | None,
    epoch_times_sec: Sequence[float],
    peak_memory_gb: float | None,
    arm: str,
) -> dict[str, Any]:
    """Serialize standardized ``result.json`` and print a one-line summary."""
    if (
        first_batch_sec is None
        or not math.isfinite(first_batch_sec)
        or first_batch_sec <= 0
    ):
        raise ValueError("The run requires a measured first batch")
    epoch_list = [float(v) for v in epoch_times_sec]
    if not 0 < len(epoch_list) <= cfg["epochs"] or any(
        not math.isfinite(duration) or duration <= 0 for duration in epoch_list
    ):
        raise ValueError("The run requires positive durations for its completed epochs")
    epoch_summary = summarize_epoch_times(epoch_list)
    primary_metric = str(cfg["primary_metric"])
    primary_split = str(cfg["primary_metric_split"])
    primary_value = metrics[f"{primary_split}_{primary_metric}"]
    split_digests = split_digest(split_ids)
    for name in ("train", primary_split):
        if not split_ids[name]:
            raise ValueError(f"Required split {name!r} has no samples")
    for name in split_ids:
        if name == "train":
            continue
        metric_key = f"{name}_{primary_metric}"
        count = metrics[f"{name}_count"]
        if not math.isfinite(metrics[metric_key]) or type(count) is not int or count <= 0:
            raise ValueError(f"{metric_key} requires a finite value and a positive denominator")
    if torch.device(args.device).type == "cuda" and (
        peak_memory_gb is None or not math.isfinite(peak_memory_gb) or peak_memory_gb <= 0
    ):
        raise ValueError("A CUDA run requires a measured GPU memory peak")

    payload: dict[str, Any] = {
        "receipt_version": RECEIPT_VERSION,
        "data_profile": "t4" if os.environ.get("OCTOSENSE_T4_PROFILE") == "1" else "full",
        "pair_key": str(cfg["pair_key"]),
        "arm": str(arm),
        "seed": int(cfg["seed"]),
        "epochs": int(cfg["epochs"]),
        "actual_epochs_completed": len(epoch_list),
        "termination_reason": (
            "early_stopping" if len(epoch_list) < cfg["epochs"] else "epoch_budget"
        ),
        "batch_size": int(cfg["batch_size"]),
        "scheduler": cfg["scheduler"],
        "scheduler_params": dict(cfg["scheduler_params"]),
        "protocol_sha256": str(cfg["protocol_sha256"]),
        "initial_state_sha256": initial_state_sha256,
        "split_sample_id_sha256": split_digests,
        # Table 2 identifies the members of a split independently of iteration order.
        # The ordered digest above also checks that both arms iterate the same IDs.
        "split_membership_sha256": split_digest(
            {name: sorted(ids) for name, ids in split_ids.items()}
        )["overall"],
        "sample_counts": {str(k): len(v) for k, v in split_ids.items()},
        "primary_metric": primary_metric,
        "primary_metric_split": primary_split,
        "primary_metric_value": primary_value,
        "metrics": dict(metrics),
        "first_batch_sec": float(first_batch_sec),
        "epoch_times_sec": epoch_list,
        "mean_epoch_sec": epoch_summary["mean_epoch_sec"],
        "median_epoch_sec": epoch_summary["median_epoch_sec"],
        "peak_memory_gb": None if peak_memory_gb is None else float(peak_memory_gb),
        "hardware": collect_hardware_info(args.device),
    }
    if cfg["dataset"] == "hupr":
        payload["input_representation"] = cfg["split"]["representation"]
    if arm == "with_octosense" and sys.modules.get("octosense") is not None:
        payload["framework_import"] = str(Path(sys.modules["octosense"].__file__).resolve())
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
    initial_state_sha256: str,
    metrics: Mapping[str, Any],
) -> dict[str, Any]:
    """Record a ``without_octosense`` run measured by :class:`Clock`."""
    if clock.progress is not None and (split := clock.evaluation_split) is not None:
        clock.progress(
            "progress",
            f"Evaluation complete · {split}",
            completed=1,
            total=1,
            stage="testing" if split == "test" else "evaluation",
        )
    return record(
        args,
        cfg,
        split_ids=split_ids,
        initial_state_sha256=initial_state_sha256,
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
    *,
    initial_state_sha256: str,
) -> dict[str, Any]:
    """Record a ``with_octosense`` run from a plain pipeline result dictionary."""
    splits_raw = run["split_manifest"]["splits"]
    split_ids = {
        name: payload["sample_ids"]
        for name, payload in splits_raw.items()
    }
    timing = run["timing"]
    peak_mb = timing["peak_memory_mb"]
    if torch.device(args.device).type != "cuda" and peak_mb is not None:
        raise ValueError("Pipeline returned GPU memory for a non-CUDA run")
    peak_gb = float(peak_mb) / 1024.0 if peak_mb is not None else None
    return record(
        args,
        cfg,
        split_ids=split_ids,
        initial_state_sha256=initial_state_sha256,
        metrics=run["metrics"],
        first_batch_sec=timing["first_batch_sec"],
        epoch_times_sec=timing["epoch_durations_sec"],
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
    "RECEIPT_VERSION",
    "Timer",
    "apply_prefix",
    "collect_hardware_info",
    "list_protocol_keys",
    "load_initial_state",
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
