"""Train the current pairs/ scripts with the same source files used for AE LLOC."""

from __future__ import annotations

import hashlib
import json
import math
import os
import runpy
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any
from uuid import uuid4

from count_lloc import compare_pair_lloc
from original_inputs import SPLITS

AE = Path(__file__).resolve().parents[1]
PAIRS = AE / "pairs"
ARMS = ("without_octosense", "with_octosense")
_HARNESS = runpy.run_path(str(PAIRS / "_neutral/harness.py"))
PAIR_KEYS = tuple(_HARNESS["list_protocol_keys"]())
_RUNPY_LOCK = threading.Lock()


def protocol_for(pair: str, *, radar_maps: bool = False) -> dict:
    """Use the same protocol and input selection as the two current scripts."""
    if pair not in PAIR_KEYS:
        raise ValueError(f"Unknown Table 2 pair {pair!r}")
    if radar_maps and not pair.startswith("hupr_"):
        raise ValueError("Precomputed radar maps are supported only for HuPR.")
    source = ("radar_map" if radar_maps else "raw_adc") if pair.startswith("hupr_") else None
    config, sha = _HARNESS["load_protocol"](pair, hupr_source=source)
    if config["pair_key"] != pair or config["dataset"] != pair.split("_")[0]:
        raise ValueError(f"Protocol does not describe {pair!r}")
    return dict(config, protocol_sha256=sha)


def _measured_sources(pair: str) -> dict:
    """Count the current AE sources using the same implementation as the CLI."""
    if pair not in PAIR_KEYS:
        raise ValueError(f"Unknown Table 2 pair {pair!r}")
    with _RUNPY_LOCK:
        counts = compare_pair_lloc(pair)
    if counts["status"] != "measured":
        raise FileNotFoundError(f"Missing training script for {pair}")
    return {arm: counts[arm] for arm in ARMS}


def measure_lloc(pair: str) -> dict[str, int]:
    return {arm: stats["lloc"] for arm, stats in _measured_sources(pair).items()}


def published_lloc(pair: str) -> dict[str, int]:
    """Read the camera-ready values without counting any archived code."""
    paper = protocol_for(pair)["paper"]
    return {ARMS[0]: paper["lloc_wo"], ARMS[1]: paper["lloc_w"]}


def _sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _candidate() -> str:
    with _RUNPY_LOCK:
        identify = runpy.run_path(str(AE / "tools/candidate_runtime.py"))["identify_candidate"]
    return identify(AE.parents[1])[0]


def _train(command: list[str], env: dict[str, str], cwd: Path, log: Path) -> None:
    started = time.monotonic()
    reported = 0
    progress = log.parent / log.stem / "train_loss.jsonl"
    with log.open("x", encoding="utf-8") as output:
        process = subprocess.Popen(
            command, cwd=cwd, env=env, stdout=output, stderr=subprocess.STDOUT
        )
        try:
            while True:
                try:
                    code = process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    code = None
                if progress.is_file():
                    for line in progress.read_text().splitlines(keepends=True)[reported:]:
                        if not line.endswith("\n"):
                            break
                        item = json.loads(line)
                        reported += 1
                        elapsed = (time.monotonic() - started) / 60
                        print(
                            f"{log.parent.parent.name} · {log.stem} · epoch {item['epoch']} "
                            f"· train loss "
                            f"{item['train_loss']:.5f} · {elapsed:.1f} min",
                            flush=True,
                        )
                if code is not None:
                    break
        except BaseException:
            process.terminate()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
            raise
    if code:
        tail = log.read_text(encoding="utf-8", errors="replace")[-3500:]
        raise RuntimeError(f"{log.stem} exited with code {code}. See {log}\n{tail}")


def _validate(row: dict, expected: dict, *, epochs: int, batch_size: int, device: str) -> None:
    for key in (
        "pair_key",
        "arm",
        "protocol_sha256",
        "seed",
        "primary_metric",
        "primary_metric_split",
    ):
        if row[key] != expected[key]:
            raise ValueError(f"Unexpected {key} in {row['arm']} result")
    if (
        row["hardware"]["device_type"] != device
        or row["epochs"] != epochs
        or row["batch_size"] != batch_size
        or not 0 < len(row["epoch_times_sec"]) <= epochs
    ):
        raise ValueError(f"Unexpected device or training budget in {row['arm']} result")
    times = [row["first_batch_sec"], row["mean_epoch_sec"], *row["epoch_times_sec"]]
    if device == "cuda":
        times.append(row["peak_memory_gb"])
    if not all(v is not None and math.isfinite(v) and v > 0 for v in times):
        raise ValueError(f"Missing or invalid measurements in {row['arm']} result")
    score = row["primary_metric_value"]
    if score is None or not math.isfinite(score):
        raise ValueError(f"Missing or invalid primary score in {row['arm']} result")


def _attach_history(row: dict, history: dict, protocol: dict) -> None:
    if history["pair"] != row["pair_key"] or history["arm"] != row["arm"]:
        raise ValueError("Loss history belongs to another pair or arm")
    actual = len(row["epoch_times_sec"])
    es = protocol["early_stopping"]
    if actual < row["epochs"] and (not es or actual <= es["patience"]):
        raise ValueError("Run ended before the permitted early stopping point")
    records = history["history"]
    if len(records) != actual:
        raise ValueError("Missing training epochs")
    n = row["sample_counts"]["train"]
    batch = row["batch_size"]
    used = n - n % batch if protocol["drop_last"] else n
    for epoch, item in enumerate(records, 1):
        if (
            item["epoch"] != epoch
            or item["samples"] != used
            or item["batches"] != math.ceil(used / batch)
            or not math.isfinite(item["train_loss"])
            or item["train_loss"] < 0
        ):
            raise ValueError(f"Invalid train loss or sample count at epoch {epoch}")
    row["epochs_completed"] = actual
    row["train_loss"] = [r["train_loss"] for r in records]
    row["train_samples_per_epoch"] = used
    if actual >= 3:
        score = history["three_epoch_score"]
        if score is None or not math.isfinite(score):
            raise ValueError("Missing primary metric for the three-epoch checkpoint")
        row["first_three"] = dict(
            primary_metric_value=score, mean_epoch_sec=statistics.mean(row["epoch_times_sec"][:3])
        )


def _same_split(a: dict, b: dict) -> bool:
    return all(a[k] == b[k] for k in ("sample_counts", "split_sample_id_sha256"))


def _initial_state(pair: str, root: Path) -> tuple[Path, str]:
    """Generate shared initial weights from the independent model before either arm runs."""
    state = root / "initial_state.pt"
    script = PAIRS / "_neutral/make_initial_state.py"
    receipt = subprocess.check_output(
        [sys.executable, "-P", "-B", str(script), "--pair", pair, "--output", str(state)],
        cwd=root,
        env=dict(os.environ, PYTHONPATH=str(PAIRS), CUDA_VISIBLE_DEVICES=""),
        text=True,
    )
    return state, json.loads(receipt)["initial_state_sha256"]


def run_pair(
    *,
    pair: str,
    data_root: Path,
    results_dir: Path,
    epochs: int = 3,
    workers: int = 2,
    batch_size: int | None = None,
    device: str = "cuda",
    gpu: str | None = None,
    hupr_map_archive: Path | None = None,
) -> dict[str, Any]:
    """Train the two current implementations. Colab supplies the HuPR map archive."""
    digest = _candidate()
    radar_maps = hupr_map_archive is not None
    config = protocol_for(pair, radar_maps=radar_maps)
    if hupr_map_archive is not None:
        if epochs > 3:
            raise ValueError("The HuPR radar-map evaluation supports at most three epochs.")
        hupr_map_archive = hupr_map_archive.expanduser().resolve()
        if not hupr_map_archive.is_file():
            raise FileNotFoundError(hupr_map_archive)
    if epochs < 1 or workers < 0 or (batch_size is not None and batch_size < 1):
        raise ValueError("Invalid training budget")
    data_root = data_root.expanduser().resolve()
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)
    if device not in ("cuda", "cpu"):
        raise ValueError("Select a GPU with CUDA_VISIBLE_DEVICES and use device='cuda'.")
    batch = batch_size or config["batch_size"]
    # The counter supplies the two paths we execute, including each arm's file breakdown.
    measured = _measured_sources(pair)
    lloc = {arm: stats["lloc"] for arm, stats in measured.items()}
    run_dir = results_dir.expanduser().resolve() / pair / uuid4().hex
    if run_dir.is_relative_to(AE):
        raise ValueError("Choose a results directory outside release/artifact-evaluation.")
    run_dir.mkdir(parents=True)
    print(f"New run {run_dir}\nCurrent AE LLOC {lloc}", flush=True)
    arms = {}
    sources = {}
    with tempfile.TemporaryDirectory(prefix="octosense-table2-") as tmp:
        # Keep the training frame's source path identical to the import path
        # even when the system temporary directory is a symlink.
        root = Path(tmp).resolve()
        framework = AE.parents[1] / "src"
        package = framework / "octosense"
        framework_sha, _ = _HARNESS["files_digest"](
            package,
            (p for p in package.rglob("*") if p.is_file() and "__pycache__" not in p.parts),
        )
        state, state_sha = _initial_state(pair, root)
        for arm, stats in measured.items():
            script = Path(stats["path"])
            source = script.relative_to(AE).as_posix()
            sources[arm] = {
                "path": source,
                "sha256": _sha(script),
                "lloc_by_file": stats["lloc_by_file"],
            }
            print(f"Running {source} · SHA-256 {sources[arm]['sha256']}", flush=True)
            paths = [str(PAIRS)]
            if arm == "with_octosense":
                paths.append(str(framework))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(paths), PYTHONDONTWRITEBYTECODE="1")
            env["OCTOSENSE_T4_PROFILE"] = "0"
            env.pop("OCTOSENSE_HUPR_MAP_ARCHIVE", None)
            if radar_maps:
                env["OCTOSENSE_HUPR_MAP_ARCHIVE"] = str(hupr_map_archive)
            if gpu is not None:
                env["CUDA_VISIBLE_DEVICES"] = gpu
            if arm == "with_octosense":
                subprocess.run(
                    [
                        sys.executable,
                        "-P",
                        "-c",
                        "from importlib.util import find_spec; from pathlib import Path; "
                        "import sys; sys.exit(Path(find_spec('octosense').origin).resolve() "
                        "!= Path(sys.argv[1]).resolve())",
                        str(framework / "octosense/__init__.py"),
                    ],
                    check=True,
                    env=env,
                    cwd=root,
                )
            output = run_dir / arm
            command = [
                sys.executable,
                "-P",
                "-B",
                "-u",
                str(AE / "tools/observe_table2.py"),
                str(script),
                "--dataset-path",
                str(data_root),
                "--output-dir",
                str(output),
                "--device",
                device,
                "--epochs",
                str(epochs),
                "--batch-size",
                str(batch),
                "--num-workers",
                str(workers),
            ]
            command.extend(["--initial-state", str(state)])
            if config["dataset"] == "hupr":
                command.extend(["--hupr-source", config["split"]["representation"]])
            _train(command, env, root, run_dir / f"{arm}.log")
            row = _read(output / "result.json")
            _validate(row, dict(config, arm=arm), epochs=epochs, batch_size=batch, device=device)
            if (
                row["data_profile"] != "full"
                or (
                    config["dataset"] == "hupr"
                    and row["input_representation"] != config["split"]["representation"]
                )
                or row["initial_state_sha256"] != state_sha
                or (
                    arm == "with_octosense"
                    and Path(row["framework_import"]) != package / "__init__.py"
                )
            ):
                raise ValueError(f"Unexpected profile, weights or framework in {arm} result")
            _attach_history(row, _read(output / "history.json"), config)
            arms[arm] = row
            print(
                f"{pair} · {arm} finished · {row['primary_metric']} "
                f"{row['primary_metric_value']:.5f}",
                flush=True,
            )
    if _candidate() != digest:
        raise RuntimeError("Release files changed while this pair was running.")
    if not _same_split(arms[ARMS[0]], arms[ARMS[1]]):
        raise ValueError(f"Arm split mismatch. Inspect separate results in {run_dir}")
    counts, split_sha = SPLITS[config["dataset"]]
    split_ok = all(
        row["sample_counts"] == counts and row["split_membership_sha256"] == split_sha
        for row in arms.values()
    )
    summary = {
        "pair": pair,
        "run_dir": str(run_dir),
        "candidate_sha256": digest,
        "framework_source_sha256": framework_sha,
        "input_representation": config["split"]["representation"]
        if config["dataset"] == "hupr"
        else "default",
        "scripts": sources,
        "workers": workers,
        "lloc": lloc,
        "paper_lloc": published_lloc(pair),
        "arms": arms,
        "split_match": True,
        "matches_protocol_split": split_ok,
        "has_table2_window": (
            not radar_maps
            and split_ok
            and batch == config["batch_size"]
            and all(row["epochs_completed"] >= 3 for row in arms.values())
        ),
        "matches_protocol_budget": epochs == 3 and batch == config["batch_size"],
    }
    (run_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    return summary
