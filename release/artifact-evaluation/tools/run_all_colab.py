#!/usr/bin/env python3
"""Run the dataset notebooks in isolated kernels on Colab or Linux.

Run_All uses this runner in Cell 2. Its Table 2 training runs separately
in Cell 3 via table2_training.py. Colab uses the mounted Drive and /content.
The Linux launcher supplies its archive directory and a private
OCTOSENSE_WORK_ROOT for local extraction.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any
from uuid import uuid4

TOOLS_DIR = Path(__file__).resolve().parent
AE_ROOT = TOOLS_DIR.parent
if str(TOOLS_DIR) not in sys.path:
    sys.path.insert(0, str(TOOLS_DIR))

from candidate_runtime import archive_receipt_payload, identify_candidate  # noqa: E402
from colab_storage import atomic_json, indexed_path, remove_owned_cache  # noqa: E402
from colab_events import EVENT_PATH, EVENT_STREAM, follow_events, log_event  # noqa: E402
from colab_t4_archives import T4_ARCHIVES, dataset_archive  # noqa: E402
from xrf55_paired_inputs import PAIR_ARCHIVE_MEMBERS, paired_archives  # noqa: E402

_HEX64_CHARS = frozenset("0123456789abcdef")
_HEAD_TAIL_WINDOW_BYTES = 4 * 1024 * 1024
_FULL_HASH_THRESHOLD_BYTES = 2 * _HEAD_TAIL_WINDOW_BYTES
PAIRED_DATASETS = frozenset({"octonet", "widar3", "widargait", "mmfi", "xrf55", "hupr"})

ERROR_DETECTION_NOTEBOOK: tuple[str, str] = (
    "00_semantic_error_detection.ipynb",
    "semantic_error_detection",
)

WIFI_SWAP_NOTEBOOK = ("00_wifi_dataset_model_swap.ipynb", "wifi_swap")

# Ordered from smallest effective archive to largest across the 10 paper-supported datasets.
ORDERED_NOTEBOOKS: tuple[tuple[str, str], ...] = (
    ("10_falldar.ipynb", "falldar"),
    ("01_octonet.ipynb", "octonet"),
    ("07_operanet.ipynb", "operanet"),
    ("09_signfi.ipynb", "signfi"),
    ("04_mmfi.ipynb", "mmfi"),
    ("03_widargait.ipynb", "widargait"),
    ("05_xrf55.ipynb", "xrf55"),
    ("08_csi_bench.ipynb", "csi_bench"),
    ("06_hupr.ipynb", "hupr"),
    ("02_widar3.ipynb", "widar3"),
)


def _is_hex64(value: object) -> bool:
    return isinstance(value, str) and len(value) == 64 and all(ch in _HEX64_CHARS for ch in value)


def _validate_extract_receipt(ds_id: str, receipt: object) -> bool:
    if not isinstance(receipt, dict):
        return False
    if receipt.get("owner") != "octosense_colab_ae":
        return False
    if receipt.get("archive") != f"{ds_id}.tar.zst" and (
        ds_id not in {"hupr", "widar3", "widargait"} or receipt.get("archive") != T4_ARCHIVES[ds_id]
    ):
        return False
    size = receipt.get("archive_size")
    if type(size) is not int or size <= 0:
        return False
    wildcards = receipt.get("wildcards")
    if wildcards is not None and not (
        isinstance(wildcards, list) and all(isinstance(item, str) for item in wildcards)
    ):
        return False
    if size <= _FULL_HASH_THRESHOLD_BYTES:
        return (
            _is_hex64(receipt.get("archive_sha256"))
            and "archive_head_tail_sha256" not in receipt
            and "head_tail_window_bytes" not in receipt
        )
    return (
        _is_hex64(receipt.get("archive_head_tail_sha256"))
        and type(receipt.get("head_tail_window_bytes")) is int
        and receipt.get("head_tail_window_bytes") == _HEAD_TAIL_WINDOW_BYTES
        and "archive_sha256" not in receipt
    )


def _ensure_nbclient() -> None:
    try:
        import ipykernel  # noqa: F401
        import nbclient  # noqa: F401
        import nbformat  # noqa: F401
    except ImportError:
        subprocess.run(
            [sys.executable, "-m", "pip", "install", "-q", "nbclient", "nbformat", "ipykernel"],
            check=True,
        )


def _extract_error_info(nb: Any) -> dict[str, Any] | None:
    for idx, cell in enumerate(nb.cells):
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "error":
                tb = "\n".join(out.get("traceback", []))
                return {
                    "cell_index": idx,
                    "cell_id": cell.get("id"),
                    "ename": out.get("ename"),
                    "evalue": out.get("evalue"),
                    "traceback_tail": tb[-3000:],
                }
    return None


def _extract_last_stdout(nb: Any) -> str:
    chunks: list[str] = []
    for cell in nb.cells:
        if cell.get("cell_type") != "code":
            continue
        for out in cell.get("outputs", []):
            if out.get("output_type") == "stream" and out.get("name") == "stdout":
                text = out.get("text", "")
                if isinstance(text, list):
                    text = "".join(text)
                if text.strip():
                    chunks.append(text.strip())
    joined = "\n---\n".join(chunks)
    return joined[-4000:]


def _candidate_module(nb: Any, candidate: str) -> str | None:
    prefixes = (
        f"[OctoSense] sha256={candidate} module=",
        f"[CANDIDATE] sha256={candidate} module=",
    )
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            if out.get("output_type") != "stream" or out.get("name") != "stdout":
                continue
            for line in "".join(out.get("text", "")).splitlines():
                for prefix in prefixes:
                    if line.startswith(prefix):
                        return line.removeprefix(prefix)
    return None


def _write_status(status_path: Path, payload: dict[str, Any]) -> None:
    batch_id = payload.get("batch_id")
    if batch_id:
        if Path(batch_id).name != batch_id or batch_id in {".", ".."}:
            raise ValueError("Invalid batch identity")
        atomic_json(status_path.parent / "batches" / batch_id / status_path.name, payload)
    atomic_json(status_path, payload)


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _summaries(directory: Path) -> dict[Path, int]:
    return {
        path: path.stat().st_mtime_ns
        for path in (
            *directory.glob("*_summary.json"),
            *directory.glob("runs/*/*_summary.json"),
            *directory.glob("runs/*/*_dataset_access.json"),
            *directory.glob("semantic_error_audit.json"),
            *directory.glob("runs/*/semantic_error_audit.json"),
            *directory.glob("rfcrate_uwb2/*/summary.json"),
        )
        if path.name != "paired_summary.json"
    }


def _access_receipt(
    directory: Path, ds_id: str, run_id: str | None, candidate: str,
) -> dict[str, Any] | None:
    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        return None
    path = directory / "runs" / run_id / f"{ds_id}_dataset_access.json"
    try:
        receipt = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(receipt, dict):
        return None
    count, rows = receipt.get("sample_count"), receipt.get("preview_rows")
    if (receipt.get("kind") != "dataset_access" or receipt.get("status") != "passed"
            or receipt.get("dataset_id") != ds_id or receipt.get("candidate_sha256") != candidate
            or receipt.get("run_id") != run_id or receipt.get("metadata_source") != "packaged_metadata"
            or type(count) is not int or count < 0 or not isinstance(rows, list)
            or len(rows) != min(10, count) or type(receipt.get("preview_count")) is not int
            or receipt["preview_count"] != len(rows)):
        return None
    ids = [row.get("sample_id") for row in rows if isinstance(row, dict)]
    if len(ids) != len(rows) or not all(isinstance(key, str) and key for key in ids) or len(set(ids)) != len(ids):
        return None
    encoded = json.dumps(rows, sort_keys=True, ensure_ascii=False)
    if hashlib.sha256(encoded.encode()).hexdigest() != receipt.get("preview_sha256"):
        return None
    return receipt


def _expected_pairs(notebook: Path) -> list[str]:
    for cell in json.loads(notebook.read_text())["cells"]:
        if cell.get("cell_type") != "code":
            continue
        for node in ast.parse("".join(cell["source"])).body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "SELECTED_PAIRS"
                for target in node.targets
            ):
                return ast.literal_eval(node.value)
    return []


def _preserve_failure(entry: dict[str, Any], local_output: Path, diagnostics: Path) -> None:
    diagnostics.mkdir(parents=True, exist_ok=True)
    (diagnostics / "batch_failure.json").write_text(
        json.dumps(entry, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    if local_output.is_dir() and not local_output.is_symlink():
        for source in local_output.rglob("*"):
            if (
                source.suffix in {".json", ".log"} and source.is_file()
                and not source.is_symlink() and source.stat().st_size <= 8 * 1024 * 1024
            ):
                target = diagnostics / "local_outputs" / source.relative_to(local_output)
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(source, target)


def _progress(completed: int, total: int, label: str, event: dict[str, Any] | None = None) -> None:
    if os.environ.get("OCTOSENSE_PROGRESS_JSON") == "1":
        sys.stdout.write(
            "@@OCTOSENSE_PROGRESS@@ "
            + json.dumps(
                {
                    "completed": completed,
                    "total": total,
                    "label": label,
                    "event": event,
                }
            )
            + "\n"
        )
        sys.stdout.flush()
    elif event:
        if event["kind"] != "heartbeat":
            log_event(event)
    else:
        filled = 20 * completed // total
        print(f"[{'#' * filled}{'-' * (20 - filled)}] {completed}/{total} {label}", flush=True)


def run_batch(
    *,
    notebooks_dir: Path,
    results_dir: Path,
    candidate_root: Path,
    selected_datasets: list[str] | None = None,
    skip_completed: bool = True,
    cell_timeout: int = 3600,
    clean_extracted: bool = True,
    include_error_detection: bool = False,
    include_wifi_swap: bool = False,
    include_paired: bool = False,
    run_mode: str | None = None,
    epochs: int | None = None,
    batch_id: str | None = None,
) -> dict[str, Any]:
    if run_mode not in (None, "free_t4_fast", "free_t4_full", "paper_full", "dataset_access", "no_training"):
        raise ValueError(f"Unknown notebook run mode: {run_mode}")
    access_only = run_mode in {"dataset_access", "no_training"}
    if run_mode == "no_training":
        if include_paired or include_wifi_swap or epochs is not None or selected_datasets:
            raise ValueError("Evaluation without training checks all datasets and accepts no training options.")
        include_error_detection = True
        skip_completed = False
    elif run_mode == "dataset_access":
        include_paired = include_error_detection = include_wifi_swap = False
    if epochs is not None and (type(epochs) is not int or epochs <= 0):
        raise ValueError("Epochs must be a positive integer.")
    if run_mode == "paper_full" and epochs is not None:
        raise ValueError("The paper_full runner mode does not accept an epoch override.")
    batch_id = batch_id or uuid4().hex
    if len(batch_id) != 32 or any(c not in _HEX64_CHARS for c in batch_id):
        raise ValueError("Batch ID must be a lowercase UUID hex string.")
    run_config = {"run_mode": run_mode, "epochs": epochs}
    candidate_root = candidate_root.resolve()
    notebooks_dir = notebooks_dir.resolve()
    if (
        TOOLS_DIR != candidate_root / "release" / "artifact-evaluation" / "tools"
        or notebooks_dir != candidate_root / "release" / "artifact-evaluation" / "colab"
    ):
        raise ValueError("Run the batch runner and notebooks from the same OctoSense checkout.")
    candidate, wheel = identify_candidate(candidate_root)
    results_dir = results_dir.resolve()
    print(f"[OctoSense] sha256={candidate} runner={Path(__file__).resolve()}", flush=True)
    _ensure_nbclient()
    import nbformat
    from nbclient import NotebookClient

    executed_dir = results_dir / "executed_notebooks"
    executed_dir.mkdir(parents=True, exist_ok=True)
    status_path = results_dir / "batch_run_status.json"

    # Load previous status if resuming a batch
    previous_runs: dict[str, dict[str, Any]] = {}
    if status_path.is_file():
        try:
            old = json.loads(status_path.read_text(encoding="utf-8"))
            if (
                old.get("candidate_sha256") == candidate
                and old.get("run_config", run_config) == run_config
            ):
                for item in old.get("runs", []):
                    if (
                        isinstance(item, dict) and item.get("dataset_id")
                        and (
                            item.get("run_config") == run_config
                            or (run_mode is None and epochs is None and "run_config" not in item)
                        )
                    ):
                        previous_runs[str(item["dataset_id"])] = item
        except Exception:
            pass

    all_notebooks = (
        (ERROR_DETECTION_NOTEBOOK, *ORDERED_NOTEBOOKS)
        if include_error_detection
        else ORDERED_NOTEBOOKS
    )
    if include_wifi_swap:
        all_notebooks = (*all_notebooks, WIFI_SWAP_NOTEBOOK)
    selected_set = set(selected_datasets) if selected_datasets else None
    if selected_set is not None:
        valid_selectors = {ds_id for _, ds_id in all_notebooks} | {
            nb_name for nb_name, _ in all_notebooks
        }
        unknown = sorted(selected_set - valid_selectors)
        if unknown:
            raise ValueError(f"Unknown --datasets entries: {unknown}")
    queue = [
        (nb_name, ds_id)
        for nb_name, ds_id in all_notebooks
        if selected_set is None
        or ds_id == "semantic_error_detection"
        or ds_id in selected_set
        or nb_name in selected_set
    ]
    if not queue:
        raise ValueError(f"No notebooks matched --datasets={selected_datasets!r}")

    print(f"Run plan: {' → '.join(ds_id for _, ds_id in queue)}", flush=True)
    if access_only:
        print(f"No model training | Results: {results_dir}", flush=True)
    else:
        print(
            f"Epochs: {epochs if epochs is not None else 'per-experiment settings'} | "
            f"Paired training inside dataset notebooks: {'enabled' if include_paired else 'disabled'} | "
            f"Results: {results_dir}",
            flush=True,
        )
    local_root = os.environ.get("OCTOSENSE_WORK_ROOT")
    work_root = Path(local_root or "/content").expanduser().resolve()
    if local_root:
        work_root.mkdir(parents=True, exist_ok=True)
    drive_dataset_root = Path(
        os.environ.get("OCTOSENSE_DRIVE_DATASET_ROOT", "").strip()
        or "/content/drive/MyDrive/OctoSense/datasets"
    )
    if local_root:
        drive_dataset_root = drive_dataset_root.expanduser().resolve()
    if run_mode is not None and (local_root or Path("/content/drive/MyDrive").is_dir()):
        missing = [
            ds_id for _, ds_id in queue
            if not access_only and (ds_id == "operanet" or
                (include_paired and ds_id in PAIRED_DATASETS - {"xrf55"}))
            and not dataset_archive(drive_dataset_root, ds_id, t4=run_mode == "free_t4_fast").is_file()
        ]
        if missing:
            print(f"Unreadable or missing archives in {drive_dataset_root}: {', '.join(missing)}.",
                  flush=True)

    if include_paired and shutil.which("nvidia-smi") and any(ds in PAIRED_DATASETS for _, ds in queue):
        from paired_cuda_budget import print_run_plan
        import runpy

        pairs_dir = candidate_root / "release/artifact-evaluation/pairs"
        subset_caps = runpy.run_path(str(pairs_dir / "_neutral/t4_subset.py"))["t4_split_caps"]
        gpu = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, check=False,
        )
        if gpu.returncode == 0 and gpu.stdout.strip():
            memory = [value.strip() for value in gpu.stdout.splitlines()[0].split(",")]
            if len(memory) == 2 and all(value.isdecimal() for value in memory):
                free_bytes, total_bytes = (int(value) * 1024**2 for value in memory)
                print_run_plan(pairs_dir / "_neutral/protocol", {ds for _, ds in queue}, epochs,
                               free_bytes, subset_caps if run_mode == "free_t4_fast" else lambda ds: {},
                               total_bytes=total_bytes)

    child_env = dict(
        os.environ,
        MPLBACKEND="Agg",
        OCTOSENSE_CANDIDATE_ROOT=str(candidate_root),
        OCTOSENSE_CANDIDATE_SHA256=candidate,
        OCTOSENSE_RESULTS_DIR=str(results_dir),
        OCTOSENSE_BATCH_PAIRED="1" if include_paired else "0",
        OCTOSENSE_T4_PROFILE="1" if run_mode == "free_t4_fast" else "0",
        OCTOSENSE_BATCH_CLEAN_EXTRACTED="1" if clean_extracted else "0",
        OCTOSENSE_COLAB_RUN_MODE="free_t4_fast" if run_mode == "dataset_access" else run_mode or "",
        OCTOSENSE_RUN_MAIN_TRAINING="0",
        OCTOSENSE_WIFI_REUSE="1" if skip_completed else "0",
        OCTOSENSE_RUN_RFCRATE="0" if access_only else "1",
        OCTOSENSE_COLAB_EPOCHS=str(epochs) if epochs is not None else "",
    )
    child_env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    child_env.setdefault("PYDEVD_DISABLE_FILE_VALIDATION", "1")
    child_env.pop("PYTHONPATH", None)
    child_env.pop(EVENT_STREAM, None)
    if local_root:
        child_env["OCTOSENSE_WORK_ROOT"] = str(work_root)
        child_env["OCTOSENSE_DRIVE_DATASET_ROOT"] = str(drive_dataset_root)

    started_at = datetime.now(UTC).isoformat()
    runs_by_id: dict[str, dict[str, Any]] = dict(previous_runs)
    canonical_ids = [ds_id for _, ds_id in (ERROR_DETECTION_NOTEBOOK, *ORDERED_NOTEBOOKS, WIFI_SWAP_NOTEBOOK)]
    canonical_id_set = set(canonical_ids)

    def _build_status_payload(*, current: str | None) -> dict[str, Any]:
        ordered_ids = [d for d in canonical_ids if d in runs_by_id]
        extra_ids = sorted(d for d in runs_by_id if d not in canonical_id_set)
        all_runs = [runs_by_id[d] for d in (*ordered_ids, *extra_ids)]
        selected_runs = [runs_by_id[d] for _, d in queue if d in runs_by_id]
        return {
            "started_at": started_at,
            "batch_id": batch_id,
            "updated_at": datetime.now(UTC).isoformat(),
            "current": current,
            "candidate_sha256": candidate,
            "candidate_wheel": wheel.name if wheel else None,
            "include_paired": include_paired,
            "include_wifi_swap": any(d == "wifi_swap" for _, d in queue),
            "selected_datasets": [ds_id for _, ds_id in queue],
            "run_config": run_config,
            "passed": sum(1 for v in all_runs if v.get("status") == "passed"),
            "failed": sum(1 for v in all_runs if v.get("status") not in {"passed", "blocked"}),
            "blocked": sum(1 for v in all_runs if v.get("status") == "blocked"),
            "selected_passed": sum(1 for v in selected_runs if v.get("status") == "passed"),
            "selected_failed": sum(
                1 for v in selected_runs if v.get("status") not in {"passed", "blocked"}
            ),
            "selected_blocked": sum(1 for v in selected_runs if v.get("status") == "blocked"),
            "runs": all_runs,
        }

    def _valid_summary_payload(
        ds_id: str,
        summary_path: Path,
        run_id: str | None = None,
    ) -> dict[str, Any] | None:
        try:
            payload = json.loads(summary_path.read_text(encoding="utf-8"))
        except Exception:
            return None
        if not isinstance(payload, dict):
            return None
        if ds_id == "semantic_error_detection":
            if (
                not run_id or payload.get("run_id") != run_id
                or payload.get("candidate_sha256") not in (None, candidate)
                or payload.get("total_cases") != 24 or payload.get("caught_before_training") != 24
            ):
                return None
            return payload
        if ds_id == "wifi_swap":
            from wifi_swap_demo import validate_summary
            if not run_id or summary_path != indexed_path(results_dir / ds_id, "runs", run_id, "wifi_swap_summary.json"):
                return None
            return payload if validate_summary(payload, candidate, run_id, epochs) else None
        if payload.get("dataset_id") != ds_id:
            return None
        if payload.get("kind") == "dataset_access":
            if summary_path != results_dir / ds_id / "runs" / (run_id or "") / f"{ds_id}_dataset_access.json":
                return None
            return _access_receipt(results_dir / ds_id, ds_id, run_id, candidate)
        if not _validate_extract_receipt(ds_id, payload.get("extract_receipt")):
            return None
        if ds_id == "operanet":
            if (
                not run_id
                or summary_path != results_dir / ds_id / "rfcrate_uwb2" / run_id / "summary.json"
                or payload.get("run_id") != run_id
                or payload.get("candidate_sha256") != candidate
                or payload.get("status") != "completed"
                or (epochs is not None and payload.get("epochs") != epochs)
                or not all(
                    payload.get(key) is True
                    for key in (
                        "labels_match",
                        "predictions_match",
                        "evaluated_sample_counts_match",
                        "test_split_counts_match",
                    )
                )
            ):
                return None
            arms = payload.get("arms")
            if not isinstance(arms, dict) or any(
                not isinstance(arms.get(lane), dict) or arms[lane].get("status") != "completed"
                or (epochs is not None and arms[lane].get("epochs") != epochs)
                for lane in ("octosense", "official")
            ):
                return None
        else:
            if run_mode is not None and (
                payload.get("run_mode") != run_mode or payload.get("run_id") != run_id
            ):
                return None
            if epochs is not None and payload.get("epochs") != epochs:
                return None
        return payload

    def _paired_receipt(
        ds_id: str, nb_path: Path, run_id: str | None, *, allow_blocked: bool = False,
    ) -> dict[str, Any] | None:
        try:
            path = indexed_path(results_dir / ds_id, "paired_ae", run_id, "paired_summary.json")
            payload = json.loads(path.read_text())
            expected = _expected_pairs(nb_path)
            if (
                not isinstance(payload, dict)
                or not expected
                or not run_id
                or payload.get("run_id") != run_id
                or payload.get("candidate_sha256") != candidate
                or payload.get("selected_pairs") != expected
            ):
                return None
            if (
                allow_blocked
                and ds_id == "xrf55"
                and payload.get("status") == "blocked"
                and payload.get("stage") == "input_preflight"
                and isinstance(payload.get("reason"), str)
                and payload["reason"].strip()
                and payload.get("pairs") == {}
            ):
                return payload
            blocked = payload.get("blocked_pairs", {})
            if blocked:
                if (not allow_blocked or payload.get("status") != "blocked"
                        or payload.get("stage") != "gpu_preflight" or not isinstance(blocked, dict)
                        or any(not isinstance(reason, str) or not reason.strip() for reason in blocked.values())):
                    return None
            elif payload.get("status") != "completed":
                return None
            completed = set(payload.get("pairs", {}))
            if completed.union(blocked) != set(expected):
                return None
            if ds_id == "xrf55":
                source = payload.get("input_source")
                if not isinstance(source, dict) or not isinstance(source.get("path"), str):
                    return None
                source_path = Path(source["path"])
                if source.get("kind") == "archive":
                    expected_paths = tuple(drive_dataset_root / name for name in paired_archives(run_mode == "free_t4_fast"))
                    if (
                        source_path not in expected_paths
                        or (expected_paths[0].name == T4_ARCHIVES["xrf55"]
                            and expected_paths[0].is_file() and source_path != expected_paths[0])
                        or source.get("receipt")
                        != archive_receipt_payload(source_path, list(PAIR_ARCHIVE_MEMBERS))
                    ):
                        return None
                elif (
                    source.get("kind") != "directory"
                    or not source_path.is_dir()
                    or not source_path.is_relative_to(drive_dataset_root)
                ):
                    return None
            for pair in completed:
                protocol_path = (
                    candidate_root
                    / "release/artifact-evaluation/pairs/_neutral/protocol"
                    / f"{pair}.json"
                )
                expected_epochs = epochs
                if expected_epochs is None:
                    expected_epochs = json.loads(protocol_path.read_text())["epochs"]
                arms = payload["pairs"][pair]
                expected_arms = {"with_octosense", "without_octosense"}
                if (not isinstance(arms, dict) or not arms or not set(arms) <= expected_arms
                        or (pair not in blocked and set(arms) != expected_arms)):
                    return None
                if len(arms) == 2 and arms["with_octosense"].get("batch_size") != arms["without_octosense"].get(
                    "batch_size"
                ):
                    return None
                for arm in arms:
                    record = arms[arm]
                    result = Path(record["result_file"]).resolve()
                    if (
                        record.get("status") != "completed"
                        or record.get("epochs") != expected_epochs
                        or type(record.get("batch_size")) is not int
                        or record["batch_size"] <= 0
                        or not result.is_relative_to(results_dir / ds_id / "paired_ae")
                        or record.get("sha256") != _sha256(result)
                    ):
                        return None
            return payload
        except (OSError, ValueError, TypeError, KeyError, SyntaxError):
            return None

    _progress(0, len(queue), "Preparing batch")
    for pos, (nb_name, ds_id) in enumerate(queue, 1):
        nb_path = notebooks_dir / nb_name
        ds_results_dir = results_dir / ds_id
        existing_summaries = _summaries(ds_results_dir)
        previous_summary = Path(runs_by_id.get(ds_id, {}).get("summary_file") or "")

        previous = runs_by_id.get(ds_id, {})
        paired_required = include_paired and ds_id in PAIRED_DATASETS
        has_view = nb_path.is_file() and any(
            cell.get("id", "").endswith("_dataset_access")
            for cell in json.loads(nb_path.read_text())["cells"]
        )
        rfcrate_required = ds_id == "operanet" and not access_only
        reusable = False
        if skip_completed and previous.get("status") == "passed" and (not access_only or has_view):
            try:
                executed = executed_dir / nb_name
                summary_payload = _valid_summary_payload(
                    ds_id, previous_summary, previous.get("run_id")
                )
                # Legacy receipts are rerun: never sign artifacts left by an older run.
                reusable = (
                    previous.get("notebook") == nb_name
                    and previous.get("paired_requested", False) == paired_required
                    and previous.get("executed_notebook") == str(executed)
                    and previous_summary in existing_summaries
                    and previous.get("source_notebook_sha256") == _sha256(nb_path)
                    and previous.get("executed_notebook_sha256") == _sha256(executed)
                    and previous.get("summary_sha256") == _sha256(previous_summary)
                    and summary_payload is not None
                    and summary_payload == previous.get("summary")
                )
                if reusable and ds_id == "wifi_swap":
                    from wifi_swap_demo import validate_input_archives
                    reusable = validate_input_archives(summary_payload, drive_dataset_root)
                if reusable and has_view:
                    preview = _access_receipt(ds_results_dir, ds_id, previous.get("run_id"), candidate)
                    preview_path = ds_results_dir / "runs" / previous["run_id"] / f"{ds_id}_dataset_access.json"
                    reusable = (preview is not None and preview == previous.get("dataset_access")
                                and previous.get("dataset_access_sha256") == _sha256(preview_path))
                if reusable:
                    saved_nb = nbformat.read(executed, as_version=4)
                    reusable = (
                        _extract_error_info(saved_nb) is None
                        and bool(previous.get("octosense_module"))
                        and _candidate_module(saved_nb, candidate) == previous["octosense_module"]
                    )
                if reusable and paired_required:
                    paired = _paired_receipt(ds_id, nb_path, previous.get("run_id"))
                    reusable = (
                        paired is not None
                        and previous.get("paired_summary") == paired
                        and previous.get("paired_summary_sha256")
                        == _sha256(indexed_path(ds_results_dir, "paired_ae", previous["run_id"], "paired_summary.json"))
                    )
                requires_archive = (not has_view or rfcrate_required or paired_required and ds_id != "xrf55")
                if reusable and ds_id not in {"semantic_error_detection", "wifi_swap"} and requires_archive:
                    archive_path = dataset_archive(drive_dataset_root, ds_id, t4=run_mode == "free_t4_fast")
                    recorded_receipt = (
                        (previous.get("paired_input_archive") or summary_payload.get("extract_receipt"))
                        if isinstance(summary_payload, dict)
                        else None
                    )
                    if not archive_path.is_file() or not _validate_extract_receipt(
                        ds_id, recorded_receipt
                    ):
                        reusable = False
                    else:
                        assert isinstance(recorded_receipt, dict)
                        recorded_wildcards = recorded_receipt.get("wildcards")
                        reusable = (
                            archive_receipt_payload(archive_path, recorded_wildcards)
                            == recorded_receipt
                        )
                if reusable and paired_required and ds_id == "xrf55":
                    # Loose publisher arrays lack an archive fingerprint.
                    reusable = previous["paired_summary"]["input_source"]["kind"] == "archive"
            except (OSError, ValueError, TypeError):
                reusable = False
        if reusable:
            runs_by_id[ds_id] = dict(
                previous, batch_started_at=started_at, batch_id=batch_id, execution_mode="reused"
            )
            _write_status(status_path, _build_status_payload(current=None))
            print(
                f"[{pos}/{len(queue)}] SKIP {nb_name} "
                f"(already passed; summary={previous_summary.name})",
                flush=True,
            )
            _progress(pos, len(queue), f"{nb_name} — skipped, matching completed run")
            continue

        if not nb_path.is_file() or (access_only and not has_view and ds_id != "semantic_error_detection"):
            missing = not nb_path.is_file()
            message = f"Notebook not found: {nb_path}" if missing else "Notebook has no DatasetView preview cell."
            entry = {
                "dataset_id": ds_id,
                "notebook": nb_name,
                "status": "missing_notebook" if missing else "failed",
                "batch_id": batch_id,
                "batch_started_at": started_at,
                "execution_mode": "fresh",
                "error": message,
            }
            runs_by_id[ds_id] = entry
            _write_status(status_path, _build_status_payload(current=None))
            print(f"[{pos}/{len(queue)}] {message}", flush=True)
            _progress(pos, len(queue), f"{nb_name} — {message}")
            continue

        print(f"\n{'=' * 72}", flush=True)
        print(f"[{pos}/{len(queue)}] RUNNING {nb_name} (dataset={ds_id})", flush=True)
        print(f"{'=' * 72}", flush=True)
        starting = {"kind": "phase", "label": "Starting notebook", "elapsed": 0}
        _progress(pos - 1, len(queue), nb_name, starting)

        run_id = uuid4().hex
        runs_by_id[ds_id] = {
            "dataset_id": ds_id,
            "notebook": nb_name,
            "status": "running",
            "batch_id": batch_id,
            "batch_started_at": started_at,
            "execution_mode": "fresh",
            "started_at": datetime.now(UTC).isoformat(),
            "run_id": run_id,
            "run_config": run_config,
        }
        _write_status(status_path, _build_status_payload(current=ds_id))

        t0 = time.perf_counter()
        child_env["OCTOSENSE_RUN_ID"] = run_id
        child_env["OCTOSENSE_WIFI_SWAP_DEMO"] = "1" if ds_id == "wifi_swap" else "0"
        local_output = work_root / "outputs" / ds_id / run_id
        child_env["OCTOSENSE_LOCAL_OUTPUT_DIR"] = str(local_output)
        run_cache = work_root / "datasets" / ds_id / run_id
        if has_view and paired_required and clean_extracted:
            child_env["OCTOSENSE_LOCAL_DATASET_BASE"] = str(run_cache)
        else:
            child_env.pop("OCTOSENSE_LOCAL_DATASET_BASE", None)
        source_notebook_sha256 = _sha256(nb_path)
        nb = nbformat.read(str(nb_path), as_version=4)
        for cell in nb.cells:
            if cell.cell_type == "code":
                cell.outputs = []
                cell.execution_count = None

        def update_progress(event, *, started=t0, completed=pos - 1, label=nb_name):
            event = dict(event, elapsed=int(time.perf_counter() - started))
            _progress(completed, len(queue), label, event)

        def report_cell(*, cell, cell_index, update=update_progress):
            title = next(
                (
                    line.removeprefix("# @title").strip()
                    for line in cell.source.splitlines()
                    if line.startswith("# @title")
                ),
                f"cell {cell_index + 1}",
            )
            update({"kind": "phase", "label": title})

        client = NotebookClient(
            nb,
            timeout=None if ds_id in {"operanet", "wifi_swap"} or paired_required else cell_timeout,
            kernel_name="python3",
            allow_errors=False,
            on_cell_execute=report_cell,
        )
        client.km = client.create_kernel_manager()
        client.km.kernel_spec.argv = [
            sys.executable,
            "-m",
            "ipykernel_launcher",
            "-f",
            "{connection_file}",
        ]
        fatal_exc: str | None = None
        try:
            with tempfile.TemporaryDirectory(prefix="octosense-colab-") as temporary:
                events = Path(temporary) / "events.jsonl"
                env = dict(child_env, **{EVENT_PATH: str(events)})
                def heartbeat(update=update_progress):
                    update({"kind": "heartbeat"})

                with follow_events(events, update_progress, heartbeat):
                    client.execute(
                        cwd=str(work_root if work_root.is_dir() else results_dir), env=env
                    )
        except Exception as exc:
            fatal_exc = f"{type(exc).__name__}: {exc}"

        elapsed = round(time.perf_counter() - t0, 2)
        out_nb_path = executed_dir / nb_name
        archived_nb_path = executed_dir / run_id / nb_name
        archived_nb_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=archived_nb_path.parent,
                                         prefix=".notebook-", delete=False) as stream:
            pending_nb = Path(stream.name)
            try:
                nbformat.write(nb, stream)
                stream.close()
                pending_nb.replace(archived_nb_path)
            finally:
                pending_nb.unlink(missing_ok=True)
        pending_latest = executed_dir / f".{run_id}.ipynb"
        try:
            shutil.copy2(archived_nb_path, pending_latest)
            pending_latest.replace(out_nb_path)
        finally:
            pending_latest.unlink(missing_ok=True)

        err_info = _extract_error_info(nb)
        summaries = _summaries(ds_results_dir)
        summary_files = sorted(
            (path for path, mtime in summaries.items() if existing_summaries.get(path) != mtime),
            key=lambda path: ("runs" in path.relative_to(ds_results_dir).parts, summaries[path]),
        )
        if ds_id == "semantic_error_detection":
            # Current-run identity is authoritative even on coarse Drive mtime ticks.
            # Read just this run's record (or the legacy latest), never old contents.
            semantic_path = indexed_path(ds_results_dir, "runs", run_id, "semantic_error_audit.json")
            summary_files = [semantic_path] if semantic_path.is_file() else []
        if ds_id == "wifi_swap":
            report_path = indexed_path(ds_results_dir, "runs", run_id, "wifi_swap_summary.json")
            summary_files = [report_path] if report_path.is_file() else []
        if has_view:
            report_path = (
                ds_results_dir / "rfcrate_uwb2" / run_id / "summary.json" if rfcrate_required
                else ds_results_dir / "runs" / run_id / f"{ds_id}_dataset_access.json"
            )
            summary_files = [report_path] if report_path.is_file() else []
        summary_payload = (
            _valid_summary_payload(ds_id, summary_files[-1], run_id) if summary_files else None
        )
        missing_summary_err = (
            None
            if summary_payload is not None
            else {"missing_summary": f"No fresh valid summary JSON written under {ds_results_dir}"}
        )
        preview = summary_payload if has_view and not rfcrate_required else (
            _access_receipt(ds_results_dir, ds_id, run_id, candidate) if has_view else None
        )
        if has_view and (preview is None or preview.get("kind") != "dataset_access"):
            preview = None
            summary_payload = None
            missing_summary_err = {"missing_summary": "No valid DatasetView sample preview for this run."}
        paired_payload = (
            _paired_receipt(ds_id, nb_path, run_id, allow_blocked=True) if paired_required else None
        )
        paired_blocked = paired_payload is not None and paired_payload["status"] == "blocked"
        if paired_required and paired_payload is None:
            missing_summary_err = {
                "missing_paired_summary": "Paired runs have no complete receipt for this run."
            }

        module = _candidate_module(nb, candidate)
        if module is None and fatal_exc is None and err_info is None:
            fatal_exc = "Child notebook did not report the expected OctoSense runtime identity."
        if (
            fatal_exc is None
            and err_info is None
            and summary_payload is not None
            and (not paired_required or paired_payload is not None)
        ):
            status = "blocked" if paired_blocked else "passed"
        else:
            status = "failed"
        entry = {
            "dataset_id": ds_id,
            "notebook": nb_name,
            "run_id": run_id,
            "source_notebook_sha256": source_notebook_sha256,
            "status": status,
            "batch_id": batch_id,
            "batch_started_at": started_at,
            "execution_mode": "fresh",
            "elapsed_sec": elapsed,
            "finished_at": datetime.now(UTC).isoformat(),
            "executed_notebook": str(out_nb_path),
            "archived_executed_notebook": str(archived_nb_path),
            "summary_file": str(summary_files[-1]) if summary_files else None,
            "summary": summary_payload,
            "octosense_module": module,
            "error": err_info or ({"fatal": fatal_exc} if fatal_exc else missing_summary_err),
            "stdout_tail": _extract_last_stdout(nb),
            "paired_requested": paired_required,
            "run_config": run_config,
        }
        if paired_payload is not None:
            entry["paired_summary"] = paired_payload
            entry["paired_summary_sha256"] = _sha256(indexed_path(ds_results_dir, "paired_ae", run_id, "paired_summary.json"))
        if preview is not None:
            entry["dataset_access"] = preview
            entry["dataset_access_sha256"] = _sha256(ds_results_dir / "runs" / run_id / f"{ds_id}_dataset_access.json")
            if paired_required and ds_id != "xrf55":
                archive = dataset_archive(drive_dataset_root, ds_id, t4=run_mode == "free_t4_fast")
                if archive.is_file():
                    entry["paired_input_archive"] = archive_receipt_payload(archive, None)
        if ds_id == "xrf55":
            entry["main_status"] = "passed" if summary_payload is not None else "failed"
            entry["paired_status"] = (
                paired_payload["status"] if paired_payload is not None
                else "failed" if paired_required else "skipped"
            )
        if status in {"passed", "blocked"}:
            entry["executed_notebook_sha256"] = _sha256(out_nb_path)
            entry["summary_sha256"] = _sha256(summary_files[-1])
        runs_by_id[ds_id] = entry

        local_output = Path((summary_payload or {}).get("local_output_dir") or local_output)
        if not has_view and not local_output.exists():
            local_output = work_root / "outputs" / ds_id
        diagnostics_saved = True
        if status == "failed":
            diagnostics = ds_results_dir / "diagnostics" / run_id
            try:
                _preserve_failure(entry, local_output, diagnostics)
                entry["diagnostics"] = str(diagnostics)
            except OSError as exc:
                diagnostics_saved = False
                entry["diagnostics_error"] = str(exc)

        _write_status(status_path, _build_status_payload(current=None))
        print(f"[{pos}/{len(queue)}] {status.upper()} {nb_name} in {elapsed:.1f}s", flush=True)
        if err_info:
            print(
                f"  ERROR cell={err_info['cell_index']} "
                f"({err_info['ename']}): {err_info['evalue']}",
                flush=True,
            )
        if status == "passed":
            print(f"  Saved: {entry['summary_file']}", flush=True)
        elif status == "blocked":
            print(f"  Table 1 saved: {entry['summary_file']}", flush=True)
            print(f"  Table 2 blocked: {paired_payload['reason']}", flush=True)
        elif diagnostics_saved:
            print(f"  Diagnostics: {entry['diagnostics']}", flush=True)
        else:
            print(
                f"  Could not save diagnostics; keeping {local_output}: "
                f"{entry['diagnostics_error']}",
                flush=True,
            )

        if clean_extracted:
            recorded_cache = (summary_payload or {}).get("local_dataset_cache")
            cleanup_dirs = []
            if ds_id != "hupr":
                if recorded_cache:
                    cleanup_dirs.append(Path(recorded_cache))
                elif has_view and paired_required:
                    cleanup_dirs.append(run_cache)
                elif not has_view and ds_id != "semantic_error_detection":
                    cleanup_dirs.append(work_root / "datasets" / ds_id)
            if diagnostics_saved:
                cleanup_dirs.append(local_output)
            for local_dir in cleanup_dirs:
                try:
                    removed = remove_owned_cache(local_dir)
                except OSError as exc:
                    print(f"  Local cleanup failed for {local_dir}: {exc}", flush=True)
                else:
                    if removed:
                        print(f"  Removed local temporary files in {local_dir}", flush=True)
                    elif local_dir.exists():
                        print(f"  Kept existing directory: {local_dir}", flush=True)

        filesystem = work_root if work_root.is_dir() else results_dir
        entry["free_disk_gb_after"] = round(shutil.disk_usage(filesystem).free / 1024.0**3, 1)
        _write_status(status_path, _build_status_payload(current=None))
        atomic_json(ds_results_dir / "runs" / run_id / "batch_entry.json", entry)
        _progress(pos, len(queue), f"{nb_name} — {status}")

    _write_status(status_path, _build_status_payload(current=None))
    return _build_status_payload(current=None)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--candidate-root",
        type=Path,
        default=Path(os.environ.get("OCTOSENSE_CANDIDATE_ROOT") or AE_ROOT.parents[1]),
    )
    parser.add_argument(
        "--notebooks-dir",
        type=Path,
        default=AE_ROOT / "colab",
    )
    parser.add_argument(
        "--results-dir",
        type=Path,
        default=Path("/content/drive/MyDrive/OctoSense-results"),
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=None,
        help="Optional subset of dataset IDs or notebook filenames to run",
    )
    parser.add_argument(
        "--no-skip-completed",
        action="store_true",
        default=False,
    )
    parser.add_argument("--cell-timeout", type=int, default=3600)
    parser.add_argument("--keep-extracted", action="store_true", default=False)
    parser.add_argument("--include-error-detection", action="store_true", default=False)
    parser.add_argument("--include-paired", action="store_true", default=False)
    parser.add_argument("--include-wifi-swap", action="store_true", default=False)
    parser.add_argument("--batch-id", help=argparse.SUPPRESS)
    parser.add_argument("--run-mode", choices=("free_t4_fast", "free_t4_full", "paper_full", "dataset_access", "no_training"))
    parser.add_argument(
        "--epochs", type=int, help="Positive epoch budget applied to all selected training runs"
    )
    args = parser.parse_args()

    result = run_batch(
        notebooks_dir=args.notebooks_dir,
        results_dir=args.results_dir,
        candidate_root=args.candidate_root,
        selected_datasets=args.datasets,
        skip_completed=not args.no_skip_completed,
        cell_timeout=args.cell_timeout,
        clean_extracted=not args.keep_extracted,
        include_error_detection=args.include_error_detection,
        include_paired=args.include_paired,
        include_wifi_swap=args.include_wifi_swap,
        run_mode=args.run_mode,
        epochs=args.epochs,
        batch_id=args.batch_id,
    )
    print("\n=== BATCH SUMMARY ===", flush=True)
    print(
        json.dumps(
            {
                "passed": result.get("selected_passed"),
                "failed": result.get("selected_failed"),
                "blocked": result.get("selected_blocked"),
                "statuses": {r["dataset_id"]: r["status"] for r in result.get("runs", [])},
            },
            indent=2,
        ),
        flush=True,
    )
    return int(bool(result.get("selected_failed") or result.get("selected_blocked")))


if __name__ == "__main__":
    raise SystemExit(main())
