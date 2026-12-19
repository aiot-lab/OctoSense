"""Sequential multi-pair runner for Artifact Evaluation validation runs.

Runs paired ``without_octosense.py`` and ``with_octosense.py`` scripts in isolated
subprocesses, logs full per-arm stdout/stderr, supports resumable execution, and
updates ``comparison_summary.json`` / ``comparison_table.md`` / ``run_progress.json``
after every arm completes.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import subprocess
import sys
import tempfile
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

AE_ROOT = Path(__file__).resolve().parents[1]
PAIRS_DIR = AE_ROOT / "pairs"
NEUTRAL_DIR = PAIRS_DIR / "_neutral"

DATASET_SUBDIRS: dict[str, str] = {
    "widar3": "widar3",
    "widargait": "widargait",
    "mmfi": "mmfi",
    "xrf55": "xrf55-all",
    "octonet": "octonet",
    "hupr": "hupr",
}

FASTEST_FIRST_PAIRS: tuple[str, ...] = (
    "octonet_mmwave_resnet18",
    "xrf55_wifi_resnet18",
    "hupr_resnet18",
    "hupr_stfnet",
    "hupr_rfnet",
    "hupr_units",
    "mmfi_wifi_resnet18",
    "widar3_stfnet",
    "widargait_stfnet",
    "widar3_rfnet",
    "widargait_rfnet",
    "widar3_units",
    "widargait_units",
)


def _load_module(name: str, path: Path):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _utc_now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _framework_root() -> Path:
    spec = importlib.util.find_spec("octosense")
    if spec is None or not spec.origin:
        raise ModuleNotFoundError("OctoSense is unavailable in the selected Python environment")
    return Path(spec.origin).resolve().parent


def _arm_env() -> dict[str, str]:
    env = dict(os.environ)
    roots = [str(PAIRS_DIR)]
    if env.get("PYTHONPATH"):
        roots.append(env["PYTHONPATH"])
    env["PYTHONPATH"] = os.pathsep.join(roots)
    return env


def _reference_inputs(pair_key: str, dataset_path: Path) -> dict:
    """Run only source discovery in the reference arm and hash its selected input files."""
    if not dataset_path.is_dir():
        raise ValueError(f"Dataset directory unavailable: {dataset_path}")
    script = PAIRS_DIR / pair_key / "without_octosense.py"
    with tempfile.TemporaryDirectory(prefix="octosense-ae-inputs-") as directory:
        manifest_path = Path(directory) / "input.json"
        run = subprocess.run(
            [
                sys.executable,
                str(script),
                "--dataset-path",
                str(dataset_path),
                "--output-dir",
                directory,
                "--device",
                "cpu",
                "--input-manifest",
                str(manifest_path),
            ],
            env=_arm_env(),
            capture_output=True,
            text=True,
        )
        if run.returncode or not manifest_path.is_file():
            raise ValueError(
                f"Reference input discovery failed for {pair_key}: {run.stderr[-2000:]}"
            )
        return json.loads(manifest_path.read_text(encoding="utf-8"))


def _verify_pair_metrics(
    entry: dict[str, Any],
    *,
    is_cuda: bool,
    max_metric_diff: float | None = None,
    max_acc_diff: float = 0.008,
    max_mpjpe_diff: float = 2.0,
) -> dict[str, Any]:
    if entry.get("status") != "completed":
        return {"verified": False, "reason": "incomplete"}
    wo_m = entry.get("metric_wo")
    w_m = entry.get("metric_w")
    tol = float(
        max_metric_diff
        if max_metric_diff is not None
        else (max_mpjpe_diff if entry.get("task_kind") == "pose" else max_acc_diff)
    )
    metric_abs_delta = (
        abs(float(w_m) - float(wo_m))
        if _is_finite_number(wo_m) and _is_finite_number(w_m)
        else None
    )
    checks = {
        "split_sha_match": bool(entry.get("split_sha_match")),
        "initial_state_sha_match": bool(entry.get("initial_state_sha_match")),
        "protocol_sha_match": bool(entry.get("protocol_sha_match")),
        "first_batch_present": (
            _is_finite_number(entry.get("first_batch_wo"))
            and float(entry["first_batch_wo"]) > 0
            and _is_finite_number(entry.get("first_batch_w"))
            and float(entry["first_batch_w"]) > 0
        ),
        "epoch_time_present": (
            _is_finite_number(entry.get("epoch_wo"))
            and float(entry["epoch_wo"]) > 0
            and _is_finite_number(entry.get("epoch_w"))
            and float(entry["epoch_w"]) > 0
        ),
        "peak_memory_present": (
            (
                _is_finite_number(entry.get("mem_wo"))
                and float(entry["mem_wo"]) > 0
                and _is_finite_number(entry.get("mem_w"))
                and float(entry["mem_w"]) > 0
            )
            if is_cuda
            else True
        ),
        "primary_metric_finite": _is_finite_number(wo_m) and _is_finite_number(w_m),
        "metric_within_tolerance": (
            _is_finite_number(metric_abs_delta)
            and math.isfinite(tol)
            and tol >= 0.0
            and float(metric_abs_delta) <= tol
        ),
        "lloc_measured": (entry.get("lloc") or {}).get("status") == "measured",
    }
    return {
        "verified": all(checks.values()),
        "checks": checks,
        "metric_tolerance": tol,
        "metric_abs_delta": round(metric_abs_delta, 6) if metric_abs_delta is not None else None,
    }


def _update_summaries(
    *,
    compare_pairs: Any,
    runs_dir: Path,
    summary_dir: Path,
    started_at: str,
    epochs: int,
    device: str,
    selected_pairs: list[str],
    arm_records: dict[str, dict[str, Any]],
    requested_arms: list[str],
    max_metric_diff: float | None = None,
    max_acc_diff: float = 0.008,
    max_mpjpe_diff: float = 2.0,
) -> dict[str, Any]:
    summary = compare_pairs.build_comparison_summary(runs_dir, output_dir=summary_dir)
    is_cuda = str(device).startswith("cuda")
    pair_checks: dict[str, Any] = {}
    for entry in summary["pairs"]:
        if entry["pair_key"] in selected_pairs:
            pair_checks[entry["pair_key"]] = _verify_pair_metrics(
                entry,
                is_cuda=is_cuda,
                max_metric_diff=max_metric_diff,
                max_acc_diff=max_acc_diff,
                max_mpjpe_diff=max_mpjpe_diff,
            )

    for key, result in pair_checks.items():
        eligible = all(
            arm_records.get(f"{key}/{arm}", {}).get("status") in {"ok", "skipped", "retained"}
            for arm in ("without_octosense", "with_octosense")
        )
        result["current_inputs_confirmed"] = eligible
        result["verified"] = result["verified"] and eligible
    completed_selected = [
        k
        for k in selected_pairs
        if k in pair_checks and pair_checks[k].get("reason") != "incomplete"
    ]
    completed_arms = sorted(k for k, v in arm_records.items() if v["status"] in {"ok", "skipped"})
    failed_arms = {k: v for k, v in arm_records.items() if v["status"] == "failed"}
    progress = {
        "started_at": started_at,
        "updated_at": _utc_now(),
        "epochs": int(epochs),
        "device": str(device),
        "selected_pairs": selected_pairs,
        "requested_arms": requested_arms,
        "arm_records": arm_records,
        "fresh_arm_count": sum(v["status"] == "ok" for v in arm_records.values()),
        "resumed_arm_count": sum(v["status"] == "skipped" for v in arm_records.values()),
        "retained_arm_count": sum(v["status"] == "retained" for v in arm_records.values()),
        "completed_arms": completed_arms,
        "completed_arm_count": len(completed_arms),
        "failed_arms": failed_arms,
        "failed_arm_count": len(failed_arms),
        "completed_pairs": int(summary["completed_pairs"]),
        "total_pairs": int(summary["total_pairs"]),
        "pair_metric_checks": pair_checks,
        "all_completed_pairs_verified": bool(completed_selected)
        and all(pair_checks[k]["verified"] for k in completed_selected),
        "all_selected_pairs_verified": bool(selected_pairs)
        and len(completed_selected) == len(selected_pairs)
        and all(pair_checks[k]["verified"] for k in selected_pairs),
    }
    summary_dir.mkdir(parents=True, exist_ok=True)
    (summary_dir / "run_progress.json").write_text(
        json.dumps(progress, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return progress


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset-roots-dir",
        type=Path,
        default=Path("/data-read-only"),
        help="Root directory containing deterministic dataset mounts",
    )
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--summary-dir", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument(
        "--pairs",
        default="",
        help="Optional comma-separated subset of pair keys (defaults to fastest-first all 13)",
    )
    parser.add_argument(
        "--arms",
        default="with_octosense,without_octosense",
        help="Comma-separated arms to execute per pair",
    )
    parser.add_argument("--resume", action="store_true", default=False)
    parser.add_argument("--fail-fast", action="store_true", default=False)
    parser.add_argument(
        "--max-metric-diff",
        type=float,
        default=None,
        help="Override maximum absolute primary metric delta for all pairs",
    )
    parser.add_argument(
        "--max-acc-diff",
        type=float,
        default=0.008,
        help="Maximum allowed absolute accuracy delta in [0, 1] (default: 0.008 = 0.8 pp)",
    )
    parser.add_argument(
        "--max-mpjpe-diff",
        type=float,
        default=2.0,
        help="Maximum allowed absolute MPJPE delta for pose tasks (default: 2.0)",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if (AE_ROOT / "RELEASE.json").is_file():
        runtime = _load_module("_ae_release_runtime", AE_ROOT / "tools" / "candidate_runtime.py")
        root = AE_ROOT.parents[1]
        digest, wheel = runtime.identify_candidate(root)
        if wheel is None and _framework_root() != (root / "src/octosense").resolve():
            raise RuntimeError(
                "The installed OctoSense package is from another checkout. "
                "Run 'python -m pip install -e .' at the root of the evaluation checkout."
            )
        print(f"[OctoSense] sha256={digest}", flush=True)
    with tempfile.TemporaryDirectory(prefix="octosense-ae-state-") as state_dir:
        return _run(args, Path(state_dir))


def _run(args: argparse.Namespace, state_dir: Path) -> int:
    args.dataset_roots_dir = args.dataset_roots_dir.expanduser().resolve()
    args.runs_dir = args.runs_dir.expanduser().resolve()
    args.summary_dir = args.summary_dir.expanduser().resolve()
    harness = _load_module("_ae_runner_harness", NEUTRAL_DIR / "harness.py")
    make_initial_state = _load_module(
        "_ae_runner_make_initial_state", NEUTRAL_DIR / "make_initial_state.py"
    )
    compare_pairs = _load_module("_ae_runner_compare", AE_ROOT / "compare_pairs.py")

    if args.pairs.strip():
        selected_pairs = [p.strip() for p in args.pairs.split(",") if p.strip()]
    else:
        selected_pairs = list(FASTEST_FIRST_PAIRS)
    arms = [a.strip() for a in args.arms.split(",") if a.strip()]

    if not arms or any(a not in {"with_octosense", "without_octosense"} for a in arms):
        raise ValueError("--arms requires with_octosense or without_octosense")
    started_at = _utc_now()
    arm_records: dict[str, dict[str, Any]] = {}
    total_jobs = len(selected_pairs) * len(arms)
    job_idx = 0

    args.runs_dir.mkdir(parents=True, exist_ok=True)
    args.summary_dir.mkdir(parents=True, exist_ok=True)

    framework = _framework_root()
    framework_sha, _ = harness.files_digest(
        framework,
        (
            p
            for p in framework.rglob("*")
            if p.is_file() and "__pycache__" not in p.parts and p.suffix != ".pyc"
        ),
    )
    for pair_key in selected_pairs:
        protocol, protocol_sha = harness.load_protocol(pair_key)
        dataset_name = str(protocol["dataset"])
        subdir = DATASET_SUBDIRS[dataset_name]
        dataset_path = args.dataset_roots_dir / subdir

        try:
            dataset = _reference_inputs(pair_key, dataset_path)
            reference_modules = dataset.pop("reference_modules")
            initial_state_path = state_dir / "initial_state.pt"
            initial_state_sha256 = make_initial_state.generate_initial_state(
                pair_key, initial_state_path
            )["initial_state_sha256"]
        except (OSError, ValueError) as exc:
            for arm in arms:
                arm_records[f"{pair_key}/{arm}"] = {"status": "failed", "reason": str(exc)}
            print(f"[{_utc_now()}] INPUT FAILED {pair_key}: {exc}", flush=True)
            if args.fail_fast:
                break
            continue

        for arm in dict.fromkeys([*arms, "without_octosense", "with_octosense"]):
            arm_key = f"{pair_key}/{arm}"
            out_dir = args.runs_dir / pair_key / arm
            result_path = out_dir / "result.json"
            log_path = out_dir / "run.log"
            script = PAIRS_DIR / pair_key / f"{arm}.py"
            sources = [script, NEUTRAL_DIR / "__init__.py", NEUTRAL_DIR / "harness.py", NEUTRAL_DIR / "t4_subset.py"]
            if arm == "without_octosense":
                sources.append(NEUTRAL_DIR / "forbid_octosense.py")
                sources.extend(PAIRS_DIR / name for name in reference_modules)
            elif dataset_name == "hupr":
                sources.append(NEUTRAL_DIR / "hupr_captures.py")
            inputs = {
                "dataset": dataset,
                "num_workers": args.num_workers,
                "t4_subset": os.environ.get("OCTOSENSE_T4_PROFILE") == "1",
                "program_sha256": harness.files_digest(PAIRS_DIR, sources)[0],
            }
            if arm == "with_octosense":
                inputs["framework_sha256"] = framework_sha
            expected = {
                "epochs": args.epochs,
                "batch_size": protocol["batch_size"],
                "device": args.device,
                "inputs": inputs,
                "initial_state_sha256": initial_state_sha256,
                "framework_import": (
                    str(framework / "__init__.py") if arm == "with_octosense" else None
                ),
            }
            payload = compare_pairs.read_receipt(result_path)
            errors = compare_pairs.receipt_errors(
                payload, protocol, protocol_sha, arm, current=expected
            )
            if arm not in arms:
                if not errors:
                    arm_records[arm_key] = {
                        "status": "retained",
                        "receipt": str(result_path),
                        "dataset_path": str(dataset_path),
                    }
                continue
            job_idx += 1
            out_dir.mkdir(parents=True, exist_ok=True)
            if args.resume and payload and errors:
                print(f"[{_utc_now()}] REJECT {arm_key} receipt: {', '.join(errors)}", flush=True)
            if args.resume and not errors:
                arm_records[arm_key] = {
                    "status": "skipped",
                    "receipt": str(result_path),
                    "dataset_path": str(dataset_path),
                    "primary_metric_value": payload.get("primary_metric_value"),
                    "mean_epoch_sec": payload.get("mean_epoch_sec"),
                }
                print(
                    f"[{_utc_now()}] [{job_idx}/{total_jobs}] SKIP {arm_key} "
                    f"(metric={payload.get('primary_metric_value')})",
                    flush=True,
                )
                _update_summaries(
                    compare_pairs=compare_pairs,
                    runs_dir=args.runs_dir,
                    summary_dir=args.summary_dir,
                    started_at=started_at,
                    epochs=args.epochs,
                    device=args.device,
                    selected_pairs=selected_pairs,
                    arm_records=arm_records,
                    requested_arms=arms,
                    max_metric_diff=args.max_metric_diff,
                    max_acc_diff=args.max_acc_diff,
                    max_mpjpe_diff=args.max_mpjpe_diff,
                )
                continue

            if result_path.exists():
                result_path.unlink()

            cmd = [
                sys.executable,
                str(script),
                "--dataset-path",
                str(dataset_path),
                "--output-dir",
                str(out_dir),
                "--device",
                str(args.device),
                "--epochs",
                str(args.epochs),
                "--num-workers",
                str(args.num_workers),
                "--initial-state",
                str(initial_state_path),
            ]
            print(
                f"[{_utc_now()}] [{job_idx}/{total_jobs}] START {arm_key} "
                f"(dataset={dataset_path}, epochs={args.epochs}, workers={args.num_workers})",
                flush=True,
            )
            t0 = time.perf_counter()
            with log_path.open("w", encoding="utf-8") as log_handle:
                completed = subprocess.run(
                    cmd,
                    env=_arm_env(),
                    stdout=log_handle,
                    stderr=subprocess.STDOUT,
                    check=False,
                )
            elapsed = round(time.perf_counter() - t0, 2)

            payload = compare_pairs.read_receipt(result_path)
            payload["run_inputs"] = inputs
            errors = compare_pairs.receipt_errors(
                payload, protocol, protocol_sha, arm, current=expected
            )
            if completed.returncode == 0 and not errors:
                payload["input_error"] = "Source recheck pending after training"
                harness.write_result(result_path, payload)
                arm_records[arm_key] = {
                    "status": "ok", "receipt": str(result_path), "dataset_path": str(dataset_path),
                    "elapsed_sec": elapsed,
                    "primary_metric_value": payload.get("primary_metric_value"),
                    "first_batch_sec": payload.get("first_batch_sec"),
                    "mean_epoch_sec": payload.get("mean_epoch_sec"),
                    "peak_memory_gb": payload.get("peak_memory_gb"),
                }
                print(
                    f"[{_utc_now()}] [{job_idx}/{total_jobs}] DONE {arm_key} "
                    f"elapsed={elapsed}s metric={payload.get('primary_metric_value')} "
                    f"epoch={payload.get('mean_epoch_sec')}s mem={payload.get('peak_memory_gb')}GB",
                    flush=True,
                )
            else:
                tail = log_path.read_text(encoding="utf-8", errors="replace").splitlines()[-30:]
                arm_records[arm_key] = {
                    "status": "failed",
                    "receipt_errors": errors,
                    "returncode": int(completed.returncode),
                    "elapsed_sec": elapsed,
                    "log_path": str(log_path),
                    "tail": tail,
                }
                print(
                    f"[{_utc_now()}] [{job_idx}/{total_jobs}] FAIL {arm_key} "
                    f"(rc={completed.returncode}, elapsed={elapsed}s)\n"
                    + "\n".join(tail[-10:]),
                    flush=True,
                )
                _update_summaries(
                    compare_pairs=compare_pairs,
                    runs_dir=args.runs_dir,
                    summary_dir=args.summary_dir,
                    started_at=started_at,
                    epochs=args.epochs,
                    device=args.device,
                    selected_pairs=selected_pairs,
                    arm_records=arm_records,
                    requested_arms=arms,
                    max_metric_diff=args.max_metric_diff,
                    max_acc_diff=args.max_acc_diff,
                    max_mpjpe_diff=args.max_mpjpe_diff,
                )
                if args.fail_fast:
                    break
                continue

            _update_summaries(
                compare_pairs=compare_pairs,
                runs_dir=args.runs_dir,
                summary_dir=args.summary_dir,
                started_at=started_at,
                epochs=args.epochs,
                device=args.device,
                selected_pairs=selected_pairs,
                arm_records=arm_records,
                requested_arms=arms,
                max_metric_diff=args.max_metric_diff,
                max_acc_diff=args.max_acc_diff,
                max_mpjpe_diff=args.max_mpjpe_diff,
            )

        # Reject a changing dataset, including edits between the two measured arms.
        fresh_keys = [key for key, record in arm_records.items()
                      if key.startswith(pair_key + "/") and record["status"] == "ok"]
        if fresh_keys:
            try:
                final_dataset = _reference_inputs(pair_key, dataset_path)
                final_dataset.pop("reference_modules", None)
                if final_dataset != dataset:
                    raise ValueError("Reference inputs changed during paired execution")
            except (OSError, ValueError) as exc:
                for key in fresh_keys:
                    arm_records[key].update(status="failed", reason=str(exc))
            for key in fresh_keys:
                record = arm_records[key]
                path = Path(record["receipt"])
                payload = compare_pairs.read_receipt(path)
                if record["status"] == "ok":
                    payload.pop("input_error")
                else:
                    payload["input_error"] = record["reason"]
                harness.write_result(path, payload)
        if args.fail_fast and any(
            arm_records.get(f"{pair_key}/{arm}", {}).get("status") == "failed" for arm in arms
        ):
            break

    final_progress = _update_summaries(
        compare_pairs=compare_pairs,
        runs_dir=args.runs_dir,
        summary_dir=args.summary_dir,
        started_at=started_at,
        epochs=args.epochs,
        device=args.device,
        selected_pairs=selected_pairs,
        arm_records=arm_records,
        requested_arms=arms,
        max_metric_diff=args.max_metric_diff,
        max_acc_diff=args.max_acc_diff,
        max_mpjpe_diff=args.max_mpjpe_diff,
    )
    print(json.dumps(final_progress, indent=2, sort_keys=True), flush=True)
    return (
        0
        if (
            final_progress["failed_arm_count"] == 0
            and final_progress["all_selected_pairs_verified"]
        )
        else 1
    )


if __name__ == "__main__":
    raise SystemExit(main())
