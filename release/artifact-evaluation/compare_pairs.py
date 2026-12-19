"""Compare 13 paired AE runs with the camera-ready Table 2 references."""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import sys
from fractions import Fraction
from pathlib import Path
from typing import Any

AE_ROOT = Path(__file__).resolve().parent
PAIRS_DIR = AE_ROOT / "pairs"
NEUTRAL_DIR = PAIRS_DIR / "_neutral"
TOOLS_DIR = AE_ROOT / "tools"
_HEX64_CHARS = frozenset("0123456789abcdef")
DEFAULT_ACC_TOLERANCE = 0.008
DEFAULT_MPJPE_TOLERANCE = 2.0


def primary_metric_tolerance(protocol: dict[str, Any]) -> float:
    """Return the allowed absolute primary-metric parity tolerance for a protocol."""
    explicit = protocol.get("tolerance")
    if _is_finite_number(explicit) and float(explicit) >= 0.0:
        return float(explicit)
    if protocol.get("task_kind") == "pose" or protocol.get("primary_metric") == "mpjpe":
        return DEFAULT_MPJPE_TOLERANCE
    return DEFAULT_ACC_TOLERANCE


def _is_hex64(value: object) -> bool:
    return (
        isinstance(value, str)
        and len(value) == 64
        and all(ch in _HEX64_CHARS for ch in value)
    )


def _is_valid_split_sha(value: object) -> bool:
    return (
        isinstance(value, dict)
        and _is_hex64(value.get("overall"))
        and all(isinstance(k, str) and _is_hex64(v) for k, v in value.items())
    )


def _is_finite_number(value: object) -> bool:
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def _load_module(full_name: str, path: Path):
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _find_arm_result(runs_dir: Path, pair_key: str, arm: str) -> Path | None:
    aliases = (
        ("with_octosense", "with") if arm == "with_octosense" else ("without_octosense", "without")
    )
    for folder in aliases:
        candidate = runs_dir / pair_key / folder / "result.json"
        if candidate.is_file():
            return candidate
    return None


def read_receipt(path: Path) -> dict[str, Any]:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _positive_count(value: object) -> bool:
    return type(value) is int and value > 0


def receipt_errors(
    receipt: dict,
    protocol: dict,
    protocol_sha: str,
    arm: str,
    *,
    current: dict | None = None,
) -> list[str]:
    """Validate the role, protocol and actual metric evidence at a single arm boundary."""
    harness = _load_module("_ae_compare_harness", NEUTRAL_DIR / "harness.py")
    split = protocol["primary_metric_split"]
    metric = protocol["primary_metric"]
    required = {
        "receipt_version": harness.RECEIPT_VERSION,
        "pair_key": protocol["pair_key"],
        "arm": arm,
        "protocol_sha256": protocol_sha,
        "seed": protocol["seed"],
        "primary_metric": metric,
        "primary_metric_split": split,
    }
    errors = [
        key
        for key, expected in required.items()
        if type(receipt.get(key)) is not type(expected) or receipt.get(key) != expected
    ]
    if "input_error" in receipt:
        errors.append("input_error")
    if not _is_hex64(receipt.get("initial_state_sha256")) or (
        current is not None
        and receipt["initial_state_sha256"] != current["initial_state_sha256"]
    ):
        errors.append("initial_state_sha256")
    for key in ("epochs", "batch_size"):
        if not _positive_count(receipt.get(key)):
            errors.append(key)
    counts = receipt.get("sample_counts")
    split_sha = receipt.get("split_sample_id_sha256")
    if (
        not isinstance(counts, dict)
        or any(type(v) is not int or v < 0 for v in counts.values())
        or not (_positive_count(counts.get("train")) and _positive_count(counts.get(split)))
    ):
        errors.append("sample_counts")
    if (
        not isinstance(split_sha, dict)
        or not _is_valid_split_sha(split_sha)
        or not (isinstance(counts, dict) and split_sha.keys() == counts.keys() | {"overall"})
    ):
        errors.append("split_sample_id_sha256")
    metrics = receipt.get("metrics")
    metrics = metrics if isinstance(metrics, dict) else {}
    value = metrics.get(f"{split}_{metric}")
    if (
        not _is_finite_number(value)
        or not _is_finite_number(receipt.get("primary_metric_value"))
        or (value != receipt.get("primary_metric_value"))
        or value < 0
        or (metric == "accuracy" and value > 1)
    ):
        errors.append("primary_metric_value")
    count_key = f"{split}_count"
    observed = metrics.get(count_key)
    units_per_sample = protocol["split"]["num_joints"] if metric == "mpjpe" else 1
    loss_params = protocol["loss_params"]
    has_ignore_index = loss_params.get("ignore_index") is not None
    expected_count = (
        counts[split] * units_per_sample
        if isinstance(counts, dict) and _positive_count(counts.get(split))
        else None
    )
    if not _positive_count(observed) or (
        expected_count is not None
        and (observed > expected_count if has_ignore_index else observed != expected_count)
    ):
        errors.append("primary_metric_count")
    elif metric == "accuracy" and "primary_metric_value" not in errors:
        # Both producers report correct / observed as a binary64 ratio.
        correct = round(Fraction(value) * observed)
        if not math.isclose(
            value, correct / observed, rel_tol=0.0, abs_tol=4 * math.ulp(value)
        ):
            errors.append("accuracy_not_attainable")
    if current is not None:
        for key in ("first_batch_sec", "mean_epoch_sec"):
            if not _is_finite_number(receipt.get(key)) or receipt[key] <= 0:
                errors.append(key)
        if (
            receipt.get("epochs") != current["epochs"]
            or receipt.get("batch_size") != current["batch_size"]
        ):
            errors.append("requested_epochs_or_batch_size")
        if (
            not isinstance(receipt.get("hardware"), dict)
            or receipt["hardware"].get("device") != current["device"]
        ):
            errors.append("requested_device")
        if current["inputs"] is None or receipt.get("run_inputs") != current["inputs"]:
            errors.append("run_inputs")
        if receipt.get("framework_import") != current["framework_import"]:
            errors.append("framework_import")
        if current["inputs"] is not None:
            source = current["inputs"]["dataset"]
            if split_sha != source["split_sample_id_sha256"] or counts != source["sample_counts"]:
                errors.append("reference_split_membership")
    return errors


def _fmt(value: object, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def build_comparison_summary(
    runs_dir: str | Path,
    *,
    output_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Read pair run outputs under ``runs_dir`` and build JSON + Markdown comparison."""
    harness = _load_module("_ae_compare_harness", NEUTRAL_DIR / "harness.py")
    count_lloc = _load_module("_ae_compare_count_lloc", TOOLS_DIR / "count_lloc.py")

    runs_path = Path(runs_dir)
    entries: list[dict[str, Any]] = []
    completed_count = 0
    invalid_count = 0

    for pair_key in harness.list_protocol_keys():
        protocol, protocol_sha = harness.load_protocol(pair_key)
        paper = protocol["paper"]
        lloc_info = count_lloc.compare_pair_lloc(pair_key)

        wo_file = _find_arm_result(runs_path, pair_key, "without_octosense")
        w_file = _find_arm_result(runs_path, pair_key, "with_octosense")

        if wo_file is None or w_file is None:
            entries.append(
                {
                    "pair_key": pair_key,
                    "dataset": protocol["dataset"],
                    "task_kind": protocol["task_kind"],
                    "status": "pending",
                    "protocol_sha256": protocol_sha,
                    "paper": paper,
                    "lloc": lloc_info,
                    "missing_arms": [
                        arm
                        for arm, path in (
                            ("without_octosense", wo_file),
                            ("with_octosense", w_file),
                        )
                        if path is None
                    ],
                }
            )
            continue

        wo = read_receipt(wo_file)
        w = read_receipt(w_file)

        wo_sha = wo.get("split_sample_id_sha256")
        w_sha = w.get("split_sample_id_sha256")
        split_match = _is_valid_split_sha(wo_sha) and _is_valid_split_sha(w_sha) and wo_sha == w_sha
        wo_state = wo.get("initial_state_sha256")
        w_state = w.get("initial_state_sha256")
        state_match = _is_hex64(wo_state) and wo_state == w_state
        protocol_sha_match = (
            isinstance(wo.get("protocol_sha256"), str)
            and wo.get("protocol_sha256") == protocol_sha
            and isinstance(w.get("protocol_sha256"), str)
            and w.get("protocol_sha256") == protocol_sha
        )
        wo_metric = wo.get("primary_metric_value")
        w_metric = w.get("primary_metric_value")
        if _is_finite_number(wo_metric) and _is_finite_number(w_metric):
            metric_delta = round(float(w_metric) - float(wo_metric), 6)
            metric_abs_delta = abs(metric_delta)
        else:
            metric_delta = None
            metric_abs_delta = None

        errors = {
            arm: problems
            for arm, receipt in (("without_octosense", wo), ("with_octosense", w))
            if (problems := receipt_errors(receipt, protocol, protocol_sha, arm))
        }
        cross_errors = [
            key
            for key in ("seed", "epochs", "batch_size", "sample_counts")
            if wo.get(key) != w.get(key)
        ]
        for label, valid in (
            ("split_digest", split_match),
            ("initial_state_digest", state_match),
            ("protocol_digest", protocol_sha_match),
        ):
            if not valid:
                cross_errors.append(label)
        wo_device = (
            (wo.get("hardware") or {}).get("device")
            if isinstance(wo.get("hardware"), dict)
            else None
        )
        w_device = (
            (w.get("hardware") or {}).get("device") if isinstance(w.get("hardware"), dict) else None
        )
        if not isinstance(wo_device, str) or not wo_device or wo_device != w_device:
            cross_errors.append("device")
        inputs_wo, inputs_w = wo.get("run_inputs"), w.get("run_inputs")
        if inputs_wo is not None or inputs_w is not None:
            if not isinstance(inputs_wo, dict) or not isinstance(inputs_w, dict):
                cross_errors.append("run_inputs")
            else:
                for key in ("dataset", "num_workers"):
                    if inputs_wo.get(key) != inputs_w.get(key):
                        cross_errors.append(key)
                for receipt, inputs in ((wo, inputs_wo), (w, inputs_w)):
                    manifest = inputs.get("dataset")
                    if (
                        not isinstance(manifest, dict)
                        or not _is_hex64(manifest.get("source_sha256"))
                        or not (
                            _positive_count(manifest.get("file_count"))
                            and manifest.get("sample_counts") == receipt.get("sample_counts")
                            and manifest.get("split_sample_id_sha256")
                            == receipt.get("split_sample_id_sha256")
                        )
                    ):
                        cross_errors.append("reference_split_membership")
        count_key = protocol["primary_metric_split"] + "_count"
        if (
            isinstance(wo.get("metrics"), dict)
            and isinstance(w.get("metrics"), dict)
            and wo["metrics"].get(count_key) != w["metrics"].get(count_key)
        ):
            cross_errors.append("primary_metric_count")
        if (
            not errors
            and not cross_errors
            and wo.get("epochs") == int(protocol["epochs"])
            and w.get("epochs") == int(protocol["epochs"])
            and _is_finite_number(wo_metric)
            and _is_finite_number(w_metric)
        ):
            if abs(float(w_metric) - float(wo_metric)) > primary_metric_tolerance(protocol):
                cross_errors.append("primary_metric_tolerance")
        if cross_errors:
            errors["pair"] = sorted(set(cross_errors))
        if errors:
            invalid_count += 1
        else:
            completed_count += 1

        entries.append(
            {
                "pair_key": pair_key,
                "dataset": protocol["dataset"],
                "task_kind": protocol["task_kind"],
                "status": "invalid" if errors else "completed",
                "receipt_errors": errors,
                "evidence_source": "recorded_receipts",
                "protocol_sha256": protocol_sha,
                "protocol_sha256_wo": wo.get("protocol_sha256"),
                "protocol_sha256_w": w.get("protocol_sha256"),
                "protocol_sha_match": protocol_sha_match,
                "split_sha_match": bool(split_match),
                "initial_state_sha256_wo": wo_state,
                "initial_state_sha256_w": w_state,
                "initial_state_sha_match": state_match,
                "primary_metric": protocol["primary_metric"],
                "primary_count_wo": wo["metrics"].get(count_key)
                if isinstance(wo.get("metrics"), dict)
                else None,
                "primary_count_w": w["metrics"].get(count_key)
                if isinstance(w.get("metrics"), dict)
                else None,
                "metric_wo": wo_metric,
                "metric_w": w_metric,
                "metric_delta": metric_delta,
                "metric_abs_delta": metric_abs_delta,
                "first_batch_wo": wo.get("first_batch_sec"),
                "first_batch_w": w.get("first_batch_sec"),
                "epoch_wo": wo.get("mean_epoch_sec"),
                "epoch_w": w.get("mean_epoch_sec"),
                "mem_wo": wo.get("peak_memory_gb"),
                "mem_w": w.get("peak_memory_gb"),
                "device_wo": wo_device,
                "device_w": w_device,
                "paper": paper,
                "lloc": lloc_info,
            }
        )

    summary = {
        "total_pairs": len(entries),
        "completed_pairs": completed_count,
        "invalid_pairs": invalid_count,
        "pending_pairs": len(entries) - completed_count - invalid_count,
        "runs_dir": str(runs_path),
        "pairs": entries,
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "comparison_summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (out_dir / "comparison_table.md").write_text(
            render_comparison_markdown(summary),
            encoding="utf-8",
        )
    return summary


def render_comparison_markdown(summary: dict[str, Any]) -> str:
    """Render paired results and the corresponding Table 2 reference values."""
    lines = [
        "# OctoSense 13-Pair Artifact Evaluation Comparison",
        "",
        f"- Completed pairs: **{summary['completed_pairs']} / {summary['total_pairs']}**",
        f"- Pending pairs: **{summary['pending_pairs']}**",
        f"- Invalid pairs: **{summary['invalid_pairs']}**",
        "",
        "Brackets contain camera-ready Table 2 values. Current LLOC is counted from "
        "the AE source, including the independent HuPR baseline preparation file, even for unrun pairs.",
        "",
        (
            "| Pair | Status | Split SHA | Init SHA | 1st-batch (w/o -> w/) [Paper] "
            "| Epoch s (w/o -> w/) [Paper] | Peak GiB (w/o / w/) [Paper] "
            "| Current LLOC (w/o -> w/) [Paper] | Primary Metric (w/o / w/) |"
        ),
        "| --- | --- | :---: | :---: | --- | --- | --- | --- | --- |",
    ]
    for item in summary["pairs"]:
        paper = item["paper"]
        lloc = item.get("lloc") or {}
        if lloc.get("status") == "measured":
            lloc_cell = (
                f"{lloc['repro_wo']} -> {lloc['repro_w']} "
                f"[{paper['lloc_wo']} -> {paper['lloc_w']}]"
            )
        else:
            lloc_cell = f"- [{paper['lloc_wo']} -> {paper['lloc_w']}]"

        if item["status"] != "completed":
            lines.append(
                f"| `{item['pair_key']}` | {item['status']} | - | - | "
                f"- [{paper['first_batch_wo']:.2f} -> {paper['first_batch_w']:.2f}] | "
                f"- [{paper['epoch_wo']:.2f} -> {paper['epoch_w']:.2f}] | "
                f"- [{paper['mem_wo']:.2f} / {paper['mem_w']:.2f}] | "
                f"{lloc_cell} | - |"
            )
            continue

        lines.append(
            f"| `{item['pair_key']}` | completed | "
            f"{'OK' if item['split_sha_match'] else 'MISMATCH'} | "
            f"{'OK' if item['initial_state_sha_match'] else 'MISMATCH'} | "
            f"{_fmt(item['first_batch_wo'])} -> {_fmt(item['first_batch_w'])} "
            f"[{paper['first_batch_wo']:.2f} -> {paper['first_batch_w']:.2f}] | "
            f"{_fmt(item['epoch_wo'])} -> {_fmt(item['epoch_w'])} "
            f"[{paper['epoch_wo']:.2f} -> {paper['epoch_w']:.2f}] | "
            f"{_fmt(item['mem_wo'])} / {_fmt(item['mem_w'])} "
            f"[{paper['mem_wo']:.2f} / {paper['mem_w']:.2f}] | "
            f"{lloc_cell} | "
            f"{_fmt(item['metric_wo'], 4)} / {_fmt(item['metric_w'], 4)} |"
        )
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--runs-dir",
        type=Path,
        default=AE_ROOT / "runs",
        help="Directory containing <pair_key>/{with,without}_octosense/result.json",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=AE_ROOT / "summary",
        help="Directory to write comparison_summary.json and comparison_table.md",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    summary = build_comparison_summary(args.runs_dir, output_dir=args.output_dir)
    print(
        json.dumps(
            {
                "total_pairs": summary["total_pairs"],
                "completed_pairs": summary["completed_pairs"],
                "invalid_pairs": summary["invalid_pairs"],
                "pending_pairs": summary["pending_pairs"],
                "output_dir": str(args.output_dir),
            },
            indent=2,
        )
    )
    return int(summary["invalid_pairs"] > 0)


if __name__ == "__main__":
    raise SystemExit(main())
