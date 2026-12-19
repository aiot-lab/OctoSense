"""Render optional per-dataset comparisons from the current batch or standalone run.

The two evaluation notebooks display the full Table 2 via table2_training.py."""

import hashlib
import html
import importlib.util
import json
import sys
import tempfile
from pathlib import Path


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def render_table2_report(
    repo, results, candidate, selected_datasets, run_config, paired=True, *, batch_id
):
    """Return (HTML, rows) from the current batch index and validated arm receipts."""
    repo, results = Path(repo).resolve(), Path(results).resolve()
    ae = repo / "release/artifact-evaluation"

    compare = _load_module("_table2_compare", ae / "compare_pairs.py")
    harness = _load_module("_ae_compare_harness", ae / "pairs/_neutral/harness.py")
    runtime = _load_module("_table2_runtime", ae / "tools/candidate_runtime.py")
    if runtime.identify_candidate(repo)[0] != candidate:
        raise ValueError("Loaded checkout differs from the running candidate")
    storage = _load_module("_table2_storage", ae / "tools/colab_storage.py")
    status_path = storage.indexed_path(results, "batches", batch_id, "batch_run_status.json")
    snapshot = status_path.read_bytes()
    status = json.loads(snapshot)
    if not batch_id or status.get("batch_id") != batch_id:
        raise ValueError("Batch status belongs to a different launcher invocation")
    if status.get("candidate_sha256") != candidate or status.get("run_config") != run_config:
        raise ValueError("Batch candidate or training budget differs from this notebook")
    if status.get("include_paired") != paired:
        raise ValueError("Table 2 selection differs from the running batch")
    requested = set(
        selected_datasets.split() if isinstance(selected_datasets, str) else selected_datasets or []
    )
    runner = _load_module("_table2_batch_runner", ae / "tools/run_all_colab.py")
    aliases = dict((*runner.ORDERED_NOTEBOOKS, runner.ERROR_DETECTION_NOTEBOOK, runner.WIFI_SWAP_NOTEBOOK))
    requested = {aliases.get(item, item) for item in requested}
    selected = set(status["selected_datasets"])
    expected = requested or set(aliases.values())
    feature_notebooks = {"semantic_error_detection", "wifi_swap"}
    if selected - feature_notebooks != expected - feature_notebooks:
        raise ValueError("Batch selected datasets differ from this notebook")
    if not paired and run_config.get("run_mode") in {"paper_full", "no_training"}:
        if snapshot != status_path.read_bytes():
            raise RuntimeError("Batch status advanced while reading; rerun this summary cell")
        if run_config["run_mode"] == "no_training":
            if selected != (set(aliases.values()) - {"wifi_swap"}):
                raise ValueError("Expected all ten dataset views and the semantic checks.")
            return "", {}
        return "", {}
    runs = {item["dataset_id"]: item for item in status["runs"]}
    protocols = {key: harness.load_protocol(key)[0] for key in harness.list_protocol_keys()}
    paper_order = (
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
    if tuple(protocols) != paper_order:
        raise ValueError("Protocol inventory/order differs from the 13-row paper preview")
    rows, receipts = {}, {}
    arms = ("without_octosense", "with_octosense")

    def read_json(path):
        content = path.read_bytes()
        return json.loads(content), hashlib.sha256(content).hexdigest(), content

    with tempfile.TemporaryDirectory(prefix="octosense-table2-report-") as temporary:
        temporary = Path(temporary)
        for key, protocol in protocols.items():
            ds = protocol["dataset"]
            row = {"status": "Not selected", "details": "", "arms": {}, "provenance": {}, "valid_pair": False}
            rows[key] = row
            if ds not in selected:
                continue
            if not paired:
                row["status"] = "Table 2 disabled"
                continue
            entry = runs.get(ds)
            row["status"] = "Pending"
            if not entry:
                continue
            row["status"] = entry["status"].capitalize()
            if (
                entry.get("batch_id") != batch_id
                or entry.get("batch_started_at") != status["started_at"]
                or entry.get("execution_mode") not in {"fresh", "reused"}
            ):
                row.update(
                    status="Previous run",
                    details="Receipt has no validated execution/reuse marker for this batch",
                )
                continue
            if entry["status"] == "missing_notebook":
                row.update(
                    status="Missing notebook", details=str(entry.get("error", "Notebook missing"))
                )
                continue
            try:
                if entry.get("run_config") != run_config or not entry.get("run_id"):
                    raise ValueError("Dataset run identity or budget is missing")
                notebook = (ae / "colab" / entry["notebook"]).resolve()
                if (
                    notebook.parent != (ae / "colab").resolve()
                    or notebook.stem.split("_", 1)[-1] != ds
                ):
                    raise ValueError("Notebook source ID differs from the selected dataset")
                if entry["status"] != "running":
                    if hashlib.sha256(notebook.read_bytes()).hexdigest() != entry.get(
                        "source_notebook_sha256"
                    ):
                        raise ValueError("Dataset source notebook changed")
                pair_path = storage.indexed_path(results / ds, "paired_ae", entry["run_id"], "paired_summary.json")
                if not pair_path.exists():
                    row["details"] = "Waiting for Table 2 receipts"
                    continue
                summary, summary_sha, _ = read_json(pair_path)
                if (
                    summary.get("candidate_sha256") != candidate
                    or summary.get("run_id") != entry["run_id"]
                ):
                    raise ValueError("Paired summary belongs to another run")
                expected_keys = [k for k, p in protocols.items() if p["dataset"] == ds]
                if set(summary.get("selected_pairs", [])) != set(expected_keys):
                    raise ValueError("Paired selection differs from the dataset protocol")
                if entry["status"] == "passed" and (
                    summary.get("status") != "completed" or not entry.get("paired_summary_sha256")
                ):
                    raise ValueError("Passed dataset lacks a bound completed paired summary")
                if entry.get("paired_summary_sha256"):
                    if summary_sha != entry["paired_summary_sha256"] or summary != entry.get(
                        "paired_summary"
                    ):
                        raise ValueError("Paired summary differs from the final batch index")
                pair_blocked = summary.get("status") == "blocked" and (not summary.get("blocked_pairs") or key in summary["blocked_pairs"])
                if pair_blocked:
                    row.update(status="Blocked", details=summary.get("blocked_pairs", {}).get(key) or summary.get("reason", "Input unavailable"))
                record = summary.get("pairs", {}).get(key, {})
                if not record and not pair_blocked:
                    row["status"] = (
                        "Missing pair" if summary.get("status") == "completed" else row["status"]
                    )
                    row["details"] = "No indexed arm receipts for this pair"
                for arm in arms:
                    if arm not in record:
                        continue
                    try:
                        index = record[arm]
                        expected = (
                            results / ds / "paired_ae" / entry["run_id"] / key / arm / "result.json"
                        ).resolve()
                        path = Path(index["result_file"]).resolve()
                        if path != expected or not path.is_relative_to(results):
                            raise ValueError("Arm result path escapes this indexed run")
                        payload, digest, content = read_json(path)
                        expected_epochs = run_config["epochs"] or protocol["epochs"]
                        if index.get("sha256") != digest or index.get("status") != "completed":
                            raise ValueError("Arm digest or completion status is invalid")
                        if payload.get("epochs") != expected_epochs or payload.get(
                            "batch_size"
                        ) != index.get("batch_size"):
                            raise ValueError(
                                "Arm epochs or batch differs from its indexed settings"
                            )
                        observed = payload.get("actual_epochs_completed")
                        if (
                            type(observed) is not int or not 0 < observed <= expected_epochs
                            or index.get("observed_epochs") != observed
                            or (
                                observed < expected_epochs
                                and (payload.get("termination_reason") != "early_stopping" or not protocol.get("early_stopping"))
                            )
                        ):
                            raise ValueError("Arm has an invalid epoch completion record")
                        errors = compare.receipt_errors(
                            payload, protocol, harness.load_protocol(key)[1], arm
                        )
                        if errors:
                            raise ValueError("Invalid arm receipt " + ", ".join(errors))
                        if any(
                            not compare._is_finite_number(payload.get(f)) or payload[f] < 0
                            for f in ("first_batch_sec", "mean_epoch_sec", "peak_memory_gb")
                        ):
                            raise ValueError("Missing or invalid CUDA timing/memory measurements")
                        row["arms"][arm] = payload
                        row["provenance"][arm] = {
                            "execution_mode": index.get("execution_mode", entry["execution_mode"]),
                            "source_run_id": index.get("source_run_id") or entry["run_id"],
                        }
                        target = temporary / key / arm / "result.json"
                        target.parent.mkdir(parents=True)
                        target.write_bytes(content)
                    except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
                        row["status"] = "Unverified"
                        row["details"] += f"{arm}: {error}; "
                if row["arms"]:
                    row["status"] = ("Blocked · one arm complete" if pair_blocked and len(row["arms"]) == 1
                                     else "One arm complete" if len(row["arms"]) == 1 else "Checking pair")
                if entry["status"] == "failed":
                    row["details"] += "Dataset failed; verified arm results retained"
            except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
                row.update(status="Unverified", details=str(error), arms={})
                for arm in arms:
                    (temporary / key / arm / "result.json").unlink(missing_ok=True)
        measured = compare.build_comparison_summary(temporary)
        for item in measured["pairs"]:
            key = item["pair_key"]
            receipts[key] = item
            if len(rows[key]["arms"]) == 2:
                valid = item["status"] == "completed"
                rows[key]["valid_pair"] = valid
                entry = runs[protocols[key]["dataset"]]
                finalized = entry["status"] == "passed" and bool(entry.get("paired_summary_sha256"))
                reused_arms = sum(p["execution_mode"] == "reused" for p in rows[key]["provenance"].values())
                completed_status = "Reused · verified" if reused_arms == 2 or entry.get("execution_mode") == "reused" else (
                    "Completed · mixed reuse" if reused_arms else "Completed"
                )
                rows[key]["status"] = (
                    (
                        completed_status
                        if finalized
                        else "Pair verified · dataset " + entry["status"]
                    )
                    if valid
                    else "Pair mismatch"
                )
                if item.get("receipt_errors"):
                    rows[key]["details"] = json.dumps(item["receipt_errors"])
    if snapshot != status_path.read_bytes():
        raise RuntimeError("Batch status advanced while reading; rerun this summary cell")

    output = _render_table2_html(
        protocols, rows, receipts, run_config, candidate=candidate,
        identity_label="Batch ID", identity=batch_id,
    )
    report_dir = results / "batches" / batch_id
    storage.atomic_text(report_dir / "table2.html", output)
    storage.atomic_json(report_dir / "table2_rows.json", rows)
    storage.atomic_text(results / "table2.html", output)
    storage.atomic_json(results / "table2_rows.json", rows)
    return output, rows


def render_standalone_table2_report(
    repo, dataset_results, candidate, selected_pairs, run_config, *, run_id
):
    """Render the exact standalone paired run using its persisted result index."""
    repo, dataset_results = Path(repo).resolve(), Path(dataset_results).resolve()
    ae = repo / "release/artifact-evaluation"
    runtime = _load_module("_standalone_table2_runtime", ae / "tools/candidate_runtime.py")
    if runtime.identify_candidate(repo)[0] != candidate:
        raise ValueError("Loaded checkout differs from the running candidate")
    compare = _load_module("_standalone_table2_compare", ae / "compare_pairs.py")
    harness = _load_module("_ae_compare_harness", ae / "pairs/_neutral/harness.py")
    storage = _load_module("_standalone_table2_storage", ae / "tools/colab_storage.py")
    summary_path = storage.indexed_path(
        dataset_results, "paired_ae", run_id, "paired_summary.json"
    )
    snapshot = summary_path.read_bytes()
    summary = json.loads(snapshot)
    keys = list(selected_pairs)
    if not keys or len(keys) != len(set(keys)) or set(keys) - set(harness.list_protocol_keys()):
        raise ValueError("Unknown or repeated Table 2 pairs")
    if (
        summary.get("candidate_sha256") != candidate
        or summary.get("run_id") != run_id
        or summary.get("selected_pairs") != keys
    ):
        raise ValueError("Paired summary belongs to another source, run, or selection")
    protocols = {key: harness.load_protocol(key)[0] for key in keys}
    if len({p["dataset"] for p in protocols.values()}) != 1:
        raise ValueError("Standalone Table 2 pairs must belong to the same dataset")
    rows = {}
    with tempfile.TemporaryDirectory(prefix="octosense-standalone-table2-") as temporary:
        temporary = Path(temporary)
        for key, protocol in protocols.items():
            row = dict(status="Pending", details="", arms={}, provenance={}, valid_pair=False)
            rows[key] = row
            blocked = summary.get("blocked_pairs", {}).get(key)
            if blocked:
                row.update(status="Blocked", details=blocked)
            record = summary.get("pairs", {}).get(key, {})
            for arm in ("without_octosense", "with_octosense"):
                if arm not in record:
                    continue
                try:
                    index = record[arm]
                    path = Path(index["result_file"]).resolve()
                    expected_path = (
                        dataset_results / "paired_ae" / run_id / key / arm / "result.json"
                    ).resolve()
                    if path != expected_path or not path.is_relative_to(dataset_results):
                        raise ValueError("Arm result path escapes this indexed run")
                    content = path.read_bytes()
                    payload = json.loads(content)
                    if (
                        index.get("status") != "completed"
                        or hashlib.sha256(content).hexdigest() != index.get("sha256")
                    ):
                        raise ValueError("Arm digest or completion status is invalid")
                    expected_epochs = run_config["epochs"] or protocol["epochs"]
                    observed = payload.get("actual_epochs_completed")
                    if (
                        payload.get("epochs") != expected_epochs
                        or index.get("epochs") != expected_epochs
                        or payload.get("batch_size") != index.get("batch_size")
                        or type(observed) is not int
                        or not 0 < observed <= expected_epochs
                        or index.get("observed_epochs") != observed
                        or (
                            observed < expected_epochs
                            and (
                                payload.get("termination_reason") != "early_stopping"
                                or not protocol.get("early_stopping")
                            )
                        )
                    ):
                        raise ValueError("Arm budget or completion record is invalid")
                    errors = compare.receipt_errors(
                        payload, protocol, harness.load_protocol(key)[1], arm
                    )
                    if errors:
                        raise ValueError("Invalid arm receipt " + ", ".join(errors))
                    if any(
                        not compare._is_finite_number(payload.get(field)) or payload[field] < 0
                        for field in ("first_batch_sec", "mean_epoch_sec", "peak_memory_gb")
                    ):
                        raise ValueError("Missing or invalid CUDA timing/memory measurements")
                    row["arms"][arm] = payload
                    row["provenance"][arm] = {
                        "execution_mode": index.get("execution_mode", "fresh"),
                        "source_run_id": index.get("source_run_id") or run_id,
                    }
                    target = temporary / key / arm / "result.json"
                    target.parent.mkdir(parents=True)
                    target.write_bytes(content)
                except (OSError, KeyError, TypeError, ValueError, AttributeError) as error:
                    row["status"] = "Unverified"
                    row["details"] += f"{arm}: {error}; "
            if len(row["arms"]) == 1:
                row["status"] = "Blocked · one arm complete" if blocked else "One arm complete"
            elif not record and summary.get("status") == "completed":
                row["status"] = "Missing pair"
        comparisons = {
            item["pair_key"]: item for item in compare.build_comparison_summary(temporary)["pairs"]
        }
        for key, row in rows.items():
            if len(row["arms"]) != 2:
                continue
            comparison = comparisons[key]
            row["valid_pair"] = comparison["status"] == "completed"
            if not row["valid_pair"]:
                row.update(status="Pair mismatch", details=json.dumps(comparison["receipt_errors"]))
            elif summary.get("status") != "completed":
                row["status"] = "Pair verified · run " + str(summary.get("status", "incomplete"))
            else:
                reused = sum(p["execution_mode"] == "reused" for p in row["provenance"].values())
                row["status"] = (
                    "Reused · verified" if reused == 2 else
                    "Completed · mixed reuse" if reused else "Completed"
                )
    if snapshot != summary_path.read_bytes():
        raise RuntimeError("Paired summary advanced while reading; rerun this summary cell")
    output = _render_table2_html(
        protocols, rows, comparisons, run_config, candidate=candidate,
        identity_label="Run ID", identity=run_id,
    )
    report_dir = dataset_results / "paired_ae" / run_id
    storage.atomic_text(report_dir / "table2.html", output)
    storage.atomic_json(report_dir / "table2_rows.json", rows)
    return output, rows


def _render_table2_html(
    protocols, rows, receipts, run_config, *, candidate, identity_label, identity
):
    """Render batch and standalone evidence with the same Table 2 columns."""
    arms = ("without_octosense", "with_octosense")
    def number(value):
        return "—" if value is None else f"{value:.2f}"

    def group(left, right, valid=True, integer=False):
        delta = None if not valid or left is None or right is None else right - left
        format_value = (
            (lambda value: "—" if value is None else str(int(value))) if integer else number
        )
        difference = "—" if delta is None else f"{delta:+.2f}"
        if integer and delta is not None:
            difference = f"{int(delta):+d}" + (f" ({100 * delta / left:+.2f}%)" if left else "")
        values = (format_value(left), format_value(right), difference)
        return "".join(f"<td>{html.escape(v)}</td>" for v in values)

    def text_cell(value):
        return "<td>" + html.escape(str(value)) + "</td>"

    heading = (
        "<tr><th rowspan='2'>Dataset</th><th rowspan='2'>Task</th>"
        "<th rowspan='2'>Model</th><th rowspan='2'>Status</th>"
    )
    groups = (
        "First batch (s)",
        "Mean epoch (s)",
        "Peak allocated CUDA (GiB)",
        "LLOC (published Table 2)",
        "LLOC (current source)",
    )
    for label in groups:
        heading += f"<th colspan='3'>{label}</th>"
    heading += "<th rowspan='2'>Metric / split</th><th colspan='3'>Task result</th>"
    heading += "</tr><tr>" + "<th>w/o</th><th>w/</th><th>Δ</th>" * (len(groups) + 1) + "</tr>"
    body, detail_rows = [], []
    datasets = {
        "widar3": ("Widar3.0", "Gesture"),
        "widargait": ("WiFi Gait", "Gait"),
        "mmfi": ("MM-Fi", "HAR"),
        "xrf55": ("XRF55", "HAR"),
        "octonet": ("OctoNet", "HAR"),
        "hupr": ("HuPR", "Pose"),
    }
    models = {"stfnet": "STFNet", "rfnet": "RFNet", "units": "UniTS", "resnet18": "ResNet18"}
    for key, protocol in protocols.items():
        row, item = rows[key], receipts[key]
        left, right = [row["arms"].get(arm, {}) for arm in arms]
        published_lloc = protocol["paper"]
        row["lloc"] = {
            "published": {
                "without_octosense": published_lloc["lloc_wo"],
                "with_octosense": published_lloc["lloc_w"],
                "source": "Table 2",
            },
            "current_source": item.get("lloc"),
        }
        dataset, task = datasets[protocol["dataset"]]
        cells = "".join(
            text_cell(x) for x in (dataset, task, models[key.rsplit("_", 1)[1]], row["status"])
        )
        for field in ("first_batch_sec", "mean_epoch_sec", "peak_memory_gb"):
            cells += group(left.get(field), right.get(field), valid=row["valid_pair"])
        cells += group(
            published_lloc["lloc_wo"], published_lloc["lloc_w"], integer=True
        )
        current = row["lloc"]["current_source"] or {}
        counts = current if current.get("status") == "measured" else {}
        cells += group(counts.get("repro_wo"), counts.get("repro_w"), integer=True)
        metric = protocol["primary_metric"]
        scale = 100 if metric == "accuracy" else 1
        values = [p.get("primary_metric_value") for p in (left, right)]
        values = [None if v is None else v * scale for v in values]
        unit = "Accuracy (%)" if metric == "accuracy" else "MPJPE"
        cells += text_cell(f"{unit} · {protocol['primary_metric_split']}")
        cells += group(*values, valid=row["valid_pair"])
        body.append("<tr>" + cells + "</tr>")
        for arm, payload in row["arms"].items():
            provenance = row["provenance"][arm]
            qualification = (
                f"{provenance['execution_mode']} · source run {provenance['source_run_id']} · "
                f"{payload.get('termination_reason', 'epoch_budget')}"
            )
            detail_rows.append(
                "<tr>"
                + "".join(
                    text_cell(x)
                    for x in (
                        key,
                        arm,
                        f"{payload['actual_epochs_completed']}/{protocol['epochs']}",
                        payload["batch_size"],
                        payload.get("hardware", {}).get("gpu_name", "Unrecorded"),
                        json.dumps(payload["sample_counts"]),
                        f"{payload.get('metrics', {}).get(protocol['primary_metric_split'] + '_count', 'Unrecorded')} "
                        + ("joints" if metric == "mpjpe" else "samples")
                        + f" evaluated / {payload['sample_counts'].get(protocol['primary_metric_split'], 'Unrecorded')} "
                        + ("frames" if metric == "mpjpe" else "samples")
                        + f" in {protocol['primary_metric_split']}",
                        qualification,
                    )
                )
                + "</tr>"
            )
        if row["details"]:
            detail_rows.append(
                "<tr>" + text_cell(key) + f"<td colspan='7'>{html.escape(row['details'])}</td></tr>"
            )
    complete = sum(row["status"] in {"Completed", "Completed · mixed reuse", "Reused · verified"} for row in rows.values())
    verified = sum(row["valid_pair"] for row in rows.values())
    budget = run_config["epochs"] or "per-protocol"
    style = (
        "<style>.ae-table2 table{border-collapse:collapse;font-size:13px}"
        ".ae-table2 td,.ae-table2 th{padding:6px 9px;border:1px solid #ddd;text-align:right}"
        ".ae-table2 td:first-child{text-align:left}</style>"
    )
    output = style + "<section class='ae-table2'><h2>Table 2 — Results from this run</h2>"
    output += (
        f"<p>{verified}/{len(protocols)} pairs verified · {complete}/{len(protocols)} finalized · "
        f"Epoch budget {budget} · Δ = w/ − w/o</p>"
    )
    output += "<p>" + html.escape(identity_label) + ": <code>" + html.escape(identity) + "</code></p>"
    output += (
        "<p>Candidate SHA-256: <code>"
        + html.escape(candidate)
        + "</code>. Recorded inputs, settings, and execution sources are shown below. "
        "Reused rows are explicitly marked.</p>"
    )
    output += "<div style='overflow:auto'><table>" + heading + "".join(body) + "</table></div>"
    output += (
        "<details><summary>Run settings and receipt checks</summary>"
        "<table><tr><th>Pair</th><th>Arm</th>"
        "<th>Actual / protocol epochs</th><th>Batch</th><th>GPU</th>"
        "<th>Samples</th><th>Evaluation count</th><th>Qualification</th></tr>"
        + "".join(detail_rows) + "</table></details>"
    )
    if any(key.startswith("hupr_") for key in protocols):
        output += (
            "<p><strong>HuPR inputs and timing.</strong> The standalone HuPR notebook uses precomputed radar maps. "
            "Both arms prepare their inputs before epoch timing. The original Table 2 runs "
            "generated maps from raw ADC during loading. Run <code>Run_All.ipynb</code> "
            "or <code>Table_2_and_Figure_9.ipynb</code> on Linux "
            "for that timing comparison.</p>"
        )
    output += (
        "<p>Current LLOC counts the training scripts in <code>pairs/</code>, including the "
        "HuPR baseline preparation file. Published LLOC comes from camera-ready Table 2. "
        "See the <a href='https://github.com/aiot-lab/OctoSense/blob/sensys27-ae-v1/"
        "release/artifact-evaluation/colab/README.md#hupr-and-lloc'>counting command and "
        "changes to the training scripts</a>.</p>"
        "<p>Timing, memory, and task results come from verified arm receipts. "
        "Accuracy differences use percentage points. MPJPE uses protocol coordinate units. "
        "Missing measurements are shown as —.</p>"
    )
    output += "</section>"
    return output
