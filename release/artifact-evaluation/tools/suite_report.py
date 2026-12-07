"""Render the current batch's measured results, including verified reuse."""

import hashlib
import html
import json
import math
from pathlib import Path

from table2_report import render_table2_report


def _table(headers, rows):
    def cells(tag, values):
        return "".join(f"<{tag}>{html.escape(str(value))}</{tag}>" for value in values)

    return (
        "<table><thead><tr>"
        + cells("th", headers)
        + "</tr></thead><tbody>"
        + "".join("<tr>" + cells("td", row) + "</tr>" for row in rows)
        + "</tbody></table>"
    )


def _receipt(results, path, digest, entry, candidate):
    path = Path(path).resolve()
    if not path.is_relative_to(results.resolve()) or not digest:
        raise ValueError("Report path or checksum is missing or outside the results directory")
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != digest:
        raise ValueError("Report checksum changed")
    payload = json.loads(content)
    if payload.get("run_id") != entry["run_id"] or payload.get("candidate_sha256") != candidate:
        raise ValueError("Report belongs to another run or candidate")
    return payload


def render_suite_report(
    repo, results, candidate, selected_datasets, run_config, paired=True, *, batch_id, expected_features=None
):
    """Return HTML and a machine-readable summary; reject unbound report data."""
    results = Path(results).resolve()
    if not batch_id or Path(batch_id).name != batch_id or batch_id in {".", ".."}:
        raise ValueError("Invalid batch ID")
    path = results / "batches" / batch_id / "batch_run_status.json"
    if not path.resolve().is_relative_to(results):
        raise ValueError("Batch index escapes results directory")
    snapshot = path.read_bytes()
    status = json.loads(snapshot)
    if (
        status.get("batch_id") != batch_id
        or status.get("candidate_sha256") != candidate
        or status.get("run_config") != run_config
    ):
        raise ValueError("Batch identity or configuration changed")
    table2_html, table2_rows = render_table2_report(
        repo, results, candidate, selected_datasets, run_config, paired, batch_id=batch_id
    )
    report = {"batch_id": batch_id, "candidate_sha256": candidate, "sections": {}, "errors": []}
    previews, semantic, rfcrate, wifi = [], "", "", ""
    selected = set(status["selected_datasets"])
    for feature, requested in (expected_features or {}).items():
        if requested != (feature in selected):
            report["errors"].append(f"{feature}: batch selection differs from the requested scope")
    rfcrate_selected = "operanet" in selected and run_config.get("run_mode") != "dataset_access"
    seen = set()
    for entry in status["runs"]:
        ds = entry["dataset_id"]
        if ds not in selected:
            continue
        if ds in seen:
            raise ValueError("Duplicate batch dataset")
        seen.add(ds)
        item = {
            "status": entry["status"],
            "execution_mode": entry.get("execution_mode"),
            "data": {},
        }
        report["sections"][ds] = item
        try:
            if (
                entry.get("batch_id") != batch_id
                or entry.get("batch_started_at") != status["started_at"]
                or entry.get("run_config") != run_config
                or entry.get("execution_mode") not in {"fresh", "reused"}
            ):
                raise ValueError("Entry has no verified execution marker for this batch")
            run_id = entry.get("run_id")
            if (
                not isinstance(run_id, str)
                or Path(run_id).name != run_id
                or run_id in {".", "..", ""}
            ):
                raise ValueError("Invalid dataset run ID")
            label = f"{ds} · {entry['execution_mode']} · run {entry['run_id']}"
            if entry.get("dataset_access"):
                payload = _receipt(
                    results,
                    results / ds / "runs" / entry["run_id"] / f"{ds}_dataset_access.json",
                    entry.get("dataset_access_sha256"),
                    entry,
                    candidate,
                )
                if payload.get("dataset_id") != ds or payload.get("status") != "passed":
                    raise ValueError("Dataset preview identity or status differs")
                rows = payload["preview_rows"]
                if len(rows) != payload["preview_count"] or len(rows) != min(
                    10, payload["sample_count"]
                ):
                    raise ValueError("Dataset preview count differs")
                item["data"]["table1"] = payload
                previews.append(
                    "<details><summary>"
                    + html.escape(label)
                    + "</summary><p>"
                    + html.escape(f"{payload['sample_count']:,} samples · seed {payload['seed']}")
                    + "</p>"
                    + _table(
                        ["Sample ID", "Metadata"],
                        [(r["sample_id"], " · ".join(
                            f"{key}={r[key]}" for key in ("label_name", "label", "subject_id",
                                "room_id", "rx_id", "split", "task", "modality") if r.get(key) is not None
                        )) for r in rows],
                    )
                    + "</details>"
                )
            elif ds not in {"semantic_error_detection", "wifi_swap"}:
                raise ValueError("Selected dataset has no verified preview")
            if ds in {"semantic_error_detection", "wifi_swap"} or (ds == "operanet" and rfcrate_selected):
                names = {
                    "semantic_error_detection": "semantic_error_audit.json",
                    "wifi_swap": "wifi_swap_summary.json",
                }
                expected_path = (
                    results / ds / "rfcrate_uwb2" / run_id / "summary.json"
                    if ds == "operanet"
                    else results / ds / "runs" / run_id / names[ds]
                )
                if Path(entry.get("summary_file") or "").resolve() != expected_path.resolve():
                    raise ValueError("Summary path differs from experiment run")
                payload = _receipt(
                    results,
                    entry.get("summary_file") or "",
                    entry.get("summary_sha256"),
                    entry,
                    candidate,
                )
                item["data"]["summary"] = payload
                provenance = "<p>" + html.escape(label) + "</p>"
                if ds == "semantic_error_detection":
                    records = payload["records"]
                    cells = {(r["scenario_id"], r["dataset"]): r for r in records}
                    expected = {
                        (f"S{i}", dataset)
                        for i in range(1, 9)
                        for dataset in ("widar3", "hupr", "widargait")
                    }
                    if (
                        len(records) != 24
                        or set(cells) != expected
                        or any(type(r["detected"]) is not bool for r in records)
                    ):
                        raise ValueError("Semantic matrix is incomplete or invalid")
                    if (
                        payload.get("caught_before_training") != sum(r["detected"] for r in records)
                        or payload.get("total_cases") != 24
                    ):
                        raise ValueError("Semantic totals differ from matrix")
                    semantic = (
                        provenance
                        + "<p>"
                        + html.escape(payload.get("data_source", ""))
                        + "</p>"
                        + _table(
                            ["Scenario", "Widar3", "HuPR", "WidarGait"],
                            [
                                (
                                    cells[(f"S{i}", "widar3")]["scenario"],
                                    *(
                                        "CAUGHT" if cells[(f"S{i}", d)]["detected"] else "MISSED"
                                        for d in ("widar3", "hupr", "widargait")
                                    ),
                                )
                                for i in range(1, 9)
                            ],
                        )
                    )
                    semantic += (
                        "<details><summary>Detection details</summary>"
                        + _table(
                            ["Scenario", "Dataset", "Detected", "Mechanism", "Diagnostic"],
                            [
                                (
                                    r["scenario_id"],
                                    r["dataset"],
                                    r["detected"],
                                    r["mechanism"],
                                    r["diagnostic"],
                                )
                                for r in records
                            ],
                        )
                        + "</details>"
                    )
                    if not all(r["detected"] for r in records):
                        raise ValueError("Semantic checks contain missed cases")
                elif ds == "operanet":
                    if payload.get("status") != "completed" or set(payload["arms"]) != {
                        "octosense",
                        "official",
                    }:
                        raise ValueError("RF-CRATE comparison is incomplete")
                    if not all(
                        payload.get(key) is True
                        for key in (
                            "labels_match",
                            "predictions_match",
                            "evaluated_sample_counts_match",
                            "test_split_counts_match",
                        )
                    ):
                        raise ValueError("RF-CRATE matching checks failed")
                    counts = []
                    for arm in payload["arms"].values():
                        count, total = arm["evaluated_sample_count"], arm["test_split_count"]
                        accuracy = arm["sample_accuracy_evaluated_subset"]
                        if (
                            type(count) is not int
                            or type(total) is not int
                            or not 0 < count <= total
                        ):
                            raise ValueError("Invalid RF-CRATE sample counts")
                        if (
                            isinstance(accuracy, bool)
                            or not math.isfinite(accuracy)
                            or not 0 <= accuracy <= 1
                        ):
                            raise ValueError("Invalid RF-CRATE accuracy")
                        counts.append((count, total))
                    if counts[0] != counts[1]:
                        raise ValueError("RF-CRATE sample counts differ")
                    rfcrate = provenance + _table(
                        ["Preparation", "Accuracy", "Evaluated samples", "Test split"],
                        [
                            (
                                name,
                                f"{arm['sample_accuracy_evaluated_subset']:.2%}",
                                arm["evaluated_sample_count"],
                                arm["test_split_count"],
                            )
                            for name, arm in payload["arms"].items()
                        ],
                    )
                else:
                    if payload.get("status") != "completed" or len(payload["combinations"]) != 3:
                        raise ValueError("Wi-Fi switching comparison is incomplete")
                    from wifi_swap_demo import validate_summary

                    if not validate_summary(
                        payload, candidate, entry["run_id"], run_config.get("epochs")
                    ):
                        raise ValueError("Wi-Fi switching validation failed")
                    wifi = provenance + _table(
                        ["Dataset", "Model", "Train samples", "Evaluation split", "Evaluation samples", "Accuracy", "Epochs", "Execution", "Source run"],
                        [
                            (
                                r["dataset_id"],
                                r["model_id"],
                                r["split_counts"]["train"],
                                r["evaluation_split"],
                                r["evaluation_samples"],
                                f"{r['evaluation_accuracy']:.2%}",
                                r["epochs"],
                                "reused" if entry["execution_mode"] == "reused" else r["execution_mode"],
                                r["source_run_id"],
                            )
                            for r in payload["combinations"]
                        ],
                    )
            if entry["status"] != "passed":
                raise ValueError(str(entry.get("error") or entry["status"]))
        except (ValueError, KeyError, TypeError, OSError) as exc:
            item["status"] = "report_error"
            item["error"] = str(exc)
            report["errors"].append(f"{ds}: {exc}")
    for ds in sorted(selected - seen):
        report["errors"].append(f"{ds}: selected experiment has no batch entry")
    for key, row in table2_rows.items():
        if row.get("status") not in {"Not selected", "Table 2 disabled"} and not row.get(
            "valid_pair"
        ):
            report["errors"].append(f"Table 2 {key}: {row.get('status')}")
    report["table2"] = table2_rows
    report["status"] = "failed" if report["errors"] else "completed"
    style = """<style>
.ae-suite {font: 14px/1.45 system-ui, sans-serif; overflow-x:auto}
.ae-suite h3 {margin-top:1.5em}
.ae-suite table {border-collapse:collapse}
.ae-suite td,.ae-suite th {padding:.28em .6em; text-align:left; vertical-align:top; border-bottom:1px solid #8886}
.ae-suite summary {cursor:pointer; padding:.25em 0}
</style>"""
    output = style + '<section class="ae-suite"><h2>Results from this run</h2>' + _table(
        ["Experiment", "Status", "Execution"],
        [(ds, item["status"], item["execution_mode"]) for ds, item in report["sections"].items()],
    )
    output += "<h3>Table 1 — Dataset access</h3>" + (
        "".join(previews) or "<p>No verified dataset previews.</p>"
    )
    output += "<h3>Fig. 10 — Semantic checks</h3>" + (semantic or "<p>Not run or unavailable.</p>")
    output += (
        table2_html
        + "<h3>RF-CRATE — OPERAnet UWB2</h3>"
        + (rfcrate or "<p>Not run or unavailable.</p>")
    )
    output += "<h3>Wi-Fi dataset and model switching</h3>" + (
        wifi or "<p>Not run or unavailable.</p>"
    )
    if report["errors"]:
        output += _table(["Report errors"], [(error,) for error in report["errors"]])
    if path.read_bytes() != snapshot:
        raise ValueError("Batch index changed while rendering")
    if paired:
        (results / f"table2_{batch_id}.html").write_text(table2_html, encoding="utf-8")
    return output + "</section>", report
