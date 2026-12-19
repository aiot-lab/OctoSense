"""Run the two OPERAnet UWB2 notebook routes against the same RF-CRATE trainer."""

import hashlib
import json
import os
import shutil
import subprocess
import tempfile
from datetime import UTC, datetime
from pathlib import Path

from candidate_runtime import archive_receipt_payload, identify_candidate
from colab_events import emit, ensure_zstd, run_logged, run_setup_logged
from rfcrate_colab import author_config
from rfcrate_colab_env import ensure_framework_python, ensure_reference_python
from rfcrate_colab_inputs import PICKLE_NAME, fetch_official, prepare_data


def prepare(repo, archive, work, results, *, local_runs=None):
    """Prepare the author's UWB2 data once for both notebook cells."""
    repo, archive, work, results = (
        Path(value).expanduser().resolve() for value in (repo, archive, work, results)
    )
    if not archive.is_file():
        raise FileNotFoundError(archive)
    run_id = os.environ.get("OCTOSENSE_RUN_ID") or datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("The run ID must be a single directory name")

    requested = os.environ.get("OCTOSENSE_COLAB_EPOCHS", "").strip()
    requested_epochs = int(requested) if requested else None
    candidate, wheel = identify_candidate(repo)
    receipt = archive_receipt_payload(archive)
    results = results / run_id
    ensure_zstd(results / "diagnostics" / "zstd.log")
    emit("phase", "Preparing OPERAnet UWB2 reference environment")
    official = fetch_official(repo / "artifacts/external_code_cache/rfcrate-uwb2-colab")
    contents, budget = author_config(official, requested_epochs)
    config_sha = hashlib.sha256(contents).hexdigest()
    archive_key = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    run_work = Path(local_runs or work) / run_id / candidate / archive_key
    setup_log = results / "diagnostics" / "environment.log"
    reference = ensure_reference_python(work / "environments", official, log_path=setup_log)
    framework = ensure_framework_python(work / "environments", repo, wheel, log_path=setup_log)
    emit("line", f"OPERAnet reference environment ready · log: {setup_log}")
    emit("phase", "Preparing OPERAnet UWB2 capture windows")
    preparation_log = results / "diagnostics" / "preparation.log"
    prepare_data(archive, official, run_work / "data", reference, log_path=preparation_log)
    emit("line", f"OPERAnet UWB2 capture windows ready · log: {preparation_log}" if preparation_log.is_file()
         else "Reusing prepared OPERAnet UWB2 capture windows")
    return {
        "repo": repo,
        "official": official,
        "data": run_work / "data",
        "output": run_work / "output" / config_sha,
        "results": results,
        "reference_python": reference,
        "framework_python": framework,
        "wheel": wheel,
        "run_id": run_id,
        "dataset_id": "operanet",
        "candidate_sha256": candidate,
        "extract_receipt": receipt,
        "requested_epochs": requested_epochs,
        "epochs": budget,
        "epoch_config_sha256": config_sha,
    }


def _completed_arm(state, lane):
    path = state["output"] / ("uwb2-" + lane) / "completed_metrics.json"
    if not path.is_file():
        return None
    metrics = json.loads(path.read_text())
    expected = ("requested_epochs", "epochs", "epoch_config_sha256")
    if metrics["status"] == "completed" and all(metrics.get(key) == state[key] for key in expected):
        return metrics
    return None


def _verify_recording(path, metrics, lane):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != metrics["recording_sha256"]:
            raise ValueError(f"The RF-CRATE recording changed after training: {lane}")


def _persist_arm(state, lane, metrics):
    root = (state["output"] / ("uwb2-" + lane)).resolve()
    recording = (root / metrics["recording"]).resolve()
    if not recording.is_relative_to(root):
        raise ValueError(f"RF-CRATE recording must be inside its run directory: {lane}")
    target = state["results"] / root.name
    for source in [*root.glob("*.json"), *root.glob("Configurations/*.yaml"), recording]:
        dest = target / source.relative_to(root)
        dest.parent.mkdir(parents=True, exist_ok=True)
        pending = dest.with_name(dest.name + ".tmp")
        shutil.copyfile(source, pending)
        try:
            if source == recording:
                _verify_recording(pending, metrics, lane)
            pending.replace(dest)
        finally:
            pending.unlink(missing_ok=True)


def _train(state, lane, export=None):
    output = state["output"] / ("uwb2-" + lane)
    if metrics := _completed_arm(state, lane):
        _persist_arm(state, lane, metrics)
        emit("line", f"Reusing completed RF-CRATE {lane} run.")
        return
    if output.exists():
        # Preserve the author's partial logs when retrying an interrupted cell.
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
        output.rename(output.with_name(f"{output.name}.incomplete-{stamp}"))
    command = [
        str(state["reference_python"]),
        str(state["repo"] / "release/artifact-evaluation/tools/rfcrate_colab.py"),
        "--official-root",
        str(state["official"]),
        "--data-root",
        str(state["data"]),
        "--output",
        str(output),
    ]
    if export is not None:
        command.extend(["--export", str(export)])
    if state["requested_epochs"] is not None:
        command.extend(["--epochs", str(state["requested_epochs"])])
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    if state["requested_epochs"] is None:
        # The author's complex QR initialization depends on MKL's thread count.
        # Match the recorded run in the trainer only. Let idle threads sleep on small VMs.
        env.update(MKL_NUM_THREADS="48", OMP_WAIT_POLICY="PASSIVE", GOMP_SPINCOUNT="0")
    arm = "With OctoSense" if lane == "octosense" else "Without OctoSense"
    emit("phase", f"OPERAnet · {arm} · preparing RF-CRATE training")
    local_log = output.with_name(output.name + ".log")
    saved_log = state["results"] / output.name / "training.log"
    try:
        run_logged(command, env=env, log_path=local_log)
    finally:
        if local_log.is_file():
            saved_log.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(local_log, saved_log)
            emit("line", f"{arm} log: {saved_log}")
    metrics = _completed_arm(state, lane)
    if metrics is None:
        raise ValueError(f"The RF-CRATE arm did not complete with the planned settings: {lane}")
    _persist_arm(state, lane, metrics)


def with_octosense(state):
    """Export named OctoSense inputs and train on them with the author's model."""
    output = state["output"]
    export = output / "uwb2-export"
    if not export.exists():
        emit("phase", "Preparing OctoSense UWB2 tensors")
        output.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        env.pop("PYTHONPATH", None)
        if state["wheel"] is None:
            env["PYTHONPATH"] = str(state["repo"] / "src")
        source = state["data"] / PICKLE_NAME
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            staged = Path(temporary) / "export"
            run_setup_logged(
                [
                    str(state["framework_python"]),
                    "-c",
                    "import sys\n"
                    "from octosense.datasets.builtin.operanet.rfcrate_reproduction import export\n"
                    "export(sys.argv[1], sys.argv[2], system=2, allow_unsafe_pickle=True)",
                    str(source),
                    str(staged),
                ],
                log_path=state["results"] / "diagnostics" / "export.log",
                runner=subprocess.run,
                cwd=output,
                env=env,
                check=True,
            )
            staged.rename(export)
            emit("line", f"OctoSense UWB2 tensors ready · log: {state['results'] / 'diagnostics/export.log'}")
    _train(state, "octosense", export)


def without_octosense(state):
    """Train with the author's original UWB2 input pipeline."""
    if _completed_arm(state, "octosense") is None:
        raise RuntimeError("Run the With OctoSense cell first.")
    _train(state, "official")


def summarize(state):
    """Compare the two recordings and save the comparison in the results directory."""
    results = state["results"]
    emit("phase", "Saving the OPERAnet UWB2 comparison")
    arms = {}
    for lane in ("octosense", "official"):
        metrics = _completed_arm(state, lane)
        if metrics is None:
            raise ValueError(f"Incomplete RF-CRATE run: {lane}")
        root = state["output"] / ("uwb2-" + lane)
        recording = (root / metrics["recording"]).resolve()
        relative = recording.relative_to(root.resolve())
        target = results / root.name / relative
        _verify_recording(recording, metrics, lane)
        _verify_recording(target, metrics, lane)
        arms[lane] = dict(metrics, recording=str(target))

    first, second = arms["octosense"], arms["official"]
    checks = {
        "labels_match": first["labels"] == second["labels"],
        "predictions_match": first["predictions"] == second["predictions"],
        "evaluated_sample_counts_match": first["evaluated_sample_count"]
        == second["evaluated_sample_count"],
        "test_split_counts_match": first["test_split_count"] == second["test_split_count"],
        "completed_epochs_match": first["actual_epochs_completed"]
        == second["actual_epochs_completed"],
    }
    summary = {
        key: state[key]
        for key in (
            "run_id",
            "dataset_id",
            "candidate_sha256",
            "extract_receipt",
            "requested_epochs",
            "epochs",
            "epoch_config_sha256",
        )
    }
    summary.update(
        experiment="RF-CRATE OPERAnet UWB2 reproduction",
        status="completed" if all(checks.values()) else "mismatch",
        dataset_metadata=first["dataset_metadata"],
        arms=arms,
        **checks,
    )
    path = results / "summary.json"
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(summary, indent=2) + "\n")
    pending.replace(path)
    for lane, title in (("octosense", "With OctoSense"), ("official", "Without OctoSense")):
        arm = arms[lane]
        emit(
            "line",
            f"{title}: accuracy {arm['sample_accuracy_evaluated_subset']:.2%} "
            f"on {arm['evaluated_sample_count']} evaluated / {arm['test_split_count']} test split samples "
            f"· checkpoint {arm.get('checkpoint_semantics', 'unrecorded')}",
        )
    emit("line", f"Saved comparison: {path}")
    if summary["status"] != "completed":
        raise ValueError(f"RF-CRATE results differ. Inspect {path}")
    return summary
