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
from rfcrate_colab_env import ensure_framework_python, ensure_reference_python
from rfcrate_colab_inputs import PICKLE_NAME, fetch_official, prepare_data


def prepare(repo, archive, work, results):
    """Prepare the author's UWB2 data once for both notebook cells."""
    repo, archive, work, results = (
        Path(value).expanduser().resolve() for value in (repo, archive, work, results)
    )
    if not archive.is_file():
        raise FileNotFoundError(archive)
    run_id = os.environ.get("OCTOSENSE_RUN_ID") or datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("The run ID must be a single directory name")

    candidate, wheel = identify_candidate(repo)
    receipt = archive_receipt_payload(archive)
    # Reuse a finished arm only for this checkout, dataset and run.
    archive_key = hashlib.sha256(json.dumps(receipt, sort_keys=True).encode()).hexdigest()
    run_work = work / run_id / candidate / archive_key
    if shutil.which("zstd") is None:
        subprocess.run(["apt-get", "update", "-qq"], check=True)
        subprocess.run(["apt-get", "install", "-y", "-qq", "zstd"], check=True)
    official = fetch_official(repo / "artifacts/external_code_cache/rfcrate-uwb2-colab")
    reference = ensure_reference_python(work / "environments", official)
    framework = ensure_framework_python(work / "environments", repo, wheel)
    prepare_data(archive, official, run_work / "data", reference)
    return {
        "repo": repo,
        "official": official,
        "data": run_work / "data",
        "output": run_work / "output",
        "results": results / run_id,
        "reference_python": reference,
        "framework_python": framework,
        "wheel": wheel,
        "run_id": run_id,
        "dataset_id": "operanet",
        "candidate_sha256": candidate,
        "extract_receipt": receipt,
    }


def _train(state, lane, export=None):
    output = state["output"] / ("uwb2-" + lane)
    metrics = output / "completed_metrics.json"
    if metrics.is_file() and json.loads(metrics.read_text())["status"] == "completed":
        print(f"Reusing completed RF-CRATE {lane} run.")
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
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    subprocess.run(command, check=True, env=env)


def with_octosense(state):
    """Export named OctoSense inputs and train on them with the author's model."""
    output = state["output"]
    export = output / "uwb2-export"
    if not export.exists():
        output.mkdir(parents=True, exist_ok=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
        env.pop("PYTHONPATH", None)
        if state["wheel"] is None:
            env["PYTHONPATH"] = str(state["repo"] / "src")
        source = state["data"] / PICKLE_NAME
        with tempfile.TemporaryDirectory(dir=output) as temporary:
            staged = Path(temporary) / "export"
            subprocess.run(
                [
                    str(state["framework_python"]),
                    "-c",
                    "import sys\n"
                    "from octosense.datasets.builtin.operanet.rfcrate_reproduction import export\n"
                    "export(sys.argv[1], sys.argv[2], system=2, allow_unsafe_pickle=True)",
                    str(source),
                    str(staged),
                ],
                cwd=output,
                env=env,
                check=True,
            )
            staged.rename(export)
    _train(state, "octosense", export)


def without_octosense(state):
    """Train with the author's original UWB2 input pipeline."""
    metrics = state["output"] / "uwb2-octosense/completed_metrics.json"
    if not metrics.is_file() or json.loads(metrics.read_text())["status"] != "completed":
        raise RuntimeError("Run the With OctoSense cell first.")
    _train(state, "official")


def summarize(state):
    """Compare the two recordings and save their evidence in personal Drive."""
    results = state["results"]
    arms = {}
    for lane in ("octosense", "official"):
        root = state["output"] / ("uwb2-" + lane)
        metrics = json.loads((root / "completed_metrics.json").read_text())
        if metrics["status"] != "completed":
            raise ValueError(f"Incomplete RF-CRATE run: {lane}")
        recording = (root / metrics["recording"]).resolve()
        relative = recording.relative_to(root.resolve())
        target = results / root.name
        for source in [*root.glob("*.json"), recording]:
            dest = target / source.relative_to(root)
            dest.parent.mkdir(parents=True, exist_ok=True)
            pending = dest.with_name(dest.name + ".tmp")
            shutil.copyfile(source, pending)
            if source == recording:
                with pending.open("rb") as stream:
                    if (
                        hashlib.file_digest(stream, "sha256").hexdigest()
                        != metrics["recording_sha256"]
                    ):
                        pending.unlink()
                        raise ValueError(f"The RF-CRATE recording changed after training: {lane}")
            pending.replace(dest)
        arms[lane] = dict(metrics, recording=str(target / relative))

    first, second = arms["octosense"], arms["official"]
    checks = {
        "labels_match": first["labels"] == second["labels"],
        "predictions_match": first["predictions"] == second["predictions"],
        "evaluated_sample_counts_match": first["evaluated_sample_count"]
        == second["evaluated_sample_count"],
        "test_split_counts_match": first["test_split_count"] == second["test_split_count"],
    }
    summary = {
        key: state[key] for key in ("run_id", "dataset_id", "candidate_sha256", "extract_receipt")
    }
    summary.update(
        experiment="RF-CRATE OPERAnet UWB2 reproduction",
        status="completed" if all(checks.values()) else "mismatch",
        arms=arms,
        **checks,
    )
    path = results / "summary.json"
    pending = path.with_suffix(".json.tmp")
    pending.write_text(json.dumps(summary, indent=2) + "\n")
    pending.replace(path)
    for lane, title in (("octosense", "With OctoSense"), ("official", "Without OctoSense")):
        arm = arms[lane]
        print(
            f"{title}: accuracy {arm['sample_accuracy_evaluated_subset']:.2%} "
            f"on {arm['evaluated_sample_count']} evaluated samples."
        )
    print(f"Saved comparison: {path}")
    if summary["status"] != "completed":
        raise ValueError(f"RF-CRATE results differ. Inspect {path}")
    return summary
