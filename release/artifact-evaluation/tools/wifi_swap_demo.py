"""Run and verify the three real-data combinations in the batch Wi-Fi example."""

from __future__ import annotations

import gc
import hashlib
import json
import math
import os
from pathlib import Path
from uuid import uuid4

from candidate_runtime import archive_receipt_payload
from colab_storage import atomic_json
from colab_sweep import SweepRecords

COMBINATIONS = (("falldar", "resnet18"), ("falldar", "cnn1d"), ("signfi", "cnn1d"))


def train_wifi_model(octo, model, loaders, *, device, epochs, lr, checkpoint, emit):
    """Use the same training configuration in interactive and batch runs."""
    return octo.pipelines.train(
        model, loaders, device=device, epochs=int(epochs), progress=emit,
        optimizer="AdamW", lr=float(lr), weight_decay=1e-4,
        loss="cross_entropy", scheduler="warmup_cosine",
        scheduler_params={"warmup_epochs": min(2, int(epochs) // 5), "total_epochs": int(epochs)},
        early_stopping=None, checkpoint=checkpoint,
    )


def _digest(payload):
    return hashlib.sha256(json.dumps(payload, sort_keys=True, default=str).encode()).hexdigest()


def _valid_combination(row, dataset, model, candidate, epochs, seed):
    if not isinstance(row, dict):
        return False
    counts, accuracy = row.get("split_counts"), row.get("accuracy")
    if (row.get("dataset_id") != dataset or row.get("model_id") != model
            or row.get("status") != "completed" or row.get("epochs") != epochs
            or row.get("observed_epochs") != epochs or row.get("seed") != seed
            or row.get("execution_mode") not in ("fresh", "reused")
            or not row.get("source_run_id") or not isinstance(counts, dict)
            or not isinstance(accuracy, dict) or "train" not in counts or len(counts) < 2
            or any(type(n) is not int or n <= 0 for n in counts.values())
            or set(accuracy) != set(counts) - {"train"}
            or row.get("evaluation_split") not in accuracy
            or row.get("evaluation_samples") != counts.get(row.get("evaluation_split"))
            or row.get("evaluation_accuracy") != accuracy.get(row.get("evaluation_split"))):
        return False
    if any(type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1
           for value in accuracy.values()):
        return False
    if not isinstance(row.get("split_sha256"), str) or len(row["split_sha256"]) != 64:
        return False
    metrics = row.get("metrics")
    if (not isinstance(metrics, dict)
            or any(metrics.get(f"{name}_count") != counts[name]
                   or metrics.get(f"{name}_accuracy") != value for name, value in accuracy.items())):
        return False
    identity = row.get("input_identity")
    if (not isinstance(identity, dict) or identity.get("candidate_sha256") != candidate
            or identity.get("epochs") != epochs or identity.get("dataset") != dataset
            or identity.get("model") != model or identity.get("seed") != seed
            or identity.get("split_sha256") != row["split_sha256"]):
        return False
    return True


def validate_summary(payload, candidate, run_id, epochs):
    """Reject partial, mismatched, or non-finite batch results before reuse/display."""
    if not isinstance(payload, dict):
        return False
    epochs = 3 if epochs is None else epochs
    rows = payload.get("combinations")
    if (payload.get("kind") != "wifi_swap" or payload.get("status") != "completed"
            or payload.get("candidate_sha256") != candidate or payload.get("run_id") != run_id
            or payload.get("epochs") != epochs or not isinstance(rows, list) or len(rows) != 3):
        return False
    if not all(_valid_combination(row, dataset, model, candidate, epochs, payload.get("seed"))
               for row, (dataset, model) in zip(rows, COMBINATIONS)):
        return False
    return rows[0]["split_sha256"] == rows[1]["split_sha256"]


def validate_input_archives(payload, archive_root):
    """Use the same size and bounded fingerprint checks as notebook extraction."""
    if not isinstance(payload, dict) or not isinstance(payload.get("combinations"), list):
        return False
    expected = {}
    for row in payload["combinations"]:
        if not isinstance(row, dict) or not isinstance(row.get("input_identity"), dict):
            return False
        dataset = row.get("dataset_id")
        fingerprint = row["input_identity"].get("archive_fingerprint")
        if dataset not in {"falldar", "signfi"} or not isinstance(fingerprint, dict):
            return False
        if dataset in expected and expected[dataset] != fingerprint:
            return False
        expected[dataset] = fingerprint
    if set(expected) != {"falldar", "signfi"}:
        return False
    for dataset, fingerprint in expected.items():
        try:
            actual = archive_receipt_payload(Path(archive_root) / f"{dataset}.tar.zst", None)
        except OSError:
            return False
        if actual != fingerprint:
            return False
    return True


def run_demo(namespace, *, epochs=3, batch_size=32, seed=41):
    """Use the notebook's extract/load/model/transform functions for each combination."""
    import torch

    if int(epochs) < 1 or int(batch_size) < 1:
        raise ValueError("Wi-Fi demo epochs and batch size must be positive")
    emit = namespace["emit"]
    octo = namespace["octo"]
    directory = Path(namespace["DRIVE_RESULTS_DIR"])
    candidate = namespace["OCTOSENSE_CANDIDATE_SHA256"]
    run_id = os.environ.get("OCTOSENSE_RUN_ID") or uuid4().hex
    if Path(run_id).name != run_id or run_id in (".", ".."):
        raise ValueError("Invalid Wi-Fi demo run ID")
    path = directory / "runs" / run_id / "wifi_swap_summary.json"
    summary = {
        "kind": "wifi_swap", "status": "running", "run_id": run_id,
        "candidate_sha256": candidate, "epochs": int(epochs), "seed": int(seed),
        "combinations": [],
    }
    records = SweepRecords(directory / "batch_demo")
    records.run_id = run_id
    records.path = directory / "batch_demo" / "runs" / run_id / "matrix_summary.json"
    atomic_json(path, summary)
    dataset_id_previous = None
    dataset = splits = selected = sample = None
    archive_fingerprint = None
    for index, (dataset_id, model_id) in enumerate(COMBINATIONS, 1):
        model = loaders = None
        try:
            emit("phase", f"Wi-Fi switching · {index}/3 · {dataset_id} · {model_id}")
            spec = namespace["WIFI_DATASET_SPECS"][dataset_id]
            if dataset_id != dataset_id_previous:
                dataset = splits = selected = sample = None
                gc.collect()
                root = namespace["ensure_dataset_extracted"](
                    dataset_id, skip_if_extracted=True, auto_clean_others=False,
                )
                dataset, splits, selected, classes = namespace["load_wifi_dataset"](
                    dataset_id, root, run_mode="free_t4_fast", seed=int(seed),
                )
                namespace["audit_pairwise_sample_id_disjoint"](splits, context=dataset_id)
                sample, _ = selected["train"][0]
                split_rows = {
                    name: [{"sample_id": str(row["sample_id"]), "label": row.get("label")}
                           for row in view.metadata_rows()]
                    for name, view in selected.items()
                }
                split_sha256 = _digest(split_rows)
                counts = {name: len(view) for name, view in selected.items()}
                emit("phase", f"Verifying source archive · {dataset_id}")
                archive = Path(namespace["DRIVE_DATASET_ROOT"]) / spec["archive"]
                archive_fingerprint = archive_receipt_payload(archive, spec["wildcards"])
                dataset_id_previous = dataset_id
            identity = {
                "candidate_sha256": candidate, "dataset": dataset_id, "model": model_id,
                "archive_fingerprint": archive_fingerprint, "split_sha256": split_sha256,
                "epochs": int(epochs), "batch_size": int(batch_size), "seed": int(seed),
                "lr": float(namespace["LR"]), "time": int(namespace["TARGET_TIME"]),
                "freq": int(namespace["TARGET_FREQ"]), "mode": "free_t4_fast",
                "workers": int(namespace["NUM_WORKERS"]), "gpu": namespace["gpu_name"],
                "torch": str(torch.__version__), "cuda": torch.version.cuda,
            }
            reused = records.completed(identity) if os.environ.get("OCTOSENSE_WIFI_REUSE", "1") == "1" else None
            if reused is not None:
                # Each cached row is also checked against its exact input identity below.
                if (_valid_combination(reused, dataset_id, model_id, candidate, int(epochs), int(seed))
                        and reused.get("input_identity") == identity
                        and reused.get("observed_epochs") == int(epochs)
                        and reused.get("split_counts") == counts
                        and reused.get("evaluation_accuracy") == reused.get("accuracy", {}).get(reused.get("evaluation_split"))):
                    row = records.save(reused)
                    summary["combinations"].append(row)
                    atomic_json(path, summary)
                    emit("line", f"Wi-Fi switching · {dataset_id} · {model_id} · reused · "
                         f"{row['evaluation_split']} {row['evaluation_samples']:,} · accuracy {row['evaluation_accuracy']:.2%}")
                    continue
            torch.manual_seed(int(seed))
            model, _ = namespace["build_wifi_model"](
                model_id, dataset_id, sample, namespace["TARGET_TIME"],
                namespace["TARGET_FREQ"], num_classes=classes,
            )
            transform = namespace["build_invariant_wifi_transform"](
                model, dataset_id, sample, namespace["TARGET_TIME"], namespace["TARGET_FREQ"],
            )
            aligned = transform(sample)
            emit("dataset", f"Wi-Fi switching · {dataset_id} · {model_id}", rows=[
                ("Dataset", dataset_id), ("Model", model_id),
                ("Samples", " · ".join(f"{name} {count:,}" for name, count in counts.items())),
                ("Input shape", str(tuple(aligned.shape))), ("Seed", str(seed)),
            ])
            loaders = octo.dataloaders.build(
                selected, transform=transform, batch_size=int(batch_size), seed=int(seed),
                num_workers=int(namespace["NUM_WORKERS"]),
                drop_last=len(selected["train"]) >= int(batch_size),
            )
            result = train_wifi_model(
                octo, model, loaders, device=namespace["DEVICE"], epochs=epochs,
                lr=namespace["LR"], checkpoint=spec["checkpoint"], emit=emit,
            )
            metrics, timing = result["metrics"], result["timing"]
            accuracy = {name: float(metrics[f"{name}_accuracy"]) for name in counts if name != "train"}
            evaluation_split = "test" if "test" in accuracy else "val"
            durations = timing["epoch_durations_sec"]
            row = {
                "dataset_id": dataset_id, "model_id": model_id, "status": "completed",
                "source_run_id": run_id, "execution_mode": "fresh", "input_identity": identity,
                "split_counts": counts, "split_sha256": split_sha256,
                "accuracy": accuracy, "metrics": metrics, "metric": "accuracy",
                "evaluation_split": evaluation_split, "evaluation_samples": counts[evaluation_split],
                "evaluation_accuracy": accuracy[evaluation_split],
                "epochs": int(epochs), "observed_epochs": len(durations),
                "batch_size": int(batch_size), "seed": int(seed),
                "termination_reason": timing["termination_reason"],
                "mean_epoch_sec": sum(durations) / len(durations),
                "peak_memory_mb": timing["peak_memory_mb"],
                "aligned_shape": list(aligned.shape), "aligned_axes": list(aligned.axis_schema.axes),
            }
            row = records.save(row, identity)
            summary["combinations"].append(row)
            atomic_json(path, summary)
            emit("line", f"Wi-Fi switching · {dataset_id} · {model_id} · "
                 f"{row['evaluation_split']} {row['evaluation_samples']:,} · accuracy {row['evaluation_accuracy']:.2%}")
        except Exception as error:
            summary.update(status="failed", failed_combination={"dataset_id": dataset_id, "model_id": model_id},
                           error=f"{type(error).__name__}: {error}")
            atomic_json(path, summary)
            raise
        finally:
            if model is not None:
                model.cpu()
            model = loaders = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
    summary["status"] = "completed"
    if not validate_summary(summary, candidate, run_id, int(epochs)):
        summary["status"] = "failed"
        atomic_json(path, summary)
        raise RuntimeError("Wi-Fi switching produced incomplete or invalid results")
    atomic_json(path, summary)
    emit("line", f"Wi-Fi switching report saved: {path}")
    return path, summary
