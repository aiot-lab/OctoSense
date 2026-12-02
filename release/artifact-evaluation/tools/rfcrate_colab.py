"""Run the pinned RF-CRATE UWB2 trainer in its reference Python environment."""

import argparse
import hashlib
import json
import os
import pickle
import runpy
import shutil
import sys
from pathlib import Path

from rfcrate_colab_inputs import COMMIT, PICKLE_NAME

CONFIG_NAME = "OPERAnet_UWB2_rfcrate_wide_tiny"


class ExportedInputs:
    """Expose the OctoSense export through the author's dataset interface."""

    def __init__(self, root, config):
        import numpy as np

        self.manifest = json.loads((root / "manifest.json").read_text())
        if (
            self.manifest["official_commit"] != COMMIT
            or self.manifest["system"] != config["uwb_system_index"]
            or self.manifest["input_axes"] != ["sample", "channel", "time", "cir_tap"]
            or config["format"] != "complex"
            or config["uwb_data_type"] != "CIR"
        ):
            raise ValueError("The export does not match the pinned UWB2 complex CIR configuration")

        self.rows = self.manifest["rows"]
        self.inputs = np.load(root / "inputs.npy", mmap_mode="r", allow_pickle=False)
        if (
            self.inputs.shape != (len(self.rows), 1, config["time_length"], 50)
            or self.inputs.dtype != np.complex64
        ):
            raise ValueError("The exported UWB2 inputs have an unexpected shape or dtype")

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        import torch

        row = self.rows[index]
        return (
            torch.tensor(self.inputs[index, 0], dtype=torch.complex64),
            torch.tensor(row["label"], dtype=torch.long),
            torch.tensor(row["person_id"], dtype=torch.long),
            torch.tensor(row["room_no"], dtype=torch.long),
        )


def _run_author_main(official, export_root):
    entry = official / "main.py"
    sys.argv = [str(entry), "--config_file", CONFIG_NAME, "--cuda_index", "0", "--mode", "0"]
    sys.path.insert(0, str(official))
    sys.dont_write_bytecode = True

    if export_root is None:
        return runpy.run_path(str(entry), run_name="__main__"), None

    import Datasets
    import func_utils
    import torch

    official_dataset = Datasets.OPERAnet_UWB_Dataset
    official_split = torch.utils.data.random_split
    parity = None

    def use_export(config):
        nonlocal parity
        if parity is not None:
            raise RuntimeError("The author trainer requested the UWB2 dataset more than once")
        exported = ExportedInputs(export_root, config)
        original = official_dataset(config)
        if len(exported) != len(original):
            raise ValueError("The OctoSense and original UWB2 datasets have different sizes")
        fields = ("CIR", "label", "person", "room")
        for index in range(len(original)):
            reference, candidate = original[index], exported[index]
            if len(reference) != len(fields):
                raise ValueError("The author UWB2 dataset item has unexpected fields")
            for position, field in enumerate(fields):
                if not torch.equal(reference[position], candidate[position]):
                    raise ValueError(f"UWB2 input mismatch at sample {index} ({field})")
        parity = {"samples": len(original), "full_input_exact": True}
        return exported

    def compare_split(dataset, *args, **kwargs):
        subsets = official_split(dataset, *args, **kwargs)
        if isinstance(dataset, ExportedInputs):
            names = ("train", "val", "test")
            if len(subsets) != len(names):
                raise ValueError("The author trainer did not produce three UWB2 splits")
            for index, name in enumerate(names):
                if list(subsets[index].indices) != dataset.manifest["splits"][name]:
                    raise ValueError("UWB2 split mismatch: " + name)
            parity["split_exact"] = True
        return subsets

    # main.py imports from Datasets and then func_utils, which re-exports this name.
    Datasets.OPERAnet_UWB_Dataset = use_export
    func_utils.OPERAnet_UWB_Dataset = use_export
    torch.utils.data.random_split = compare_split
    completed = runpy.run_path(str(entry), run_name="__main__")
    if completed.get("dataset_get") is not use_export or not (parity and parity.get("split_exact")):
        raise RuntimeError("The author trainer did not use and split the verified OctoSense inputs")
    return completed, parity


def _completed_metrics(completed, output):
    import numpy as np

    recording = (output / completed["test_result_save_path"]).resolve()
    relative_recording = recording.relative_to(output)
    if not recording.is_file():
        raise RuntimeError("The author trainer did not save its test recording")
    # This file comes from the pinned trainer just executed in this run directory.
    recording_bytes = recording.read_bytes()
    recordings = pickle.loads(recording_bytes)
    metrics = np.asarray(recordings["metrics"], dtype=float)
    labels = np.concatenate(recordings["labels"]).reshape(-1)
    predictions = np.concatenate(recordings["predicts"])
    predicted_labels = predictions.argmax(axis=1) if predictions.ndim > 1 else predictions
    predicted_labels = predicted_labels.reshape(-1)
    evaluated = len(labels)
    test_split_count = len(completed["test_set"])
    if not 0 < evaluated <= test_split_count or evaluated != len(predicted_labels):
        raise ValueError("The author test recording has inconsistent evaluation counts")

    config = completed["config"]
    # In the pinned trainer LambdaLR starts at zero and steps once per training epoch.
    epochs = int(completed["scheduler"].last_epoch)
    if not 0 < epochs <= config["num_epochs"]:
        raise ValueError("The author scheduler did not report a valid completed epoch count")
    best = int(completed["best_model_epoch"])
    early = epochs - 1 - best >= config["early_stop"]
    weights = completed["best_model_weights"]
    live = completed["model"].state_dict()
    alias = bool(weights) and all(
        key in live and weight.data_ptr() == live[key].data_ptr() for key, weight in weights.items()
    )
    checkpoint_semantics = "no live storage alias observed"
    if alias:
        checkpoint_semantics = (
            "Official state_dict shares live storage. The reported best epoch identifies "
            "the validation minimum."
        )
    return {
        "status": "completed",
        "mode": 0,
        "official_batch_metric_mean": float(metrics.mean()) if metrics.size else None,
        "official_batch_metric_std": float(metrics.std()) if metrics.size else None,
        "metric_std_scope": "test batches",
        "sample_accuracy_evaluated_subset": float(np.mean(predicted_labels == labels)),
        "evaluated_sample_count": evaluated,
        "test_split_count": test_split_count,
        "recording": relative_recording.as_posix(),
        "recording_sha256": hashlib.sha256(recording_bytes).hexdigest(),
        "labels": labels.tolist(),
        "predictions": predicted_labels.tolist(),
        "drop_last": bool(completed["test_loader"].drop_last),
        "actual_epochs_completed": epochs,
        "last_entered_epoch_zero_based": epochs - 1,
        "termination_reason": "early_stopping" if early else "epoch_budget",
        "official_reported_best_epoch": best,
        "best_state_dict_shares_live_storage": alias,
        "checkpoint_semantics": checkpoint_semantics,
        "ssr_requested": bool(config.get("ssr", False)),
        "ssr_lambda_requested": config.get("ssr_lambda"),
        "regularizer_runtime_enabled": completed["regularizer"] is not None,
        "regularizer_lambda_runtime": float(completed["regularizer_lambda"]),
    }


def _write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, indent=2) + "\n")
    pending.replace(path)


def run_training(official_root, data_root, output, export_root=None):
    """Train one UWB2 branch in a fresh reference process and save its evidence."""
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
    os.environ["CUDA_VISIBLE_DEVICES"] = "0"
    import torch

    if torch.cuda.is_initialized():
        raise RuntimeError("Configure RF-CRATE determinism before CUDA initialization")
    if not torch.cuda.is_available():
        raise RuntimeError("The RF-CRATE training run requires CUDA")
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    official, data, output = (Path(path).resolve() for path in (official_root, data_root, output))
    export_root = Path(export_root).resolve() if export_root is not None else None
    if not (data / PICKLE_NAME).is_file():
        raise FileNotFoundError(data / PICKLE_NAME)
    output.mkdir(parents=True, exist_ok=False)
    configs = output / "Configurations"
    configs.mkdir()
    config_file = CONFIG_NAME + ".yaml"
    shutil.copyfile(
        official / "Configurations" / "OperaNet" / "UWB2" / config_file, configs / config_file
    )
    datasets = output / "Open_Datasets"
    datasets.mkdir()
    (datasets / "OPERAnet").symlink_to(data, target_is_directory=True)

    _write_json(
        output / "run_identity.json",
        {
            "official_commit": COMMIT,
            "system": 2,
            "mode": 0,
            "lane": "octosense" if export_root is not None else "official",
            "torch": str(torch.__version__),
            "cuda": torch.version.cuda,
            "determinism": {
                "cublas_workspace_config": os.environ["CUBLAS_WORKSPACE_CONFIG"],
                "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                "cudnn_deterministic": torch.backends.cudnn.deterministic,
                "cudnn_benchmark": torch.backends.cudnn.benchmark,
            },
        },
    )
    os.chdir(output)
    completed, parity = _run_author_main(official, export_root)
    metrics = _completed_metrics(completed, output)
    if parity is not None:
        _write_json(output / "input_parity.json", {"status": "passed", **parity})
    _write_json(output / "completed_metrics.json", metrics)
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official-root", type=Path, required=True)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    run_training(args.official_root, args.data_root, args.output, args.export)


if __name__ == "__main__":
    main()
