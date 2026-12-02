"""Explicit RF-CRATE study binding; does not change default OPERAnet bindings.

Trusted author-prepared pickle -> source-ordered RadioTensor samples. The
sample-level study split deliberately differs from the subject-holdout default.
"""
from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset, random_split

from octosense.core.contracts.model import ModelInputContract
from octosense.transforms.ops.temporal import PrefixPadOrCrop
from octosense.transforms.core.validators import validate_aligned_sample
from octosense.datasets.views.dataset_view import DatasetView
from octosense.io.semantics.metadata import SignalMetadata
from octosense.io.semantics.schema import AxisSchema
from octosense.io.tensor import RadioTensor

COMMIT = "8713663abd8578683544c0cf9c40c61064e8f06e"
LABELS = ("noactivity", "stand", "sit", "liedown", "standfromlie", "walk", "bodyrotate")
PERSON_IDS = {name: i + 1 for i, name in enumerate(("One", "Two", "Three", "Four", "Five", "Six", "Seven"))}


class RFCRATEOperanet(Dataset):
    """Study-specific lazy tensor materialization over trusted pickle records."""

    def __init__(self, path, *, system, allow_unsafe_pickle=False):
        """Load the pinned RF-CRATE source payload and reproduce its fixed window split.

        Args:
            path: Filesystem path to the source or destination described by this operation.
            system: Source system identifier selecting the reproduction input files.
            allow_unsafe_pickle: Explicit opt-in for source files requiring unrestricted pickle
                loading.
        """
        if not allow_unsafe_pickle:
            raise PermissionError("Explicit allow_unsafe_pickle=True required for trusted author preparation output")
        if system not in (1, 2):
            raise ValueError("system must be 1 or 2")
        self.system = system
        self.time_length, self.taps = (1200, 35) if system == 1 else (600, 50)
        self.path = Path(path)
        with self.path.open("rb") as handle:
            self.payload = pickle.load(handle)
        self.rows = []
        self.pad_or_crop = PrefixPadOrCrop(axis_name="time", target_length=self.time_length)
        self.model_input_contract = ModelInputContract(
            axes=("channel", "time", "cir_tap"), dtype_kind="complex",
            fixed_sizes={"channel": 1, "time": self.time_length, "cir_tap": self.taps},
            layout="BCHW", channel_semantics="one complex CIR channel",
            canonicalization_assumption="official shape converter adds singleton channel to time/cir_tap")
        n = len(self.payload["CIR"])
        for key in ("activity", "person_id", "room_no"):
            if len(self.payload[key]) != n:
                raise ValueError(f"{key}: inconsistent record count")
        for index, cir in enumerate(self.payload["CIR"]):
            shape = np.shape(cir)
            if len(shape) != 2 or shape[1] != self.taps:
                raise ValueError(f"source {index}: invalid CIR shape {shape}")
            row = {"source_index": index, "sample_id": f"operanet-uwb{system}:source-{index}",
                   "original_time_length": shape[0]}
            # The author ignores labels of short windows before label lookup.
            short = shape[0] < self.time_length // 3
            activity = self.payload["activity"][index]
            person = None if short else PERSON_IDS[self.payload["person_id"][index]]
            room = self.payload["room_no"][index]
            if isinstance(room, np.generic):
                room = room.item()
            self.rows.append(dict(row, sample_index=index, label=None if short else LABELS.index(activity),
                                  label_name=activity, person_id=person, room_no=room))
        self.root_view = DatasetView(
            self, range(len(self.rows)), dataset_id="operanet", variant=f"rfcrate_uwb{system}",
            task_id="classification/activity",
            label_mapping=dict(zip(LABELS, range(7))), metadata_rows=self.metadata_rows())
        eligible, short_view = self.root_view.partition(
            lambda row: row["original_time_length"] >= self.time_length // 3)
        self.selected_view, outside_view = eligible.partition(
            lambda row: row["person_id"] in range(1, 8) and row["room_no"] in (1, 2))
        self.dropped = sorted(
            [dict(row, reason="shorter_than_one_third") for row in short_view.metadata_rows()] +
            [dict(row, reason="outside_official_all_dataset") for row in outside_view.metadata_rows()],
            key=lambda row: row["source_index"])

    def __len__(self):
        """Return the number of samples exposed by this dataset."""
        return len(self.rows)

    def __getitem__(self, index):
        """Return the padded or cropped complex CIR window and its reproduction label.

        Args:
            index: Zero-based sample position.
        """
        row = self.rows[index]
        raw = np.asarray(self.payload["CIR"][row["source_index"]], dtype=np.complex64)
        metadata = SignalMetadata(modality="uwb", extra=dict(row, dataset="operanet", study="rfcrate", system=self.system))
        metadata.set_signal_runtime_binding("rf.uwb.cir", exported_name="CIR",
                                            representation_id="complex_cir_time_tap",
                                            provenance={"study": "rfcrate", "commit": COMMIT})
        signal = RadioTensor.from_tensor(torch.from_numpy(raw), axes=("time", "cir_tap"), metadata=metadata)
        return self.pad_or_crop(signal), row["label"]

    def metadata_rows(self):
        """Return metadata records in dataset order without decoding signal payloads."""
        return [dict(row) for row in self.rows]

    def views(self):
        """Reproduce seed-41 sample-random train, validation, and test partitions.

        Partition sizes are ``int(0.7 * N)``, ``int(0.1 * N)``, and the remainder.
        The method updates ``sample_id_overlap`` and rejects overlapping sample IDs.

        Returns:
            dict: Dataset views keyed by ``train``, ``val``, and ``test``.
        """
        selected = self.selected_view
        rows = selected.metadata_rows()
        n = len(selected)
        # Same torch random_split call/order and integer lengths as the author.
        # Export has its own generator; official training consumes global RNG.
        subsets = random_split(selected, [int(n * .7), int(n * .1), n - int(n * .7) - int(n * .1)],
                               generator=torch.Generator().manual_seed(41))
        ids = {name: [rows[index]["sample_id"] for index in part.indices]
               for name, part in zip(("train", "val", "test"), subsets)}
        views = selected.split_by_sample_ids(ids)
        self.sample_id_overlap = {}
        for left, right in (("train", "val"), ("train", "test"), ("val", "test")):
            overlap = views[left].metadata_overlap(views[right], fields=("sample_id",))
            self.sample_id_overlap[left + "_" + right] = overlap["sample_id"]
            if any(overlap.values()):
                raise ValueError("Official sample split contains overlapping IDs")
        return views

    def model_input(self, signal):
        # This is the author's singleton-channel boundary, not a value transform.
        # No AutoAlign is needed: no source axes are permuted or merged.
        """Add a singleton channel axis and validate the author model input contract.

        Args:
            signal: Decoded signal whose named axes define the model input layout.
        """
        sample = RadioTensor(signal.as_tensor().unsqueeze(0),
                             AxisSchema(("channel", *signal.axis_schema.axes)),
                             metadata=signal.metadata.copy())
        validate_aligned_sample(sample, self.model_input_contract)
        return sample


def export(path, output, *, system, allow_unsafe_pickle=False):
    """Write aligned complex model inputs and a provenance manifest into a new directory.

    Every selected sample is decoded and checked against its metadata identity
    and class mapping. ``inputs.npy`` is a complex64 array; ``manifest.json``
    records sample positions, splits, transforms, and the pinned author commit.

    Args:
        path: Filesystem path to the source or destination described by this operation.
        output: Destination directory for exported tensor files.
        system: Source system identifier selecting the reproduction input files.
        allow_unsafe_pickle: Explicit opt-in for source files requiring unrestricted pickle loading.

    Returns:
        dict: Exported provenance manifest.

    Raises:
        FileExistsError: The output directory already exists.
        ValueError: No eligible samples exist or a label, identity, or input contract fails.
    """
    dataset = RFCRATEOperanet(path, system=system, allow_unsafe_pickle=allow_unsafe_pickle)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    views = dataset.views()
    selected_rows = dataset.selected_view.metadata_rows()
    if not selected_rows:
        raise ValueError("No eligible official samples")
    position_by_id = {row["sample_id"]: index for index, row in enumerate(selected_rows)}
    rows = [None] * len(selected_rows)
    splits = {name: [position_by_id[row["sample_id"]] for row in view.metadata_rows()]
              for name, view in views.items()}
    contract = dataset.model_input_contract
    shape = (len(selected_rows), *(contract.fixed_sizes[axis] for axis in contract.axes))
    array = np.lib.format.open_memmap(output / "inputs.npy", mode="w+", dtype=np.complex64, shape=shape)
    actual_axes = None
    for name, view in views.items():
        mapping = view.get_label_mapping()
        for local, row in enumerate(view.metadata_rows()):
            signal, label = view[local]
            aligned = dataset.model_input(signal)
            actual_axes = list(aligned.axis_schema.axes)
            index = position_by_id[row["sample_id"]]
            array[index] = aligned.as_tensor().detach().cpu().numpy()
            if int(label) != mapping[row["label_name"]]:
                raise ValueError("View label differs from task mapping")
            if aligned.metadata.extra["sample_id"] != row["sample_id"]:
                raise ValueError("Tensor/view source identity mismatch")
            author_row = dataset.rows[row["source_index"]]
            rows[index] = dict(author_row, **{key: value for key, value in row.items()
                                             if key not in author_row})
            rows[index].update(sample_index=index, label=int(label), room_no=int(author_row["room_no"]),
                               split=name, split_index=local,
                               input_axes=actual_axes,
                               transforms=[{"name": record.name, "params": record.params}
                                           for record in aligned.metadata.transforms])
    array.flush()
    mapping = dataset.selected_view.get_label_mapping()
    manifest = {"official_commit": COMMIT, "system": system, "seed": 41,
                "task_binding": "rfcrate_activity", "split_scheme": "rfcrate_sample_random_70_10_20",
                "source_pickle": str(Path(path).resolve()),
                "labels": [name for name, _ in sorted(mapping.items(), key=lambda item: item[1])],
                "splits": splits, "rows": rows, "dropped": dataset.dropped,
                "input_axes": ["sample", *actual_axes], "dtype": str(array.dtype),
                "framework_workflow": "named_cir_prefix_pad_or_crop_view_id_split_model_contract_v2",
                "model_input_contract": contract.to_dict(),
                "sample_id_overlap": dataset.sample_id_overlap}
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest
