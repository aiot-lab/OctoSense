"""Independent HuPR radar-map preparation with NumPy and PyTorch."""

import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch
from _neutral.hupr_captures import iter_hupr_captures
from _neutral.t4_subset import hupr_frame_indices
from torch import Tensor
from torch.utils.data import Dataset


class HuPRPoseDataset(Dataset[tuple[Tensor, Tensor]]):
    """Official radar-map frames converted once into a disk-backed model-input array."""

    def __init__(self, records, values):
        self.records, self.values = records, values

    def __len__(self):
        return len(self.records)

    def sample_ids(self):
        return [row[3] for row in self.records]

    def __getitem__(self, index):
        return torch.from_numpy(np.array(self.values[index], copy=True)), self.records[index][2]


def load_hupr_splits(root, split_cfg, cache_dir, shape, formatter, archive=None):
    file_indexes = split_cfg["file_indexes"]
    records, offsets, arrays, filled = {}, {}, {}, {}
    for name, captures in file_indexes.items():
        annot_path = root / "annotations" / f"hrnet_annot_{name}.json"
        groups = json.loads(annot_path.read_text())
        if len(groups) != len(captures):
            raise ValueError(f"{annot_path}: annotation capture count mismatch")
        records[name] = [
            (
                capture,
                int(Path(block["image"]).stem),
                torch.as_tensor(block["joints"], dtype=torch.float32).reshape(14, 2),
                f"single_{capture}/frame={int(Path(block['image']).stem)}",
            )
            for capture, blocks in zip(captures, groups, strict=True)
            for block in blocks
        ]
        positions = hupr_frame_indices(
            [row[3] for row in records[name]], [row[0] for row in records[name]],
            name, file_indexes, int(split_cfg["seed"]),
        )
        records[name] = [records[name][i] for i in positions]
        offsets[name] = {(row[0], row[1]): i for i, row in enumerate(records[name])}
        if len(offsets[name]) != len(records[name]) or not records[name]:
            raise ValueError(f"HuPR {name} contains duplicated or empty sample identities")
    needed = sum(len(items) for items in records.values()) * int(np.prod(shape)) * 4
    if shutil.disk_usage(cache_dir).free < needed + 1024**3:
        raise OSError(
            f"HuPR requires {needed / 1024**3:.1f} GiB for local model inputs "
            "plus space for one capture. Free Colab disk space before running."
        )
    for name, items in records.items():
        arrays[name] = np.lib.format.open_memmap(
            cache_dir / f"{name}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(items), *shape),
        )
        filled[name] = np.zeros(len(records[name]), dtype=bool)
    required = sorted({row[0] for split_rows in records.values() for row in split_rows})
    roles = {capture: name for name, captures in file_indexes.items() for capture in captures}
    with iter_hupr_captures(root, archive, required_ids=required) as captures:
        for capture, path in captures:
            with path.open("rb") as stream:
                payload = pickle.load(stream)
            name = roles[capture]
            hori, vert = payload["hori"], payload["vert"]
            if len(hori) != len(vert):
                raise ValueError(f"{path}: unequal horizontal/vertical frame counts")
            for (capture_id, frame), position in offsets[name].items():
                if capture_id != capture:
                    continue
                if not 0 <= frame < len(hori):
                    raise ValueError(f"{path}: annotated frame {frame} is outside the capture")
                if "labels" in payload:
                    embedded = torch.as_tensor(
                        payload["labels"][frame]["joints"], dtype=torch.float32
                    )
                    if not torch.equal(embedded.reshape(14, 2), records[name][position][2]):
                        raise ValueError(
                            f"{path}: embedded joints disagree with shared annotations"
                        )
                h, v = np.asarray(hori[frame]), np.asarray(vert[frame])
                if h.shape != (64, 64, 8) or v.shape != (64, 64, 8):
                    raise ValueError(f"{path}: unexpected radar-map shape")
                if not np.isfinite(h).all() or not np.isfinite(v).all():
                    raise ValueError(f"{path}: non-finite radar map")
                arrays[name][position] = formatter(h, v).numpy()
                filled[name][position] = True
            del payload, hori, vert
            print(f"Prepared HuPR capture {capture}", flush=True)
    datasets = {}
    for name, values in arrays.items():
        if not filled[name].all():
            raise ValueError(f"HuPR {name} is missing annotated frames")
        values.flush()
        datasets[name] = HuPRPoseDataset(records[name], values)
    return datasets, {name: data.sample_ids() for name, data in datasets.items()}
