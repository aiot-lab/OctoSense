"""Independent HuPR ADC and radar-map preparation with NumPy and PyTorch."""

import json
import pickle
import shutil
from pathlib import Path

import numpy as np
import torch
from _neutral.hupr_captures import iter_hupr_captures, shared_capture_paths
from _neutral.t4_subset import hupr_frame_indices
from torch import Tensor
from torch.utils.data import Dataset

_CHIRPS_PER_FRAME = 192
_INTS_PER_FRAME = _CHIRPS_PER_FRAME * 4 * 256 * 2
_BYTES_PER_FRAME = _INTS_PER_FRAME * 2
_ADC_BINS = np.arange(94, 30, -1)


def _decode_iwr1843_frame(bin_path: Path, frame_idx: int) -> np.ndarray:
    adc_data = np.fromfile(
        bin_path, dtype=np.int16, count=_INTS_PER_FRAME, offset=frame_idx * _BYTES_PER_FRAME
    )
    if adc_data.size != _INTS_PER_FRAME:
        raise ValueError(f"Incomplete HuPR ADC frame {frame_idx} in {bin_path}")
    lanes = adc_data.reshape(-1, 4).astype(np.float32)
    lvds0 = np.ascontiguousarray(lanes[:, :2]).reshape(-1)
    lvds1 = np.ascontiguousarray(lanes[:, 2:4]).reshape(-1)
    iq = (lvds0 + 1j * lvds1).astype(np.complex64)
    return np.ascontiguousarray(iq.reshape(_CHIRPS_PER_FRAME, 4, 256).transpose(1, 0, 2))


def _adc_to_radar_map_2d(frame: np.ndarray) -> np.ndarray:
    r1 = np.empty((8, 64, 256), dtype=np.complex64)
    r1[:4] = frame[:, 0::3, :]
    r1[4:] = frame[:, 2::3, :]
    r2 = np.asarray(frame[:, 1::3, :], dtype=np.complex64)
    r1 = r1 - r1.mean(axis=1, keepdims=True)
    r2 = r2 - r2.mean(axis=1, keepdims=True)
    f1 = np.fft.fftshift(np.fft.fft2(r1, axes=(-2, -1)), axes=-2)[:, 24:40, _ADC_BINS].mean(axis=1)
    f2 = np.fft.fftshift(np.fft.fft2(r2, axes=(-2, -1)), axes=-2)[:, 24:40, _ADC_BINS].mean(axis=1)
    merge = np.zeros((8, 64, 64), dtype=np.complex64)
    merge[0, :8] = f1
    merge[1, 2:6] = f2
    merge[:, 2:6] = np.fft.fft(merge[:, 2:6], axis=0)
    merge = np.fft.fft(merge, axis=1)
    shifted = np.fft.fftshift(merge, axes=(0, 1))
    return np.ascontiguousarray(
        np.flip(np.transpose(shifted, (2, 1, 0)), axis=(1, 2)), dtype=np.complex64
    )


def _adc_paths(root, capture):
    return tuple(
        root / "radar" / f"single_{capture}" / side / "adc_data.bin" for side in ("hori", "vert")
    )


class HuPRADCDataset(Dataset[tuple[Tensor, Tensor]]):
    """Read both physical captures and compute the radar maps at each access."""

    def __init__(self, root, records, formatter):
        self.records, self.formatter = records, formatter
        self.paths = {}
        for capture, frame, _, _ in records:
            if capture not in self.paths:
                paths = _adc_paths(root, capture)
                sizes = [path.stat().st_size for path in paths]
                if sizes[0] != sizes[1] or sizes[0] % _BYTES_PER_FRAME:
                    raise ValueError(f"HuPR single_{capture}: unequal or partial ADC frames")
                self.paths[capture] = paths, sizes[0] // _BYTES_PER_FRAME
            if not 0 <= frame < self.paths[capture][1]:
                raise ValueError(f"HuPR single_{capture}: missing ADC frame {frame}")

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        capture, frame, joints, _ = self.records[index]
        paths, _ = self.paths[capture]
        hori, vert = (_adc_to_radar_map_2d(_decode_iwr1843_frame(path, frame)) for path in paths)
        return self.formatter(hori, vert), joints


class HuPRPoseDataset(Dataset[tuple[Tensor, Tensor]]):
    """Official radar-map frames converted once into a disk-backed model-input array."""

    def __init__(self, records, values):
        self.records, self.values = records, values

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        return torch.from_numpy(np.array(self.values[index], copy=True)), self.records[index][2]


def _records(root, split_cfg):
    if split_cfg["representation"] not in {"raw_adc", "radar_map"}:
        raise ValueError("Expected HuPR raw_adc or radar_map")
    file_indexes = split_cfg["file_indexes"]
    records = {}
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
            [row[3] for row in records[name]],
            [row[0] for row in records[name]],
            name,
            file_indexes,
            int(split_cfg["seed"]),
        )
        records[name] = [records[name][i] for i in positions]
        if not records[name]:
            raise ValueError(f"HuPR {name} has no samples")
    return records, {name: [row[3] for row in rows] for name, rows in records.items()}


def hupr_input_files(root, split_cfg, archive):
    """Identify exactly the captures used by the selected representation."""
    records, split_ids = _records(root, split_cfg)
    selected = sorted({row[0] for rows in records.values() for row in rows})
    files = [root / "annotations" / f"hrnet_annot_{name}.json" for name in records]
    if split_cfg["representation"] == "raw_adc":
        files.extend(path for capture in selected for path in _adc_paths(root, capture))
    else:
        maps = [root / "radar_maps" / f"single_{capture}.pkl" for capture in selected]
        if archive and not all(path.is_file() for path in maps):
            cached = shared_capture_paths(archive, selected)
            maps = [cached[capture] for capture in selected] if cached else [Path(archive)]
        files.extend(maps)
    return files, split_ids


def load_hupr_splits(root, split_cfg, cache_dir, shape, formatter, archive=None):
    records, split_ids = _records(root, split_cfg)
    if split_cfg["representation"] == "raw_adc":
        datasets = {name: HuPRADCDataset(root, rows, formatter) for name, rows in records.items()}
        return datasets, split_ids

    file_indexes = split_cfg["file_indexes"]
    offsets = {
        name: {(row[0], row[1]): i for i, row in enumerate(rows)} for name, rows in records.items()
    }
    arrays, filled = {}, {}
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
    return datasets, split_ids
