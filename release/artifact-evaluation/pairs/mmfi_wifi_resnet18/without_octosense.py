"""MM-Fi Wi-Fi ResNet-18 without OctoSense: MAT IO, split, model, and training."""

from _neutral import forbid_octosense

forbid_octosense.install()

from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import scipy.io as sio
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, Subset

from _neutral import harness
from _neutral.t4_subset import subset_reference, reference_source_files
from _reference_models.resnet18 import build_resnet18

_ALL_SUBJECTS = {f"S{i:02d}" for i in range(1, 41)}
_LABELS = {f"A{i:02d}": i - 1 for i in range(1, 28)}


def _discover_records(root: Path, val_subjects: set[str]) -> list[tuple[str, str, int, str]]:
    records: list[tuple[str, str, int, str]] = []
    for path in sorted(root.glob("E*/S*/A*/wifi-csi/frame*.mat")):
        scene, subject, action = path.parts[-5:-2]
        if action not in _LABELS:
            continue
        if subject not in _ALL_SUBJECTS:
            raise ValueError(f"MM-Fi protocol3 has unsupported subject {subject!r}")
        split = "val" if subject in val_subjects else "train"
        sample_id = f"{scene}|{subject}|{action}|modality=wifi-csi|frame={path.name}"
        records.append((sample_id, path.relative_to(root).as_posix(), _LABELS[action], split))
    if not any(r[3] == "train" for r in records) or not any(r[3] == "val" for r in records):
        raise ValueError(f"MM-Fi protocol3 requires non-empty official train and val frames under {root}")
    return records


def _mmfi_frame_tensor(raw: object) -> Tensor:
    source = np.asarray(raw)
    if source.dtype.kind not in "iuf":
        raise ValueError(f"MM-Fi CSIamp requires real numeric amplitudes, got {source.dtype}")
    value = source.astype(np.float32, copy=True)
    if value.ndim != 3 or sorted(value.shape) != [3, 10, 114]:
        raise ValueError(f"MM-Fi CSIamp must contain axes [3,114,10], got {tuple(value.shape)}")
    axes = list(value.shape)
    value = np.moveaxis(value, (axes.index(3), axes.index(114), axes.index(10)), (0, 1, 2))
    if not np.isfinite(value).any():
        raise ValueError("MM-Fi CSIamp has no finite observations in frame")
    for idx in range(value.shape[2]):
        col = value[:, :, idx]
        finite = np.isfinite(col)
        if not finite.any():
            raise ValueError(f"MM-Fi CSIamp has no finite observations in time column {idx}")
        col[~finite] = col[finite].mean()
    low, high = float(value.min()), float(value.max())
    if high > low:
        value = (value - low) / (high - low)
    else:
        value = np.zeros_like(value)
    return torch.from_numpy(value.copy()).float().contiguous()


class MMFiFrameDataset(Dataset[tuple[Tensor, int]]):
    """Pure third-party SciPy reader for MM-Fi protocol-3 Wi-Fi CSI frames."""

    def __init__(self, root: Path, records: list[tuple[str, str, int, str]]) -> None:
        self.root = root
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        _, rel_path, label, _ = self.records[idx]
        payload = sio.loadmat(self.root / rel_path)
        if "CSIamp" not in payload:
            raise ValueError(f"MM-Fi frame is missing CSIamp: {rel_path}")
        return _mmfi_frame_tensor(payload["CSIamp"]), label


def load_mmfi_splits(
    root: Path,
    split_cfg: Mapping[str, Any],
) -> tuple[dict[str, Dataset[tuple[Tensor, int]]], dict[str, list[str]]]:
    val_subjects = {str(s) for s in split_cfg["val_subjects"]}
    records = _discover_records(root, val_subjects)
    split_indices = {
        name: [i for i, row in enumerate(records) if row[3] == name] for name in ("train", "val")
    }
    full_ds = MMFiFrameDataset(root, records)
    split_datasets: dict[str, Dataset[tuple[Tensor, int]]] = {
        name: Subset(full_ds, idxs) for name, idxs in split_indices.items()
    }
    split_ids = {
        name: [records[i][0] for i in idxs] for name, idxs in split_indices.items()
    }
    labels = {name: [records[i][2] for i in idxs] for name, idxs in split_indices.items()}
    return subset_reference(split_datasets, split_ids, labels, "mmfi", int(split_cfg["seed"]))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, int]:
    model.eval()
    correct, total = 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            preds = model(inputs.to(device)).argmax(dim=1)
            targets = labels.to(device)
            correct += int((preds == targets).sum().item())
            total += int(targets.numel())
    if not total:
        raise ValueError("Evaluation has no scored class labels")
    return correct / total, total


args, cfg = harness.setup("mmfi_wifi_resnet18", reference=True)
device = torch.device(args.device)
seed = int(cfg["seed"])

split_datasets, split_ids = load_mmfi_splits(args.dataset_path, cfg["split"])
if args.input_manifest:
    files = reference_source_files(split_datasets, args.dataset_path, "mmfi")
    harness.write_input_manifest(args.input_manifest, args.dataset_path, files, split_ids)
    raise SystemExit(0)
loaders: dict[str, DataLoader] = {}
for name, ds in split_datasets.items():
    sampler = (
        RandomSampler(ds, generator=torch.Generator().manual_seed(seed))
        if name == "train"
        else SequentialSampler(ds)
    )
    loaders[name] = DataLoader(
        ds,
        batch_size=int(cfg["batch_size"]),
        sampler=sampler,
        num_workers=args.num_workers,
        persistent_workers=args.num_workers > 0,
        generator=torch.Generator().manual_seed(seed + 1),
        drop_last=(name == "train" and bool(cfg["drop_last"])),
    )

if not len(loaders["train"]):
    raise ValueError("The training split yields no batches")

model = build_resnet18(**cfg["reference_model"]["kwargs"])
initial_state_sha256 = harness.load_initial_state(model, args.initial_state, seed=cfg["seed"])
model.to(device)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=float(cfg["lr"]),
    weight_decay=float(cfg["weight_decay"]),
)
criterion = nn.CrossEntropyLoss()

clock = harness.Clock(args.device, progress=args.colab_progress, config=cfg, loaders=loaders)
val_acc = 0.0

for _ in range(int(cfg["epochs"])):
    with clock.epoch():
        model.train()
        for inputs, labels in loaders["train"]:
            with clock.batch():
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
        clock.before_evaluation("val", inside_last_epoch=True)
        val_acc, val_count = evaluate(model, loaders["val"], device)

harness.record_clock(
    args,
    cfg,
    clock,
    split_ids=split_ids,
    initial_state_sha256=initial_state_sha256,
    metrics={"val_accuracy": val_acc, "val_count": val_count},
)
