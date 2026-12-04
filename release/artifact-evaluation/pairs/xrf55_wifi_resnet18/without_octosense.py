"""XRF55 Wi-Fi ResNet1D without OctoSense: NPY IO, split, model, and training."""

from _neutral import forbid_octosense

forbid_octosense.install()

import re
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, Subset

from _neutral import harness
from _neutral.t4_subset import subset_reference, reference_source_files
from _reference_models.xrf55_resnet1d import build_xrf55_resnet1d

_STEM_RE = re.compile(r"(\d+)_(\d+)_(\d+)")


def _discover_records(root: Path, num_classes: int) -> list[tuple[str, str, int, str]]:
    scene_dirs = (root / "Scene1" / "WiFi", root / "Scene1-part2" / "WiFi")
    records: list[tuple[str, str, int, str]] = []
    for wifi_dir in scene_dirs:
        if not wifi_dir.is_dir():
            continue
        for sample_path in sorted(wifi_dir.glob("*.npy")):
            if not sample_path.is_file():
                continue
            match = _STEM_RE.fullmatch(sample_path.stem)
            if match is None:
                raise ValueError(f"Invalid XRF55 filename: {sample_path}")
            subject, action, repeat = map(int, match.groups())
            if not (1 <= subject <= 30 and 1 <= action <= num_classes and 1 <= repeat <= 20):
                continue
            split = "train" if repeat <= 14 else "test"
            rel_path = sample_path.relative_to(root).as_posix()
            records.append((f"{rel_path}|label={action}|subject={subject}", rel_path, action - 1, split))
    if not any(r[3] == "train" for r in records) or not any(r[3] == "test" for r in records):
        raise ValueError(f"No XRF55 Scene1 WiFi .npy train/test samples found under {root}")
    return records


def _wifi_tensor(raw: object, expected_shape: tuple[int, int]) -> Tensor:
    array = np.asarray(raw)
    if array.dtype.kind not in "fc":
        raise ValueError(f"XRF55 DML WiFi requires floating or complex values, got {array.dtype}")
    if array.shape != expected_shape:
        raise ValueError(f"XRF55 DML WiFi requires {expected_shape}, got {array.shape}")
    if not np.isfinite(array).all():
        raise ValueError("XRF55 DML WiFi contains non-finite source values")
    return torch.from_numpy(np.ascontiguousarray(array.real, dtype=np.float32))


class XRF55WiFiDataset(Dataset[tuple[Tensor, int]]):
    """Pure third-party NumPy reader for XRF55 DML Wi-Fi samples."""

    def __init__(
        self,
        root: Path,
        records: list[tuple[str, str, int, str]],
        expected_shape: tuple[int, int],
    ) -> None:
        self.root = root
        self.records = records
        self.expected_shape = expected_shape

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        _, rel_path, label, _ = self.records[idx]
        return _wifi_tensor(np.load(self.root / rel_path), self.expected_shape), label


def load_xrf55_splits(
    root: Path,
    split_cfg: Mapping[str, Any],
    input_shape: Sequence[int],
) -> tuple[dict[str, Dataset[tuple[Tensor, int]]], dict[str, list[str]]]:
    records = _discover_records(root, num_classes=int(split_cfg["num_classes"]))
    split_indices = {
        name: [i for i, row in enumerate(records) if row[3] == name] for name in ("train", "test")
    }
    expected_shape = (int(input_shape[0]), int(input_shape[1]))
    full_ds = XRF55WiFiDataset(root, records, expected_shape)
    split_datasets: dict[str, Dataset[tuple[Tensor, int]]] = {
        name: Subset(full_ds, idxs) for name, idxs in split_indices.items()
    }
    split_ids = {
        name: [records[i][0] for i in idxs] for name, idxs in split_indices.items()
    }
    labels = {name: [records[i][2] for i in idxs] for name, idxs in split_indices.items()}
    return subset_reference(split_datasets, split_ids, labels, "xrf55", int(split_cfg["seed"]))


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


args, cfg = harness.setup("xrf55_wifi_resnet18", reference=True)
device = torch.device(args.device)
seed = int(cfg["seed"])

split_datasets, split_ids = load_xrf55_splits(
    args.dataset_path, cfg["split"], cfg["input_shape"]
)
if args.input_manifest:
    files = reference_source_files(split_datasets, args.dataset_path, "xrf55")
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

model = build_xrf55_resnet1d(**cfg["reference_model"]["kwargs"])
initial_state_sha256 = harness.load_initial_state(model, args.initial_state, seed=cfg["seed"])
model.to(device)
optimizer = torch.optim.Adam(
    model.parameters(),
    lr=float(cfg["lr"]),
    weight_decay=float(cfg["weight_decay"]),
)
criterion = nn.CrossEntropyLoss()

clock = harness.Clock(args.device, progress=args.colab_progress, config=cfg, loaders=loaders)

for _ in range(int(cfg["epochs"])):
    with clock.epoch():
        model.train()
        for inputs, labels in loaders["train"]:
            with clock.batch():
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()

clock.before_evaluation("test")
test_acc, test_count = evaluate(model, loaders["test"], device)

harness.record_clock(
    args,
    cfg,
    clock,
    split_ids=split_ids,
    initial_state_sha256=initial_state_sha256,
    metrics={"test_accuracy": test_acc, "test_count": test_count},
)
