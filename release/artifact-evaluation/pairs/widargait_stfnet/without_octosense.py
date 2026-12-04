"""WiFi Gait (WidarGait) STFNet without OctoSense: raw CSI IO, split, model, and training."""

from _neutral import forbid_octosense

forbid_octosense.install()

import math
import re
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import csiread
import numpy as np
import torch
from scipy.signal import butter, filtfilt
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, Subset

from _neutral import harness
from _neutral.t4_subset import subset_reference, reference_source_files
from _reference_models.rfcrate_stfnet import build_stfnet_classifier

_HEADER_STRUCT = struct.Struct("<LHHBBBBBbBBHH")
_SIZE_STRUCT = struct.Struct(">H")
_FILE_RE = re.compile(r"user(?P<user>\d+)-(?P<track>\d+)-(?P<repeat>\d+)-r(?P<rx>\d+)\.dat")
_DATE_RE = re.compile(r"\d{8}(?:_sup)?")


def _discover_records(root: Path) -> list[tuple[str, Path, int]]:
    csi_root = root / "CSI"
    if not csi_root.is_dir():
        raise FileNotFoundError(f"Expected WidarGait CSI directory at {csi_root}")
    records: list[tuple[str, Path, int]] = []
    seen: set[str] = set()
    for path in sorted(csi_root.rglob("*.dat")):
        match = _FILE_RE.fullmatch(path.name)
        if not match:
            raise ValueError(f"Invalid WidarGait recording filename: {path.name}")
        vals = {k: int(v) for k, v in match.groupdict().items()}
        if (
            any(v < 1 for v in vals.values())
            or vals["user"] > 11
            or vals["track"] > 6
            or vals["rx"] > 6
        ):
            raise ValueError(f"Invalid WidarGait recording identity: {path.name}")
        rel = path.relative_to(csi_root)
        date = next((p for p in rel.parts if _DATE_RE.fullmatch(p)), None)
        if date is None:
            raise ValueError(f"Missing WidarGait date directory for {path.name}")
        sample_id = f"{date[:8]}/user{vals['user']}/{path.name}"
        if sample_id in seen:
            raise ValueError(f"Duplicate WidarGait source identity: {sample_id}")
        seen.add(sample_id)
        if path.stat().st_size == 0:
            continue
        records.append((sample_id, path, vals["user"] - 1))
    if not records:
        raise ValueError(f"No present WidarGait raw CSI recordings found under {csi_root}")
    return records


def _read_iwl5300_csi(path: Path) -> np.ndarray:
    with path.open("rb") as handle:
        prefix = handle.read(3)
        if len(prefix) < 3 or prefix[2] != 0xBB:
            raise ValueError(f"Invalid IWL5300 header in {path}")
        size = _SIZE_STRUCT.unpack(prefix[:2])[0]
        block = handle.read(size - 1)
        fields = _HEADER_STRUCT.unpack(block[:20])
        nrx, ntx = max(int(fields[3]), 1), max(int(fields[4]), 1)
    parser = csiread.Intel(str(path), nrxnum=nrx, ntxnum=ntx, pl_size=0, if_report=False)
    parser.read()
    count = int(parser.count)
    if count < 2:
        raise ValueError(f"IWL5300 capture has fewer than 2 packets: {path}")
    return np.ascontiguousarray(parser.csi[:count, :, :nrx, :ntx], dtype=np.complex64)


def _clean_and_polar_blc(csi: np.ndarray, target_len: int = 3000) -> Tensor:
    if csi.ndim != 4 or csi.shape[1:] != (30, 3, 1):
        raise ValueError(f"WidarGait raw CSI must have shape (T, 30, 3, 1), got {csi.shape}")
    # Preserve the raw complex64 arithmetic boundary before and after filtering.
    value = torch.from_numpy(np.ascontiguousarray(csi, dtype=np.complex64))
    value = torch.nn.functional.normalize(
        value, p=1.0, dim=1, eps=torch.finfo(value.real.dtype).eps
    )
    receivers = value.movedim(2, -1)
    cleaned = (receivers * torch.roll(receivers.conj(), shifts=-1, dims=-1))
    cleaned = cleaned.movedim(-1, 2).contiguous()
    low_b, low_a = butter(6, 60.0, "low", fs=1000.0)
    filtered = np.asarray(cleaned.numpy(), dtype=np.complex128)
    for _ in range(2):
        filtered = filtfilt(low_b, low_a, filtered, axis=0)
    tensor = torch.as_tensor(np.ascontiguousarray(filtered), dtype=torch.complex64)
    frames = tensor.shape[0]
    padded_frames = max(frames, target_len)
    tensor = tensor.view(frames, 30, 3)
    polar = torch.cat((torch.abs(tensor), torch.angle(tensor)), dim=-1)
    padded = torch.zeros(padded_frames, 30, 6)
    padded[:frames] = polar
    if padded_frames > target_len:
        start = (padded_frames - target_len) // 2
        padded = padded[start : start + target_len]
    return padded.reshape(target_len, 180)


class WidarGaitCSIDataset(Dataset[tuple[Tensor, int]]):
    """Pure third-party Intel 5300 WidarGait raw CSI reader and polar BLC converter."""

    def __init__(self, records: list[tuple[str, Path, int]]) -> None:
        self.records = records

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        _, path, label = self.records[idx]
        return _clean_and_polar_blc(_read_iwl5300_csi(path), target_len=3000), label


def load_widargait_splits(
    root: Path,
    split_cfg: Mapping[str, Any],
) -> tuple[dict[str, Dataset[tuple[Tensor, int]]], dict[str, list[str]]]:
    records = _discover_records(root)
    perm = torch.randperm(
        len(records), generator=torch.Generator().manual_seed(int(split_cfg["seed"]))
    ).tolist()
    n_train = int(len(records) * float(split_cfg["ratios"][0]))
    n_val = int(len(records) * float(split_cfg["ratios"][1]))
    split_indices = {
        "train": perm[:n_train],
        "val": perm[n_train : n_train + n_val],
        "test": perm[n_train + n_val :],
    }
    full_ds = WidarGaitCSIDataset(records)
    split_datasets: dict[str, Dataset[tuple[Tensor, int]]] = {
        name: Subset(full_ds, idxs) for name, idxs in split_indices.items()
    }
    split_ids = {
        name: [records[i][0] for i in idxs] for name, idxs in split_indices.items()
    }
    labels = {name: [records[i][2] for i in idxs] for name, idxs in split_indices.items()}
    return subset_reference(split_datasets, split_ids, labels, "widargait", int(split_cfg["seed"]))


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, loss_params: dict[str, Any]
) -> tuple[float, float, int]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum", **loss_params)
    loss_sum, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            logits = model(inputs.to(device))
            targets = labels.to(device)
            loss_sum += float(loss_fn(logits, targets).item())
            valid = targets != loss_fn.ignore_index
            correct += int(((logits.argmax(dim=1) == targets) & valid).sum().item())
            total += int(valid.sum().item())
    if not total:
        raise ValueError("Evaluation has no scored class labels")
    return loss_sum / total, correct / total, total


args, cfg = harness.setup("widargait_stfnet", reference=True)
device = torch.device(args.device)
seed = int(cfg["seed"])

split_datasets, split_ids = load_widargait_splits(args.dataset_path, cfg["split"])
if args.input_manifest:
    files = reference_source_files(split_datasets, args.dataset_path, "widargait")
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

model = build_stfnet_classifier(**cfg["reference_model"]["kwargs"])
initial_state_sha256 = harness.load_initial_state(model, args.initial_state, seed=cfg["seed"])
model.to(device)
optimizer = torch.optim.AdamW(
    model.parameters(),
    lr=float(cfg["lr"]),
    betas=tuple(float(v) for v in cfg["optimizer_params"]["betas"]),
    weight_decay=float(cfg["weight_decay"]),
)
warmup_epochs = int(cfg["scheduler_params"]["warmup_epochs"])
total_epochs = int(cfg["scheduler_params"]["total_epochs"])
scheduler = torch.optim.lr_scheduler.LambdaLR(
    optimizer,
    lr_lambda=lambda ep: min(
        (ep + 1) / (warmup_epochs + 1e-8),
        0.5 * (1.0 + math.cos(math.pi * ep / total_epochs)),
    ),
)
loss_params = dict(cfg["loss_params"])
criterion = nn.CrossEntropyLoss(**loss_params)

clock = harness.Clock(args.device, progress=args.colab_progress, config=cfg, loaders=loaders)
best_loss, best_state, bad_epochs = float("inf"), None, 0
patience = int(cfg["early_stopping"]["patience"])

for _ in range(int(cfg["epochs"])):
    with clock.epoch():
        model.train()
        for inputs, labels in loaders["train"]:
            with clock.batch():
                optimizer.zero_grad(set_to_none=True)
                loss = criterion(model(inputs.to(device)), labels.to(device))
                loss.backward()
                optimizer.step()
        val_loss, _, _ = evaluate(model, loaders["val"], device, loss_params)
        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            clock.best_epoch = len(clock.epoch_times_sec) + 1
        else:
            bad_epochs += 1
        scheduler.step()
    if bad_epochs >= patience:
        break

if best_state is not None:
    model.load_state_dict(best_state, strict=True)
_, val_acc, val_count = evaluate(model, loaders["val"], device, loss_params)
clock.before_evaluation("test")
_, test_acc, test_count = evaluate(model, loaders["test"], device, loss_params)

harness.record_clock(
    args,
    cfg,
    clock,
    split_ids=split_ids,
    initial_state_sha256=initial_state_sha256,
    metrics={"val_accuracy": val_acc, "val_count": val_count, "test_accuracy": test_acc, "test_count": test_count},
)
