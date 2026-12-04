"""Widar3.0 Wi-Fi STFNet without OctoSense: raw CSI IO, split, model, and training."""

from _neutral import forbid_octosense

forbid_octosense.install()

import csv
import math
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
from _neutral.t4_subset import subset_reference
from _reference_models.rfcrate_stfnet import build_stfnet_classifier

_HEADER_STRUCT = struct.Struct("<LHHBBBBBbBBHH")
_SIZE_STRUCT = struct.Struct(">H")


def _parse_widar3_filename(name: str) -> tuple[int, int, int] | None:
    tokens = Path(name).stem.split("-")
    if len(tokens) not in (5, 6) or not tokens[0].startswith("user") or not tokens[-1].startswith("r"):
        return None
    try:
        return int(tokens[0][4:]), int(tokens[1]), int(tokens[-1][1:])
    except ValueError:
        return None


def _discover_records(
    root: Path,
    split_cfg: Mapping[str, Any],
    filt: Mapping[str, Any],
) -> list[tuple[str, str, str]]:
    users = {int(v) for v in filt["users"]}
    rooms = {int(v) for v in filt["rooms"]}
    rx_ids = {int(v) for v in filt["rx_ids"]}
    gestures = {str(g) for g in split_cfg["gestures"]}

    mappings: dict[tuple[str, int, int], tuple[int, str]] = {}
    with (root / "metas.csv").open(encoding="utf-8") as handle:
        for row in csv.DictReader(handle, delimiter="|"):
            norm = {k.strip(): v.strip() for k, v in row.items()}
            date, room = norm["file"], int(norm["room"])
            meta_users = [int(u.strip().removeprefix("User")) for u in norm["user"].split(",")]
            for entry in norm["gesture_list"].split(";"):
                entry = entry.strip()
                if entry and ":" in entry:
                    idx_str, name = entry.split(":", 1)
                    gid, gname = int(idx_str.strip()), name.strip()
                    for uid in meta_users:
                        mappings[(date, uid, gid)] = (room, gname)

    csi_root = root / "CSI"
    records: list[tuple[str, str, str]] = []
    for path in sorted(csi_root.rglob("*.dat")):
        if not path.is_file() or path.stat().st_size == 0:
            continue
        rel_path = path.relative_to(root).as_posix()
        parts = Path(rel_path).parts
        if len(parts) != 4 or not parts[1].isdigit() or len(parts[1]) != 8:
            continue
        parsed = _parse_widar3_filename(path.name)
        if parsed is None:
            continue
        user_id, gesture_id, rx_id = parsed
        if parts[2] != f"user{user_id}":
            continue
        meta = mappings.get((parts[1], user_id, gesture_id))
        if meta is None:
            continue
        room, gesture_name = meta
        if room in rooms and user_id in users and rx_id in rx_ids and gesture_name in gestures:
            records.append((rel_path, rel_path, gesture_name))
    if not records:
        raise ValueError(f"No Widar3 raw CSI records matched filter under {csi_root}")
    return records


def _stratified_split(labels: list[int], train_ratio: float, seed: int) -> tuple[list[int], list[int]]:
    grouped: dict[int, list[int]] = {}
    for idx, label in enumerate(labels):
        grouped.setdefault(int(label), []).append(idx)
    rng = np.random.default_rng(int(seed))
    train_idx: list[int] = []
    val_idx: list[int] = []
    for positions in grouped.values():
        shuffled = list(positions)
        rng.shuffle(shuffled)
        if len(shuffled) == 1:
            train_idx.extend(shuffled)
            continue
        cutoff = max(1, min(len(shuffled) - 1, int(round(len(shuffled) * float(train_ratio)))))
        train_idx.extend(shuffled[:cutoff])
        val_idx.extend(shuffled[cutoff:])
    train_idx.sort()
    val_idx.sort()
    return train_idx, val_idx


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


def _clean_and_polar_blc(csi: np.ndarray, target_len: int = 2560) -> Tensor:
    if csi.ndim != 4 or csi.shape[1:] != (30, 3, 1):
        raise ValueError(f"Widar3 raw CSI must have shape (T, 30, 3, 1), got {csi.shape}")
    # Preserve the raw complex64 arithmetic boundary before and after filtering.
    value = torch.from_numpy(np.ascontiguousarray(csi, dtype=np.complex64))
    value = torch.nn.functional.normalize(
        value, p=1.0, dim=1, eps=torch.finfo(value.real.dtype).eps
    )
    receivers = value.movedim(2, -1)
    cleaned = (receivers * torch.roll(receivers.conj(), shifts=-1, dims=-1))
    cleaned = cleaned.movedim(-1, 2).contiguous()
    low_b, low_a = butter(6, 0.12, "low")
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
    return padded.view(target_len, 180)


class Widar3CSIDataset(Dataset[tuple[Tensor, int]]):
    """Pure third-party Intel 5300 Widar3 raw CSI reader and polar BLC converter."""

    def __init__(self, root: Path, records: list[tuple[str, str, str]], label_map: dict[str, int]) -> None:
        self.root = root
        self.records = records
        self.label_map = label_map

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[Tensor, int]:
        _, rel_path, gesture_name = self.records[idx]
        csi = _read_iwl5300_csi(self.root / rel_path)
        return _clean_and_polar_blc(csi, target_len=2560), self.label_map[gesture_name]


def load_widar3_splits(
    root: Path,
    split_cfg: Mapping[str, Any],
) -> tuple[dict[str, Dataset[tuple[Tensor, int]]], dict[str, list[str]]]:
    train_records = _discover_records(root, split_cfg, split_cfg["train_filter"])
    test_records = _discover_records(root, split_cfg, split_cfg["test_filter"])
    label_map = {str(name): i for i, name in enumerate(split_cfg["gestures"])}
    train_idx, val_idx = _stratified_split(
        [label_map[r[2]] for r in train_records],
        train_ratio=float(split_cfg["train_val_ratio"][0]),
        seed=int(split_cfg["seed"]),
    )
    train_ds = Widar3CSIDataset(root, train_records, label_map)
    test_ds = Widar3CSIDataset(root, test_records, label_map)
    split_datasets: dict[str, Dataset[tuple[Tensor, int]]] = {
        "train": Subset(train_ds, train_idx),
        "val": Subset(train_ds, val_idx),
        "test": test_ds,
    }
    split_ids = {
        "train": [train_records[i][0] for i in train_idx],
        "val": [train_records[i][0] for i in val_idx],
        "test": [r[0] for r in test_records],
    }
    labels = {"train": [label_map[train_records[i][2]] for i in train_idx], "val": [label_map[train_records[i][2]] for i in val_idx], "test": [label_map[r[2]] for r in test_records]}
    return subset_reference(split_datasets, split_ids, labels, "widar3", int(split_cfg["seed"]))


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


args, cfg = harness.setup("widar3_stfnet", reference=True)
device = torch.device(args.device)
seed = int(cfg["seed"])

split_datasets, split_ids = load_widar3_splits(args.dataset_path, cfg["split"])
if args.input_manifest:
    files = {args.dataset_path / sid for ids in split_ids.values() for sid in ids}
    files.add(args.dataset_path / "metas.csv")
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
