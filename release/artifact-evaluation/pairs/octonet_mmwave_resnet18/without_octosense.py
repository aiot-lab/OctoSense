"""OctoNet mmWave ResNet-18 without OctoSense: raw IO, split, model, and training."""

from _neutral import forbid_octosense

forbid_octosense.install()

import ast
import csv
import math
import pickle
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler, Subset

from _neutral import harness
from _neutral.t4_subset import subset_reference
from _reference_models.resnet18 import build_resnet18

_TIMESTAMP_FORMAT = "%Y-%m-%d %H.%M.%S.%f"


def _parse_timestamp(value: object) -> datetime:
    return (
        value if isinstance(value, datetime) else datetime.strptime(str(value), _TIMESTAMP_FORMAT)
    )


def _load_pickle_records(path: Path) -> list[tuple[object, object]]:
    loaded: list[object] = []
    with path.open("rb") as handle:
        while True:
            try:
                loaded.append(pickle.load(handle))
            except EOFError:
                break
    values: object = loaded[0] if len(loaded) == 1 and isinstance(loaded[0], list) else loaded
    if isinstance(values, dict):
        return list(values.items())
    records: list[tuple[object, object]] = []
    for value in values if isinstance(values, list) else []:
        if not isinstance(value, dict):
            continue
        timestamps, frames = value.get("timestamp"), value.get("data")
        if isinstance(timestamps, list):
            if not isinstance(frames, (list, np.ndarray)) or len(timestamps) != len(frames):
                raise ValueError("OctoNet timestamp/data frame counts must match")
            records.extend(zip(timestamps, frames, strict=True))
        else:
            records.append((timestamps, frames))
    return records


class OctoNetMMWaveDataset(Dataset[tuple[Tensor, int]]):
    """Pure-Python OctoNet mmWave CSV/pickle reader and point-cloud rasterizer."""

    def __init__(self, root: Path, split_cfg: Mapping[str, Any]) -> None:
        self.root = root
        self.users = [int(u) for u in split_cfg["users"]]
        self.activities = [str(a) for a in split_cfg["activities"]]
        self.label_mapping = {act: idx for idx, act in enumerate(self.activities)}
        self.node_ids = tuple(int(n) for n in split_cfg["node_ids"])
        self.target_time = int(split_cfg["target_time"])
        self.target_points = int(split_cfg["target_points"])
        self.samples: list[dict[str, Any]] = []

        with (root / "cut_manual.csv").open(encoding="utf-8", errors="ignore") as handle:
            rows = list(csv.DictReader(handle))
        groups: dict[tuple[int, str], list[tuple[int, dict[str, str]]]] = {}
        for row_index, row in enumerate(rows):
            try:
                user = int(row.get("user_id", ""))
            except (TypeError, ValueError):
                continue
            activity = str(row.get("activity", "")).strip()
            if user in self.users and activity in self.label_mapping:
                groups.setdefault((user, activity), []).append((row_index, row))

        for (_, activity), group in sorted(groups.items()):
            row_index, row = group[0]
            paths: list[str] = []
            missing = False
            for node in self.node_ids:
                raw = str(row.get(f"node_{node}_mmWave_data_path") or "").strip()
                resolved = root / raw if raw else None
                if (
                    not raw
                    or resolved is None
                    or not resolved.is_file()
                    or resolved.stat().st_size < 100
                ):
                    missing = True
                paths.append(raw)
            if missing:
                continue
            try:
                boundaries = [
                    _parse_timestamp(item)
                    for item in ast.literal_eval(str(row.get("cut_timestamps")))
                ]
            except (TypeError, ValueError, SyntaxError):
                continue
            for segment in range(max(len(boundaries) - 4, 0)):
                start, end = boundaries[segment + 2], boundaries[segment + 3]
                self.samples.append(
                    {
                        "sample_id": (
                            f"octonet:v2:mmwave:row={row_index}:seg={segment}:"
                            f"start={start.isoformat()}:end={end.isoformat()}"
                        ),
                        "activity": activity,
                        "paths": tuple(paths),
                        "start": start,
                        "end": end,
                    }
                )
        if not self.samples:
            raise ValueError(f"No complete OctoNet mmWave source segments matched cohort under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def sample_id(self, index: int) -> str:
        return str(self.samples[index]["sample_id"])

    def _read_node_frames(self, rel_path: str, start: datetime, end: datetime) -> list[np.ndarray]:
        frames: list[np.ndarray] = []
        for ts, frame in _load_pickle_records(self.root / rel_path):
            if not (start <= _parse_timestamp(ts) < end):
                continue
            if frame is None:
                frames.append(np.zeros((0, 4), dtype=np.float32))
                continue
            if not isinstance(frame, dict):
                raise ValueError("OctoNet mmWave frame data must be a dict or None")
            keys = ("x", "y", "z", "velocity")
            present = [key for key in keys if key in frame]
            if not present:
                raw_count = frame.get("numObj", 0)
                if isinstance(raw_count, bool):
                    raise ValueError(f"OctoNet mmWave frame has invalid numObj={raw_count!r}")
                try:
                    count = 0 if raw_count is None else int(raw_count)
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"OctoNet mmWave frame has invalid numObj={raw_count!r}") from exc
                if count != 0:
                    raise ValueError("OctoNet mmWave frame declares objects without coordinate keys")
                frames.append(np.zeros((0, 4), dtype=np.float32))
                continue
            if len(present) != len(keys):
                missing = [key for key in keys if key not in frame]
                raise ValueError(f"OctoNet mmWave frame has partial coordinate keys; missing {missing}")
            components = [np.asarray(frame[key]) for key in ("x", "y", "z", "velocity")]
            lengths = [len(arr) for arr in components]
            if len(set(lengths)) != 1:
                raise ValueError("OctoNet mmWave feature lengths are inconsistent")
            frames.append(
                np.stack(components, axis=-1).astype(np.float32, copy=False)
                if lengths[0]
                else np.zeros((0, 4), dtype=np.float32)
            )
        return frames

    def __getitem__(self, index: int) -> tuple[Tensor, int]:
        sample = self.samples[index]
        nodes = [
            self._read_node_frames(path, sample["start"], sample["end"])
            for path in sample["paths"]
        ]
        longest = max((len(node) for node in nodes), default=0)
        max_points = max((frame.shape[0] for node in nodes for frame in node), default=0)
        raw = np.zeros((len(self.node_ids), longest, max_points, 4), dtype=np.float32)
        for node_idx, frames in enumerate(nodes):
            for frame_idx, frame in enumerate(frames):
                raw[node_idx, frame_idx, : frame.shape[0]] = frame

        raw = np.nan_to_num(raw, nan=0.0, posinf=0.0, neginf=0.0)
        raw *= np.abs(raw) < 1e10
        raw[..., 0] = np.clip(raw[..., 0], -5.0, 5.0)
        raw[..., 1] = np.clip(raw[..., 1], 0.0, 3.0)
        raw[..., 2] = np.clip(raw[..., 2], -5.0, 5.0)
        raw[..., 3] = np.clip(raw[..., 3], -2.0, 2.0)

        padded = np.zeros(
            (len(self.node_ids), self.target_time, self.target_points, 4), dtype=np.float32
        )
        padded[:, : min(longest, self.target_time), : min(max_points, self.target_points)] = raw[
            :, : self.target_time, : self.target_points
        ]
        image = (
            padded.transpose(0, 3, 1, 2)
            .reshape(len(self.node_ids) * 4, self.target_time, self.target_points)
            .copy()
        )
        return torch.from_numpy(image), self.label_mapping[str(sample["activity"])]


def load_octonet_splits(
    root: Path,
    split_cfg: Mapping[str, Any],
) -> tuple[dict[str, Dataset[tuple[Tensor, int]]], dict[str, list[str]]]:
    full_ds = OctoNetMMWaveDataset(root, split_cfg)
    order = torch.randperm(
        len(full_ds), generator=torch.Generator().manual_seed(int(split_cfg["seed"]))
    ).tolist()
    train_end = int(float(split_cfg["ratios"][0]) * len(order))
    val_end = train_end + int(float(split_cfg["ratios"][1]) * len(order))
    split_indices = {
        "train": order[:train_end],
        "val": order[train_end:val_end],
        "test": order[val_end:],
    }
    split_datasets: dict[str, Dataset[tuple[Tensor, int]]] = {
        name: Subset(full_ds, idxs) for name, idxs in split_indices.items()
    }
    split_ids = {
        name: [full_ds.sample_id(i) for i in idxs] for name, idxs in split_indices.items()
    }
    labels = {name: [full_ds.label_mapping[str(full_ds.samples[i]["activity"])] for i in idxs] for name, idxs in split_indices.items()}
    return subset_reference(split_datasets, split_ids, labels, "octonet", int(split_cfg["seed"]))


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float, int]:
    model.eval()
    loss_fn = nn.CrossEntropyLoss(reduction="sum")
    total_loss, correct, total = 0.0, 0, 0
    with torch.no_grad():
        for inputs, labels in loader:
            inputs, labels = inputs.to(device), labels.to(device)
            logits = model(inputs)
            total_loss += float(loss_fn(logits, labels).item())
            correct += int((logits.argmax(dim=1) == labels).sum().item())
            total += int(labels.numel())
    if not total:
        raise ValueError("Evaluation has no scored class labels")
    return total_loss / total, correct / total, total


args, cfg = harness.setup("octonet_mmwave_resnet18", reference=True)
device = torch.device(args.device)
seed = int(cfg["seed"])

split_datasets, split_ids = load_octonet_splits(args.dataset_path, cfg["split"])
if args.input_manifest:
    files = {
        args.dataset_path / path
        for row in split_datasets["train"].dataset.samples
        for path in row["paths"]
    }
    files.add(args.dataset_path / "cut_manual.csv")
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
criterion = nn.CrossEntropyLoss()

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
        val_loss, _, _ = evaluate(model, loaders["val"], device)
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
_, val_acc, val_count = evaluate(model, loaders["val"], device)
clock.before_evaluation("test")
_, test_acc, test_count = evaluate(model, loaders["test"], device)

harness.record_clock(
    args,
    cfg,
    clock,
    split_ids=split_ids,
    initial_state_sha256=initial_state_sha256,
    metrics={"val_accuracy": val_acc, "val_count": val_count, "test_accuracy": test_acc, "test_count": test_count},
)
