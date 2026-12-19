"""HuPR mmWave ResNet-18 pose without OctoSense: raw ADC IO, split, model, and training."""

from _neutral import forbid_octosense

forbid_octosense.install()

import json
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader, Dataset, RandomSampler, SequentialSampler

from _neutral import harness
from _reference_models.hupr_pose_models import build_hupr_resnet18

_BONES_2D = torch.tensor(
    (
        (6, 7), (6, 11), (11, 12), (12, 13), (6, 8), (8, 9), (9, 10),
        (6, 3), (3, 4), (4, 5), (6, 0), (0, 1), (1, 2),
    ),
    dtype=torch.long,
)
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
    return np.ascontiguousarray(np.flip(np.transpose(shifted, (2, 1, 0)), axis=(1, 2)), dtype=np.complex64)


def _format_radar_tensor(hori: np.ndarray, vert: np.ndarray) -> Tensor:
    h = torch.as_tensor(hori, dtype=torch.complex64)
    v = torch.as_tensor(vert, dtype=torch.complex64)
    stacked = torch.stack((h, v), dim=-1)
    encoded = torch.stack((torch.abs(stacked), torch.angle(stacked)), dim=-1)
    return encoded.reshape(64, 64, 32).permute(2, 0, 1).contiguous().float()


class HuPRPoseDataset(Dataset[tuple[Tensor, Tensor]]):
    """Pure-Python HuPR raw ADC reader using deterministic radar/ and annotations/ paths."""

    def __init__(self, root: Path, split_name: str, scene_ids: list[int]) -> None:
        radar_root = root / "radar"
        annot_path = root / "annotations" / f"hrnet_annot_{split_name}.json"
        if not annot_path.is_file():
            raise FileNotFoundError(f"Missing HuPR annotation JSON: {annot_path}")
        groups = json.loads(annot_path.read_text(encoding="utf-8"))
        if len(groups) != len(scene_ids):
            raise ValueError(f"{annot_path}: expected {len(scene_ids)} capture groups, got {len(groups)}")
        self.records: list[tuple[Path, Path, int, Tensor, str]] = []
        for scene_id, blocks in zip(scene_ids, groups, strict=True):
            hori_path = radar_root / f"single_{scene_id}" / "hori" / "adc_data.bin"
            vert_path = radar_root / f"single_{scene_id}" / "vert" / "adc_data.bin"
            if not hori_path.is_file() or not vert_path.is_file():
                continue
            for block in blocks:
                frame_idx = int(Path(block["image"]).stem)
                joints = torch.as_tensor(np.asarray(block["joints"], dtype=np.float32)).reshape(14, 2)
                self.records.append((hori_path, vert_path, frame_idx, joints, f"single_{scene_id}/frame={frame_idx}"))
        if not self.records:
            raise ValueError(f"Selected HuPR split '{split_name}' yielded zero samples under {radar_root}")

    def __len__(self) -> int:
        return len(self.records)

    def sample_ids(self) -> list[str]:
        return [sid for _, _, _, _, sid in self.records]

    def __getitem__(self, idx: int) -> tuple[Tensor, Tensor]:
        hori_path, vert_path, frame_idx, joints, _ = self.records[idx]
        hori = _adc_to_radar_map_2d(_decode_iwr1843_frame(hori_path, frame_idx))
        vert = _adc_to_radar_map_2d(_decode_iwr1843_frame(vert_path, frame_idx))
        return _format_radar_tensor(hori, vert), joints


def bone_loss(pred: Tensor, target: Tensor) -> Tensor:
    bones = _BONES_2D.to(pred.device)
    pred_len = torch.linalg.vector_norm(pred[:, bones[:, 0]] - pred[:, bones[:, 1]], dim=2)
    target_len = torch.linalg.vector_norm(target[:, bones[:, 0]] - target[:, bones[:, 1]], dim=2)
    return torch.mean((pred_len - target_len) ** 2) + torch.mean((pred - target) ** 2)


def load_hupr_splits(
    root: Path,
    split_cfg: Mapping[str, Any],
) -> tuple[dict[str, Dataset[tuple[Tensor, Tensor]]], dict[str, list[str]]]:
    file_indexes = split_cfg["file_indexes"]
    datasets: dict[str, HuPRPoseDataset] = {
        name: HuPRPoseDataset(root, name, [int(i) for i in file_indexes[name]])
        for name in ("train", "val", "test")
    }
    split_datasets: dict[str, Dataset[tuple[Tensor, Tensor]]] = dict(datasets)
    split_ids = {name: ds.sample_ids() for name, ds in datasets.items()}
    return split_datasets, split_ids


def evaluate(model: nn.Module, loader: DataLoader, device: torch.device) -> tuple[float, float]:
    model.eval()
    loss_sum, mpjpe_sum, joint_count = 0.0, 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            preds = model(inputs.to(device))
            t = targets.to(device)
            loss_sum += float(bone_loss(preds, t).item())
            err = torch.linalg.vector_norm(preds - t, dim=-1)
            mpjpe_sum += float(err.sum().item())
            joint_count += int(err.numel())
    return loss_sum / max(len(loader), 1), mpjpe_sum / max(joint_count, 1)


args, cfg = harness.setup("hupr_resnet18")
device = torch.device(args.device)
seed = int(cfg["seed"])

split_datasets, split_ids = load_hupr_splits(args.dataset_path, cfg["split"])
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

model = build_hupr_resnet18().to(device)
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

clock = harness.Clock(args.device)
best_loss, best_state, bad_epochs = float("inf"), None, 0
patience = int(cfg["early_stopping"]["patience"])

for _ in range(int(cfg["epochs"])):
    with clock.epoch():
        model.train()
        for inputs, targets in loaders["train"]:
            with clock.batch():
                optimizer.zero_grad(set_to_none=True)
                loss = bone_loss(model(inputs.to(device)), targets.to(device))
                loss.backward()
                optimizer.step()
        val_loss, _ = evaluate(model, loaders["val"], device)
        if val_loss < best_loss:
            best_loss, bad_epochs = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad_epochs += 1
        scheduler.step()
    if bad_epochs >= patience:
        break

if best_state is not None:
    model.load_state_dict(best_state, strict=True)
_, val_mpjpe = evaluate(model, loaders["val"], device)
_, test_mpjpe = evaluate(model, loaders["test"], device)

harness.record_clock(
    args,
    cfg,
    clock,
    split_ids=split_ids,
    metrics={"val_mpjpe": val_mpjpe, "test_mpjpe": test_mpjpe},
)
