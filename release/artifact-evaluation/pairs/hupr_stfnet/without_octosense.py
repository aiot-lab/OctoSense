"""HuPR mmWave STFNet pose without OctoSense: radar-map IO, split, model, and training."""

from _neutral import forbid_octosense

forbid_octosense.install()

import json
import math
import os
import tempfile
from pathlib import Path

import numpy as np
import torch
from _hupr_reference import load_hupr_splits
from _neutral import harness
from _neutral.t4_subset import hupr_frame_indices
from _reference_models.hupr_pose_models import build_hupr_stfnet
from torch import Tensor, nn
from torch.utils.data import DataLoader, RandomSampler, SequentialSampler


def _format_radar_tensor(hori: np.ndarray, vert: np.ndarray) -> Tensor:
    h = torch.as_tensor(hori, dtype=torch.complex64)
    v = torch.as_tensor(vert, dtype=torch.complex64)
    stacked = torch.stack((h, v), dim=-1)
    encoded = torch.stack((stacked.real, stacked.imag), dim=-1)
    return encoded.reshape(4096, 32).contiguous().float()


def bone_loss(pred: Tensor, target: Tensor, bones: Tensor) -> Tensor:
    pred_len = torch.linalg.vector_norm(pred[:, bones[:, 0]] - pred[:, bones[:, 1]], dim=2)
    target_len = torch.linalg.vector_norm(target[:, bones[:, 0]] - target[:, bones[:, 1]], dim=2)
    return torch.mean((pred_len - target_len) ** 2) + torch.mean((pred - target) ** 2)


def evaluate(
    model: nn.Module, loader: DataLoader, device: torch.device, bones: Tensor
) -> tuple[float, float, int]:
    model.eval()
    loss_sum, sample_count, mpjpe_sum, joint_count = 0.0, 0, 0.0, 0
    with torch.no_grad():
        for inputs, targets in loader:
            batch_n = int(inputs.shape[0])
            preds = model(inputs.to(device))
            t = targets.to(device)
            loss_sum += float(bone_loss(preds, t, bones).item()) * batch_n
            sample_count += batch_n
            err = torch.linalg.vector_norm(preds - t, dim=-1)
            mpjpe_sum += float(err.sum().item())
            joint_count += int(err.numel())
    if not joint_count:
        raise ValueError("Evaluation has no scored joints")
    return loss_sum / sample_count, mpjpe_sum / joint_count, joint_count


args, cfg = harness.setup("hupr_stfnet", reference=True)
device = torch.device(args.device)
seed = int(cfg["seed"])

if args.input_manifest:
    annotation_files = [
        args.dataset_path / "annotations" / f"hrnet_annot_{name}.json"
        for name in cfg["split"]["file_indexes"]
    ]
    split_ids = {}
    for name, captures in cfg["split"]["file_indexes"].items():
        groups = json.loads(
            (args.dataset_path / "annotations" / f"hrnet_annot_{name}.json").read_text()
        )
        split_ids[name] = [
            f"single_{capture}/frame={int(Path(block['image']).stem)}"
            for capture, blocks in zip(captures, groups, strict=True)
            for block in blocks
        ]
        frame_captures = [capture for capture, blocks in zip(captures, groups, strict=True) for block in blocks]
        positions = hupr_frame_indices(split_ids[name], frame_captures, name, cfg["split"]["file_indexes"], int(cfg["seed"]))
        split_ids[name] = [split_ids[name][i] for i in positions]
    archive = os.environ.get("OCTOSENSE_HUPR_MAP_ARCHIVE")
    selected_captures = {int(sid.split("/", 1)[0].removeprefix("single_")) for ids in split_ids.values() for sid in ids}
    cache_root = os.environ.get("OCTOSENSE_HUPR_CAPTURE_CACHE")
    capture_roots = ([Path(cache_root)] if cache_root else []) + [args.dataset_path]
    selected_files = []
    for capture in sorted(selected_captures):
        source = next((base / "radar_maps" / f"single_{capture}.pkl" for base in capture_roots
                       if (base / "radar_maps" / f"single_{capture}.pkl").is_file()), None)
        if source is None:
            selected_files = []
            break
        selected_files.append(source)
    files = selected_files or ([Path(archive)] if archive else list((args.dataset_path / "radar_maps").glob("single_*.pkl")))
    files.extend(annotation_files)
    manifest_root = Path(os.path.commonpath([str(path.resolve()) for path in files]))
    harness.write_input_manifest(args.input_manifest, manifest_root, files, split_ids)
    raise SystemExit(0)
cache = tempfile.TemporaryDirectory(
    prefix="hupr-without-", dir=os.environ.get("OCTOSENSE_LOCAL_CACHE_DIR")
)
split_datasets, split_ids = load_hupr_splits(
    args.dataset_path,
    cfg["split"],
    Path(cache.name),
    tuple(cfg["input_shape"]),
    _format_radar_tensor,
    os.environ.get("OCTOSENSE_HUPR_MAP_ARCHIVE"),
)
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

model = build_hupr_stfnet()
# The fixed spectral kernels are buffers and do not participate in optimizer updates.
for name, buffer in model.named_buffers():
    if name.rsplit(".", 1)[-1].startswith("_paired_patch_kernel_"):
        buffer.requires_grad_(False)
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

bones = torch.tensor(cfg["loss_params"]["bones"], dtype=torch.long, device=device)
clock = harness.Clock(args.device, progress=args.colab_progress, config=cfg, loaders=loaders)
best_loss, best_state, bad_epochs = float("inf"), None, 0
patience = int(cfg["early_stopping"]["patience"])

for _ in range(int(cfg["epochs"])):
    with clock.epoch():
        model.train()
        for inputs, targets in loaders["train"]:
            with clock.batch():
                optimizer.zero_grad(set_to_none=True)
                loss = bone_loss(model(inputs.to(device)), targets.to(device), bones)
                loss.backward()
                optimizer.step()
        val_loss, _, _ = evaluate(model, loaders["val"], device, bones)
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
_, val_mpjpe, val_count = evaluate(model, loaders["val"], device, bones)
clock.before_evaluation("test")
_, test_mpjpe, test_count = evaluate(model, loaders["test"], device, bones)

harness.record_clock(
    args,
    cfg,
    clock,
    split_ids=split_ids,
    initial_state_sha256=initial_state_sha256,
    metrics={
        "val_mpjpe": val_mpjpe,
        "val_count": val_count,
        "test_mpjpe": test_mpjpe,
        "test_count": test_count,
    },
)

cache.cleanup()
