"""Train initialized PyTorch models and score explicit split loaders."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator, Mapping, Sized
from copy import deepcopy
from functools import partial
from pathlib import Path
from typing import Any, cast

import torch
from torch import Tensor, nn
from torch.optim.lr_scheduler import LRScheduler, ReduceLROnPlateau
from torch.utils.data import DataLoader

from octosense.benchmarks.artifacts.run_manifest import write_training_run
from octosense.pipelines.execution._objectives import build_objective
from octosense.pipelines.execution._schedulers import warmup_cosine_multiplier


def _integer(value: object, name: str, *, minimum: int = 1) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ValueError(f"{name} must be an integer >= {minimum}, got {value!r}")
    return value


def _build_optimizer(
    model: nn.Module,
    *,
    optimizer: str,
    lr: float,
    weight_decay: float,
    optimizer_params: Mapping[str, Any] | None,
) -> torch.optim.Optimizer:
    choices = {"adamw": torch.optim.AdamW, "adam": torch.optim.Adam, "sgd": torch.optim.SGD}
    optimizer_class = choices.get(optimizer.strip().lower())
    if optimizer_class is None:
        raise ValueError(f"Unsupported optimizer {optimizer!r}")
    params = dict(optimizer_params or {})
    if "betas" in params:
        params["betas"] = tuple(params["betas"])
    return cast(
        torch.optim.Optimizer,
        optimizer_class(model.parameters(), lr=lr, weight_decay=weight_decay, **params),
    )


def _build_scheduler(
    opt: torch.optim.Optimizer,
    *,
    scheduler: str | Callable[[torch.optim.Optimizer], LRScheduler] | None,
    scheduler_params: Mapping[str, Any] | None,
    epochs: int,
) -> LRScheduler | None:
    params = dict(scheduler_params or {})
    if callable(scheduler):
        if params:
            raise ValueError("Configure scheduler parameters in the callable factory")
        resolved = scheduler(opt)
        if isinstance(resolved, ReduceLROnPlateau) or not isinstance(resolved, LRScheduler):
            raise TypeError("Scheduler factory must return a scheduler that steps without a metric")
        return resolved
    if scheduler is None:
        if params:
            raise ValueError("scheduler_params requires a scheduler")
        return None
    name = scheduler.strip().lower()
    if params.pop("step", "per_epoch") != "per_epoch":
        raise ValueError("scheduler_params['step'] must be 'per_epoch'")
    if name == "warmup_cosine":
        warmup = _integer(params.pop("warmup_epochs", 10), "warmup_epochs", minimum=0)
        total = _integer(params.pop("total_epochs", epochs), "total_epochs")
        if total < epochs:
            raise ValueError("total_epochs must be at least the number of training epochs")
        horizon = params.pop("cosine_horizon", "post_warmup")
        zero_start = params.pop("warmup_zero_start", False)
        if params:
            raise ValueError(f"Unsupported warmup_cosine parameters: {sorted(params)}")
        multiplier = partial(
            warmup_cosine_multiplier,
            warmup=warmup,
            total=total,
            cosine_horizon=horizon,
            warmup_zero_start=zero_start,
        )
        return torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=multiplier)
    if name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=_integer(params.pop("T_max", epochs), "T_max"), **params
        )
    if name == "step":
        return torch.optim.lr_scheduler.StepLR(opt, **params)
    raise ValueError(f"Unsupported scheduler {scheduler!r}")


def _early_stopping_patience(settings: Mapping[str, Any] | None) -> int | None:
    if settings is None:
        return None
    params = dict(settings)
    monitor = params.pop("monitor", "val_loss")
    mode = params.pop("mode", "min")
    patience = params.pop("patience", None)
    if params:
        raise ValueError(f"Unsupported early_stopping parameters: {sorted(params)}")
    if monitor != "val_loss" or mode != "min":
        raise ValueError("early_stopping requires monitor='val_loss' and mode='min'")
    return _integer(patience, "early_stopping patience")


def _synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        torch.mps.synchronize()


def _snapshot_state(model: nn.Module) -> dict[str, Any]:
    state = model.state_dict()
    for key, value in state.items():
        state[key] = (
            value.detach().to(device="cpu", copy=True)
            if isinstance(value, Tensor)
            else (deepcopy(value))
        )
    return state


def _reject_empty_loader(loader: DataLoader[Any], split: str) -> None:
    if isinstance(loader.dataset, Sized) and len(loader) == 0:
        raise ValueError(f"{split} loader yielded 0 batches")


def _batch_total(loader: DataLoader[Any]) -> int | None:
    try:
        return len(loader)
    except TypeError:
        return None


def _training_batches(
    loader: DataLoader[Any], progress: Callable[..., None], epoch: int, epochs: int
) -> Iterator[Any]:
    total_batches = _batch_total(loader)
    next_update_at = time.monotonic()
    for batch_number, batch in enumerate(loader, start=1):
        yield batch
        now = time.monotonic()
        if now >= next_update_at:
            batch_count = f"{batch_number}/{total_batches}" if total_batches else str(batch_number)
            progress(
                "progress",
                f"Training · epoch {epoch}/{epochs} · batch {batch_count}",
                completed=epoch - 1,
                total=epochs,
                stage="training",
                epoch=epoch,
                batch=batch_number,
                batch_total=total_batches,
            )
            next_update_at = now + 5


def _evaluation_settings(
    progress: Callable[..., None],
    loaders: Mapping[str, DataLoader[Any]],
    *,
    testing: bool,
    device: torch.device,
    metric: str,
    checkpoint: str,
    epoch: int,
) -> None:
    split_settings = []
    for name, loader in loaders.items():
        samples = (
            f" · {len(loader.dataset):,} split samples"
            if isinstance(loader.dataset, Sized)
            else ""
        )
        split_settings.append(f"{name} split{samples} · batch {loader.batch_size}")
    label = "TEST" if testing else "EVAL"
    progress(
        "line",
        f"{label} · {' / '.join(split_settings)} · "
        f"{checkpoint} checkpoint, epoch {epoch} · {metric} · {device}",
        stage="testing" if testing else "evaluation",
    )


def train(
    model: nn.Module,
    loaders: Mapping[str, DataLoader[Any]],
    *,
    device: str | torch.device = "cuda",
    epochs: int = 1,
    optimizer: str = "AdamW",
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    optimizer_params: Mapping[str, Any] | None = None,
    loss: str | Callable[[Any, Any], Tensor] = "cross_entropy",
    loss_params: Mapping[str, Any] | None = None,
    scheduler: str | Callable[[torch.optim.Optimizer], LRScheduler] | None = None,
    scheduler_params: Mapping[str, Any] | None = None,
    early_stopping: Mapping[str, Any] | None = None,
    checkpoint: str = "final",
    output_dir: str | Path | None = None,
    progress: Callable[..., None] | None = None,
) -> dict[str, Any]:
    """Train a model and evaluate all splits supplied alongside the required train loader.

    The result contains flat split metrics, runtime timing and ordered split membership
    when the datasets expose sample IDs. The model holds the selected weights. Pass
    an empty or new output directory to persist the result and model state dictionary.
    A progress callback, if supplied, receives an event kind, a label and optional
    keyword details such as stage, completed work and total work.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("pipelines.train requires an initialized torch.nn.Module")
    if not isinstance(loaders, Mapping) or any(
        not isinstance(name, str) or not name.strip() or not isinstance(loader, DataLoader)
        for name, loader in loaders.items()
    ):
        raise TypeError("loaders must map nonempty split names to PyTorch DataLoaders")
    if "train" not in loaders:
        raise ValueError("Training split ('train') is required")
    split_members: dict[str, Any] = {}
    for name, loader in loaders.items():
        ids = getattr(loader.dataset, "sample_ids", None)
        if ids is not None:
            if isinstance(ids, (str, bytes)):
                raise TypeError(f"{name} loader sample_ids must be a sequence of nonempty strings")
            ids = list(ids)
            if any(not isinstance(value, str) or not value for value in ids):
                raise ValueError(f"{name} loader sample_ids must contain nonempty strings")
        split_members[name] = {"sample_ids": ids}
    train_loader = loaders["train"]
    _reject_empty_loader(train_loader, "train")
    _integer(epochs, "epochs")
    if checkpoint not in ("best", "final"):
        raise ValueError("checkpoint must be 'best' or 'final'")
    patience = _early_stopping_patience(early_stopping)
    track_best = checkpoint == "best" or patience is not None
    val_loader = loaders.get("val")
    if track_best:
        if val_loader is None:
            raise ValueError("Validation split ('val') is required for best checkpoint or stopping")
        _reject_empty_loader(val_loader, "val")
    destination = Path(output_dir).expanduser().absolute() if output_dir is not None else None
    if destination is not None and (
        destination.is_symlink()
        or (destination.exists() and (not destination.is_dir() or any(destination.iterdir())))
    ):
        raise FileExistsError(f"Training output directory must be empty: {destination}")

    dev = torch.device(device)
    objective = build_objective(loss, loss_params, dev)
    model.to(dev)
    opt = _build_optimizer(
        model,
        optimizer=optimizer,
        lr=lr,
        weight_decay=weight_decay,
        optimizer_params=optimizer_params,
    )
    sched = _build_scheduler(
        opt, scheduler=scheduler, scheduler_params=scheduler_params, epochs=epochs
    )
    if dev.type == "cuda":
        torch.cuda.reset_peak_memory_stats(dev)

    first_batch_sec: float | None = None
    epoch_durations_sec: list[float] = []
    best_loss = float("inf")
    best_state: dict[str, Any] | None = None
    best_epoch: int | None = None
    bad_epochs = 0
    metrics: dict[str, float | int] = {}
    if progress is not None:
        progress(
            "line",
            f"TRAIN · {type(model).__name__} · {epochs} epochs · batch {train_loader.batch_size} · "
            f"{type(opt).__name__} · base lr {lr:g} · seed {torch.initial_seed()} · {dev}",
            stage="training",
        )
    test_loaders = {
        name: loader for name, loader in loaders.items()
        if name == "test" or name.startswith("test_") or name.endswith("_test")
    }

    for epoch in range(1, epochs + 1):
        if progress is not None:
            progress(
                "phase",
                f"Training · epoch {epoch}/{epochs}",
                completed=epoch - 1,
                total=epochs,
                stage="training",
                epoch=epoch,
            )
        _synchronize(dev)
        epoch_start = time.perf_counter()
        model.train()
        optimizer_steps = 0
        batches = (
            train_loader
            if progress is None
            else _training_batches(train_loader, progress, epoch, epochs)
        )
        for inputs, targets in batches:
            batch_start = None
            if first_batch_sec is None:
                _synchronize(dev)
                batch_start = time.perf_counter()
            targets = objective.prepare_targets(targets, dev)
            if objective.skip_batch(targets, inputs.shape[0]):
                continue
            opt.zero_grad(set_to_none=True)
            batch_loss = objective.train_loss(model(inputs.to(dev)), targets)
            if batch_loss is None:
                continue
            batch_loss.backward()  # type: ignore[no-untyped-call]
            opt.step()
            optimizer_steps += 1
            if batch_start is not None:
                _synchronize(dev)
                first_batch_sec = time.perf_counter() - batch_start
        if optimizer_steps == 0:
            raise ValueError("Training split has no observations for optimizer updates")

        if val_loader is not None:
            if (
                progress is not None
                and not test_loaders
                and checkpoint == "final"
                and epoch == epochs
            ):
                progress("phase", "Evaluating validation split", stage="evaluation")
                _evaluation_settings(
                    progress,
                    {"val": val_loader},
                    testing=False,
                    device=dev,
                    metric=objective.metric_name or "loss",
                    checkpoint=checkpoint,
                    epoch=epoch,
                )
            metrics = objective.evaluate(model, val_loader, "val", dev)
            if track_best:
                val_loss = metrics.get("val_loss")
                if val_loss is None:
                    raise ValueError(
                        "Validation split has no observations for checkpoint selection"
                    )
                if val_loss < best_loss:
                    best_loss = val_loss
                    bad_epochs = 0
                    if checkpoint == "best":
                        best_state = _snapshot_state(model)
                        best_epoch = epoch
                else:
                    bad_epochs += 1

        if sched is not None:
            sched.step()
        _synchronize(dev)
        epoch_durations_sec.append(time.perf_counter() - epoch_start)
        if progress is not None:
            progress(
                "progress",
                f"Training · epoch {epoch}/{epochs} complete",
                completed=epoch,
                total=epochs,
                stage="training",
                epoch=epoch,
            )
        if patience is not None and bad_epochs >= patience:
            break

    actual_epochs = len(epoch_durations_sec)
    termination_reason = "early_stopping" if actual_epochs < epochs else "epoch_budget"
    if best_state is not None:
        model.load_state_dict(best_state)
    if progress is not None and termination_reason == "early_stopping":
        progress(
            "line",
            f"Stopped after {actual_epochs}/{epochs} epochs · early stopping",
            stage="training",
        )
    test_splits_completed = 0
    selected_epoch = best_epoch if best_epoch is not None else actual_epochs
    for name, loader in loaders.items():
        if name == "train" or (name == "val" and best_state is None):
            continue
        testing = name in test_loaders
        if progress is not None and testing:
            if test_splits_completed == 0:
                _evaluation_settings(
                    progress,
                    test_loaders,
                    testing=True,
                    device=dev,
                    metric=objective.metric_name or "loss",
                    checkpoint=checkpoint,
                    epoch=selected_epoch,
                )
            progress(
                "phase",
                f"Testing · {name}",
                completed=test_splits_completed,
                total=len(test_loaders),
                stage="testing",
            )
        elif progress is not None and name == "val" and not test_loaders:
            progress("phase", "Evaluating validation split", stage="evaluation")
            _evaluation_settings(
                progress,
                {"val": loader},
                testing=False,
                device=dev,
                metric=objective.metric_name or "loss",
                checkpoint=checkpoint,
                epoch=selected_epoch,
            )
        metrics.update(objective.evaluate(model, loader, name, dev))
        if progress is not None and testing:
            test_splits_completed += 1
            progress(
                "progress",
                f"Test complete · {name}",
                completed=test_splits_completed,
                total=len(test_loaders),
                stage="testing",
            )

    result = {
        "metrics": metrics,
        "timing": {
            "first_batch_sec": first_batch_sec,
            "epoch_durations_sec": epoch_durations_sec,
            "termination_reason": termination_reason,
            "peak_memory_mb": (
                torch.cuda.max_memory_allocated(dev) / (1024**2) if dev.type == "cuda" else None
            ),
        },
        "split_manifest": {"splits": split_members},
    }
    manifest_path = (
        write_training_run(destination, result, _snapshot_state(model), str(dev), checkpoint)
        if destination is not None
        else None
    )
    return {"model": model, **result, "manifest_path": manifest_path}
