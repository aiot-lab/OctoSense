"""Training losses and per-observation evaluation for the component trainer."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import partial
from typing import Any

import torch
from torch import Tensor, nn
from torch.utils.data import DataLoader

_INTEGER_DTYPES = {torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64}


@dataclass(frozen=True)
class _BatchScore:
    loss_sum: float
    loss_count: float
    count: int
    metric_sum: float = 0.0


def _finite_scalar_loss(value: Tensor) -> Tensor:
    if not isinstance(value, Tensor) or value.ndim != 0:
        raise ValueError("Training and evaluation loss must be a scalar tensor")
    if not value.isfinite():
        raise ValueError("Loss contains a non-finite observation")
    return value


def _tensor_field(value: Any, key: str, owner: str) -> Tensor:
    if isinstance(value, Mapping):
        if key not in value:
            raise KeyError(f"{owner} mapping must contain {key!r}")
        value = value[key]
    if not isinstance(value, Tensor):
        raise TypeError(f"{owner} must provide a tensor for {key!r}")
    return value


def _move_targets(value: Any, device: torch.device) -> Any:
    if isinstance(value, Tensor):
        return value.to(device)
    if isinstance(value, Mapping):
        return {key: _move_targets(item, device) for key, item in value.items()}
    if isinstance(value, tuple):
        return tuple(_move_targets(item, device) for item in value)
    if isinstance(value, list):
        return [_move_targets(item, device) for item in value]
    return value


def _check_regression(pred: Tensor, target: Tensor) -> None:
    if pred.shape != target.shape:
        raise ValueError("Regression predictions and targets must have identical shapes")
    if not pred.isfinite().all() or not target.isfinite().all():
        raise ValueError("Regression predictions or targets contain a non-finite observation")


def _reduction(params: Mapping[str, Any]) -> str:
    if "size_average" in params or "reduce" in params:
        raise ValueError("Use loss reduction='mean' or 'sum'")
    reduction = params.get("reduction", "mean")
    if not isinstance(reduction, str) or reduction not in ("mean", "sum"):
        raise ValueError("Loss reduction must be 'mean' or 'sum'")
    return reduction


class _Objective:
    metric_name: str | None = None

    def prepare_targets(self, value: Any, device: torch.device) -> Any:
        return _move_targets(value, device)

    def skip_batch(self, targets: Any, batch_size: int) -> bool:
        return False

    def train_loss(self, prediction: Any, targets: Any) -> Tensor | None:
        raise NotImplementedError

    def score(self, prediction: Any, targets: Any, batch_size: int) -> _BatchScore:
        raise NotImplementedError

    @torch.no_grad()
    def evaluate(
        self, model: nn.Module, loader: DataLoader[Any], split: str, device: torch.device
    ) -> dict[str, float | int]:
        model.eval()
        loss_sum = loss_count = metric_sum = 0.0
        count = batches = samples = 0
        for inputs, targets in loader:
            batch_size = inputs.shape[0]
            score = self.score(
                model(inputs.to(device)), self.prepare_targets(targets, device), batch_size
            )
            loss_sum += score.loss_sum
            loss_count += score.loss_count
            metric_sum += score.metric_sum
            count += score.count
            batches += 1
            samples += batch_size
        result: dict[str, float | int] = {
            f"{split}_batches": batches,
            f"{split}_samples": samples,
            f"{split}_count": count,
        }
        if loss_count:
            value = loss_sum / loss_count
            if not math.isfinite(value):
                raise ValueError(f"Evaluation loss for split {split!r} is non-finite")
            result[f"{split}_loss"] = value
        if self.metric_name is not None and count:
            value = metric_sum / count
            if not math.isfinite(value):
                raise ValueError(f"Evaluation metric for split {split!r} is non-finite")
            result[f"{split}_{self.metric_name}"] = value
        return result


class _CrossEntropy(_Objective):
    metric_name = "accuracy"

    def __init__(self, params: Mapping[str, Any], device: torch.device) -> None:
        _reduction(params)
        self.train_criterion = nn.CrossEntropyLoss(**params).to(device)
        self.sum_criterion = nn.CrossEntropyLoss(**{**params, "reduction": "sum"}).to(device)
        weight = self.train_criterion.weight
        if weight is not None and (
            weight.ndim != 1 or not weight.isfinite().all() or (weight < 0).any()
        ):
            raise ValueError("Classification weights must be a vector of nonnegative finite values")
        self.ignore_index = self.train_criterion.ignore_index

    def prepare_targets(self, value: Any, device: torch.device) -> Tensor:
        if not isinstance(value, Tensor):
            raise TypeError("Classification targets must be a tensor of indices or probabilities")
        return value.to(device)

    def skip_batch(self, targets: Tensor, batch_size: int) -> bool:
        # Do not run a wholly ignored classification batch through stateful model layers.
        return (
            targets.dtype in _INTEGER_DTYPES
            and targets.shape in ((batch_size,), (batch_size, 1))
            and batch_size > 0
            and not bool((targets.long() != self.ignore_index).any())
        )

    def _inputs(self, prediction: Any, targets: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        logits = _tensor_field(prediction, "logits", "Classification prediction")
        if logits.ndim < 2 or logits.shape[1] == 0:
            raise ValueError("Classification logits require a batch and a nonempty class dimension")
        if not logits.isfinite().all():
            raise ValueError("Classification logits contain a non-finite observation")
        if targets.shape == logits.shape and targets.is_floating_point():
            if self.ignore_index >= 0:
                raise ValueError("A class ignore_index cannot be applied to probability targets")
            totals = targets.sum(dim=1)
            if (targets < 0).any() or not torch.allclose(totals, torch.ones_like(totals)):
                raise ValueError("Classification probabilities must be nonnegative and sum to one")
            return logits, targets, targets.argmax(dim=1)
        if logits.ndim == 2 and targets.shape == (logits.shape[0], 1):
            targets = targets.squeeze(1)
        if targets.shape != (logits.shape[0], *logits.shape[2:]):
            raise ValueError("Class index targets must have one index per prediction")
        if targets.dtype not in _INTEGER_DTYPES:
            raise TypeError("Class index targets must have integer dtype")
        targets = targets.long()
        invalid = ((targets < 0) | (targets >= logits.shape[1])) & (targets != self.ignore_index)
        if invalid.any():
            raise ValueError("Classification target contains an out-of-range class index")
        return logits, targets, targets

    def train_loss(self, prediction: Any, targets: Tensor) -> Tensor | None:
        logits, targets, labels = self._inputs(prediction, targets)
        if not bool((labels != self.ignore_index).any()):
            return None
        return _finite_scalar_loss(self.train_criterion(logits, targets))

    def score(self, prediction: Any, targets: Tensor, batch_size: int) -> _BatchScore:
        logits, targets, labels = self._inputs(prediction, targets)
        valid = labels != self.ignore_index
        count = int(valid.sum())
        correct = int(((logits.argmax(dim=1) == labels) & valid).sum())
        weight = self.sum_criterion.weight
        loss_count = (
            float(weight[labels[valid]].sum())
            if weight is not None and not targets.is_floating_point()
            else float(count)
        )
        loss_sum = float(_finite_scalar_loss(self.sum_criterion(logits, targets))) if count else 0.0
        return _BatchScore(loss_sum, loss_count, count, correct)


class _BoneLoss(_Objective):
    metric_name = "mpjpe"

    def __init__(self, params: Mapping[str, Any], device: torch.device) -> None:
        if "bones" not in params:
            raise ValueError("bone_loss requires explicit loss_params['bones']")
        if set(params) != {"bones"}:
            raise ValueError(f"Unsupported bone_loss parameters: {sorted(set(params) - {'bones'})}")
        bones = torch.as_tensor(params["bones"])
        if (
            bones.ndim != 2
            or bones.shape[1] != 2
            or bones.shape[0] < 1
            or bones.dtype not in _INTEGER_DTYPES
            or (bones < 0).any()
        ):
            raise ValueError("bone_loss bones must be nonnegative integer pairs with shape (N, 2)")
        self.max_joint = int(bones.max())
        self.bones = bones.to(device=device, dtype=torch.long)

    def prepare_targets(self, value: Any, device: torch.device) -> Tensor:
        return _tensor_field(value, "joints", "Pose target").to(device)

    def _compare(self, prediction: Any, target: Tensor) -> tuple[Tensor, Tensor]:
        pred = _tensor_field(prediction, "joints", "Pose prediction")
        _check_regression(pred, target)
        if pred.ndim != 3 or pred.shape[-1] == 0:
            raise ValueError("Pose joints must have shape (batch, joints, coordinates)")
        if self.max_joint >= pred.shape[1]:
            raise ValueError("bone_loss includes an index outside the predicted joint axis")
        src, dst = self.bones.unbind(dim=1)
        pred_length = torch.linalg.vector_norm(pred[:, src] - pred[:, dst], dim=-1)
        true_length = torch.linalg.vector_norm(target[:, src] - target[:, dst], dim=-1)
        delta = pred - target
        loss = (pred_length - true_length).square().mean() + delta.square().mean()
        return _finite_scalar_loss(loss), delta

    def train_loss(self, prediction: Any, targets: Tensor) -> Tensor:
        loss, _ = self._compare(prediction, targets)
        return loss

    def score(self, prediction: Any, targets: Tensor, batch_size: int) -> _BatchScore:
        loss, delta = self._compare(prediction, targets)
        joint_errors = torch.linalg.vector_norm(delta, dim=-1)
        return _BatchScore(
            float(loss) * batch_size, batch_size, joint_errors.numel(), float(joint_errors.sum())
        )


class _CallableLoss(_Objective):
    def __init__(self, criterion: Callable[[Any, Any], Tensor]) -> None:
        self.criterion = criterion
        fn = criterion.func if isinstance(criterion, partial) else criterion
        options = (criterion.keywords or {}) if isinstance(criterion, partial) else {}
        self.reduction = _reduction(
            {"reduction": getattr(criterion, "reduction", "mean"), **options}
        )
        self.elementwise = isinstance(criterion, (nn.MSELoss, nn.L1Loss)) or fn in (
            nn.functional.mse_loss,
            nn.functional.l1_loss,
        )

    def train_loss(self, prediction: Any, targets: Any) -> Tensor:
        if self.elementwise:
            if not isinstance(prediction, Tensor) or not isinstance(targets, Tensor):
                raise TypeError("Elementwise regression requires tensor predictions and targets")
            _check_regression(prediction, targets)
        elif isinstance(prediction, Tensor) and not prediction.isfinite().all():
            raise ValueError("Model predictions contain a non-finite observation")
        return _finite_scalar_loss(self.criterion(prediction, targets))

    def score(self, prediction: Any, targets: Any, batch_size: int) -> _BatchScore:
        loss = self.train_loss(prediction, targets)
        count = targets.numel() if self.elementwise else batch_size
        return _BatchScore(float(loss) * (count if self.reduction == "mean" else 1), count, count)


def build_objective(
    loss: str | Callable[[Any, Any], Tensor],
    params: Mapping[str, Any] | None,
    device: torch.device,
) -> _Objective:
    config = dict(params or {})
    if callable(loss):
        if config:
            raise ValueError("Configure loss parameters in the callable itself")
        return _CallableLoss(loss.to(device) if isinstance(loss, nn.Module) else loss)
    name = loss.strip().lower()
    if name == "cross_entropy":
        return _CrossEntropy(config, device)
    if name == "bone_loss":
        return _BoneLoss(config, device)
    if name in {"mse", "l1"}:
        _reduction(config)
        criterion = nn.MSELoss if name == "mse" else nn.L1Loss
        return _CallableLoss(criterion(**config).to(device))
    raise ValueError(f"Unsupported loss {loss!r}")
