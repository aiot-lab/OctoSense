"""Canonical 1D ResNet18 implementation for BCL (channel, time) sequences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import torch
from torch import nn

from octosense.models._task_head import (
    TargetSchema,
    resolve_task_head_spec,
    split_structured_outputs,
)
from octosense.models._tensor import apply_tensor_layer
from octosense.models.boundary import BoundaryBackedModel


class BasicBlock1D(nn.Module):
    """Apply two temporal convolutions with a projected or identity residual branch."""

    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv1d(inplanes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm1d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv1d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(planes)
        self.downsample = downsample

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        residual = value
        value = self.relu(self.bn1(self.conv1(value)))
        value = self.bn2(self.conv2(value))
        if self.downsample is not None:
            residual = self.downsample(residual)
        return apply_tensor_layer(self.relu, value + residual)


class ResNet1D(BoundaryBackedModel):
    """Clean 1D ResNet18 backbone over ``(batch, channel, time)`` inputs."""

    boundary_model_id = "resnet1d"

    def __init__(
        self,
        in_channels: int,
        num_classes: int | None = None,
        *,
        target_schema: Mapping[str, Sequence[int]] | None = None,
        num_joints: int | None = None,
        joint_dims: int | None = None,
        predict_bbox: bool | None = None,
        num_keypoints: int | None = None,
        keypoint_dims: int | None = None,
    ) -> None:
        """Construct a clean 1D ResNet18 with active residual stages and a task head.

        Args:
            in_channels (int): Number of input channels expected along the channel axis.
            num_classes (int | None): Number of classification logits (mutually exclusive
                with ``target_schema`` and pose shorthands).
            target_schema (Mapping[str, Sequence[int]] | None): Structured output schema.
            num_joints (int | None): Shorthand joint count normalized into ``target_schema``.
            joint_dims (int | None): Shorthand coordinate count per joint (default ``2``).
            predict_bbox (bool | None): Shorthand flag adding ``"bbox": (4,)``.
            num_keypoints (int | None): Shorthand keypoint count normalized into ``target_schema``.
            keypoint_dims (int | None): Shorthand coordinate count per keypoint (default ``2``).
        """
        in_channels = int(in_channels)
        if in_channels <= 0:
            raise ValueError(f"ResNet1D in_channels must be positive, got {in_channels}")
        resolved_classes, resolved_schema, out_dim = resolve_task_head_spec(
            num_classes=num_classes,
            target_schema=target_schema,
            num_joints=num_joints,
            joint_dims=joint_dims,
            predict_bbox=predict_bbox,
            num_keypoints=num_keypoints,
            keypoint_dims=keypoint_dims,
            owner="ResNet1D",
        )
        entry_overrides: dict[str, object] = {"in_channels": in_channels}
        if resolved_schema is not None:
            entry_overrides["target_schema"] = resolved_schema
        else:
            entry_overrides["num_classes"] = resolved_classes

        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=entry_overrides,
        )
        self.in_channels = in_channels
        self.num_classes: int | None = resolved_classes
        self.target_schema: TargetSchema | None = resolved_schema

        self.inplanes = 128
        self.conv1 = nn.Conv1d(in_channels, 128, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(128, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, out_dim)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )
        layers: list[nn.Module] = [BasicBlock1D(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers.extend(BasicBlock1D(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, value: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        """Compute task predictions from an aligned real ``(batch, channel, time)`` tensor."""
        value = self.maxpool(self.relu(self.bn1(self.conv1(value))))
        value = self.layer1(value)
        value = self.layer2(value)
        value = self.layer3(value)
        value = self.layer4(value)
        flat = apply_tensor_layer(self.fc, self.avg_pool(value).flatten(1))
        if self.target_schema is not None:
            return split_structured_outputs(flat, self.target_schema)
        return flat


__all__ = ["BasicBlock1D", "ResNet1D"]
