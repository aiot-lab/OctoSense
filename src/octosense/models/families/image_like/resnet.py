"""ResNet18 image-like family implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import cast

import torch
from torch import nn

from octosense.models._task_head import (
    TargetSchema,
    resolve_task_head_spec,
    split_structured_outputs,
)
from octosense.models._vision import linear_inputs, replace_input_conv, resnet18
from octosense.models.boundary import BoundaryBackedModel
from octosense.models.weights.loaders import resolve_factory_weights


class ResNet18(BoundaryBackedModel):
    """Canonical ResNet18 supporting classification logits or structured regression heads."""

    boundary_model_id = "resnet18"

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
        weights_id: str | None = None,
    ) -> None:
        """Resolve the ResNet18 boundary and replace its input and task-output layers.

        Args:
            in_channels (int): Number of input channels expected by ``conv1``.
            num_classes (int | None): Number of output classification logits (mutually exclusive
                with ``target_schema`` and pose shorthands).
            target_schema (Mapping[str, Sequence[int]] | None): Structured output schema such as
                ``{"joints": (14, 2)}`` or ``{"joints": (14, 2), "bbox": (4,)}``.
            num_joints (int | None): Shorthand joint count normalized into ``target_schema``.
            joint_dims (int | None): Shorthand coordinate count per joint (default ``2``).
            predict_bbox (bool | None): Shorthand flag adding ``"bbox": (4,)`` to ``target_schema``.
            num_keypoints (int | None): Shorthand keypoint count normalized into ``target_schema``.
            keypoint_dims (int | None): Shorthand coordinate count per keypoint (default ``2``).
            weights_id (str | None): Explicit registered pretrained-weight identifier. ``None``
                keeps random initialization.
        """
        in_channels = int(in_channels)
        if in_channels <= 0:
            raise ValueError(f"ResNet18 in_channels must be positive, got {in_channels}")
        resolved_classes, resolved_schema, out_dim = resolve_task_head_spec(
            num_classes=num_classes,
            target_schema=target_schema,
            num_joints=num_joints,
            joint_dims=joint_dims,
            predict_bbox=predict_bbox,
            num_keypoints=num_keypoints,
            keypoint_dims=keypoint_dims,
            owner="ResNet18",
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
        weights = resolve_factory_weights("resnet18", weights_id=weights_id)
        model = resnet18(weights=weights)
        self.in_channels = in_channels
        self.num_classes: int | None = resolved_classes
        self.target_schema: TargetSchema | None = resolved_schema
        self.weights_id = weights_id

        if in_channels != 3:
            replace_input_conv(model, "conv1", in_channels)

        model.fc = nn.Linear(linear_inputs(model, "fc"), out_dim)
        self.model = model

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        """Apply the wrapped torchvision ResNet18 to a channel-first batch.

        Args:
            x (Tensor): Real tensor shaped ``(batch, in_channels, height, width)`` with
                dtype and device compatible with the model parameters. No axis alignment,
                complex-to-real conversion, or metadata processing occurs here.

        Returns:
            Tensor | dict[str, Tensor]: Unnormalized logits shaped ``(batch, num_classes)`` for
            classification, or structured output tensors matching ``target_schema``.
        """
        flat = cast(torch.Tensor, self.model(x))
        if self.target_schema is not None:
            return split_structured_outputs(flat, self.target_schema)
        return flat
