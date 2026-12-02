"""Canonical complex-valued RF-CRATE model implementation."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from einops import repeat
from einops.layers.torch import Rearrange
from torch import nn

from octosense.models._task_head import (
    TargetSchema,
    resolve_task_head_spec,
    split_structured_outputs,
)
from octosense.models._tensor import apply_tensor_layer
from octosense.models.boundary import BoundaryBackedModel


def _pair(value: int | tuple[int, int]) -> tuple[int, int]:
    return value if isinstance(value, tuple) else (int(value), int(value))


def _complex_unitary_initialization(weight: torch.Tensor) -> None:
    rows, cols = weight.shape
    size = min(rows, cols)
    q = torch.randn(size, size, dtype=torch.cfloat, device=weight.device)
    unitary, _ = torch.linalg.qr(q)
    with torch.no_grad():
        weight.zero_()
        weight[:size, :size] = unitary


class CReLU(nn.Module):
    """Complex ReLU applying ReLU independently to real and imaginary components."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.complex(F.relu(value.real), F.relu(value.imag))


class ComplexLayerNorm(nn.Module):
    """LayerNorm over real and imaginary branches."""

    def __init__(self, normalized_shape: int, eps: float = 1e-5) -> None:
        super().__init__()
        self.real_norm = nn.LayerNorm(normalized_shape, eps=eps)
        self.imag_norm = nn.LayerNorm(normalized_shape, eps=eps)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return torch.complex(self.real_norm(value.real), self.imag_norm(value.imag))


class ComplexSoftmax(nn.Module):
    """Normalize complex magnitudes with softmax while preserving element phases."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        self.dim = int(dim)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        magnitude = torch.softmax(value.abs(), dim=self.dim)
        return torch.polar(magnitude, torch.angle(value))


class ComplexDropout(nn.Module):
    """Apply independent dropout masks to real and imaginary tensor components."""

    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = float(p)

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return value
        return torch.complex(
            F.dropout(value.real, self.p, self.training),
            F.dropout(value.imag, self.p, self.training),
        )


class PreNorm(nn.Module):
    """Normalize complex features before invoking a wrapped module."""

    def __init__(self, dim: int, fn: nn.Module) -> None:
        super().__init__()
        self.norm = ComplexLayerNorm(dim)
        self.fn = fn

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return apply_tensor_layer(self.fn, self.norm(value))


class Attention(nn.Module):
    """Compute Hermitian attention from shared complex token projections."""

    def __init__(
        self,
        dim: int,
        *,
        heads: int,
        dim_head: int,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        inner_dim = dim_head * heads
        self.heads = int(heads)
        self.scale = dim_head**-0.5
        self.attend = ComplexSoftmax(dim=-1)
        self.dropout = ComplexDropout(dropout)
        self.qkv = nn.Linear(dim, inner_dim, bias=False, dtype=torch.cfloat)
        self.to_out = (
            nn.Sequential(
                nn.Linear(inner_dim, dim, dtype=torch.cfloat),
                ComplexDropout(dropout),
            )
            if not (heads == 1 and dim_head == dim)
            else nn.Identity()
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        projected = self.qkv(value)
        projected = projected.reshape(
            projected.shape[0],
            projected.shape[1],
            self.heads,
            projected.shape[-1] // self.heads,
        ).permute(0, 2, 1, 3)
        dots = torch.matmul(projected, projected.transpose(-1, -2).conj()) * self.scale
        attention = self.dropout(self.attend(dots))
        out = torch.matmul(attention, projected)
        out = out.permute(0, 2, 1, 3).reshape(value.shape[0], value.shape[1], -1)
        return apply_tensor_layer(self.to_out, out)


class FeedForward(nn.Module):
    """Apply a trainable complex gradient-style update with shrinkage and activation."""

    def __init__(
        self,
        dim: int,
        *,
        init_step_size: float = 0.1,
        init_lambd: float = 0.1,
        relu_type: str = "crelu",
    ) -> None:
        super().__init__()
        if relu_type != "crelu":
            raise ValueError("RF-CRATE currently supports relu_type='crelu'.")
        self.weight = nn.Parameter(torch.randn((dim, dim), dtype=torch.cfloat))
        _complex_unitary_initialization(self.weight)
        self.step_size = nn.Parameter(torch.tensor(float(init_step_size), dtype=torch.float32))
        self.lambd = nn.Parameter(torch.tensor(float(init_lambd), dtype=torch.float32))
        self.relu = CReLU()

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        step_size = F.softplus(self.step_size)
        lambd = F.softplus(self.lambd)
        projected = F.linear(value, self.weight, bias=None)
        grad_update = step_size * projected - step_size * lambd
        return apply_tensor_layer(self.relu, value + grad_update)


class Transformer(nn.Module):
    """Stack residual complex attention and gradient-style feed-forward layers."""

    def __init__(
        self,
        *,
        dim: int,
        depth: int,
        heads: int,
        dim_head: int,
        dropout: float = 0.0,
        init_step_size: float = 0.1,
        relu_type: str = "crelu",
        feedforward: str = "type1",
    ) -> None:
        super().__init__()
        if feedforward != "type1":
            raise ValueError("RF-CRATE currently supports feedforward='type1'.")
        self.layers = nn.ModuleList(
            [
                nn.ModuleList(
                    [
                        PreNorm(
                            dim,
                            Attention(
                                dim,
                                heads=heads,
                                dim_head=dim_head,
                                dropout=dropout,
                            ),
                        ),
                        PreNorm(
                            dim,
                            FeedForward(
                                dim,
                                init_step_size=init_step_size,
                                relu_type=relu_type,
                            ),
                        ),
                    ]
                )
                for _ in range(depth)
            ]
        )

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        for block in self.layers:
            if not isinstance(block, nn.ModuleList):
                raise TypeError("RF-CRATE transformer blocks must be ModuleList instances")
            attention, feed_forward = block
            value = feed_forward(attention(value) + value)
        return value


class ComplexMagnitude(nn.Module):
    """Convert complex values to nonnegative real magnitudes."""

    def forward(self, value: torch.Tensor) -> torch.Tensor:
        return value.abs()


class RFCRateEncoder(nn.Module):
    """Complex-valued Vision Transformer backbone for RF-CRATE."""

    def __init__(
        self,
        *,
        image_size: tuple[int, int],
        patch_size: tuple[int, int],
        in_channels: int,
        num_outputs: int,
        dim: int = 576,
        depth: int = 12,
        heads: int = 12,
        feedforward: str = "type1",
        relu_type: str = "crelu",
        patch_embedding_method: str = "conv_patch",
        mlp_head_type: str = "crate_version",
        output_type: str = "magnitude",
    ) -> None:
        super().__init__()
        image_height, image_width = _pair(image_size)
        patch_height, patch_width = _pair(patch_size)
        if image_height % patch_height or image_width % patch_width:
            raise ValueError("RF-CRATE image_size must be divisible by patch_size.")
        if patch_embedding_method != "conv_patch":
            raise ValueError("RF-CRATE currently supports patch_embedding_method='conv_patch'.")
        if mlp_head_type != "crate_version":
            raise ValueError("RF-CRATE currently supports mlp_head_type='crate_version'.")
        if output_type != "magnitude":
            raise ValueError("RF-CRATE currently supports output_type='magnitude'.")

        num_patches = (image_height // patch_height) * (image_width // patch_width)
        self.to_patch_embedding = nn.Sequential(
            nn.Conv2d(
                in_channels,
                dim,
                kernel_size=(patch_height, patch_width),
                stride=(patch_height, patch_width),
                dtype=torch.cfloat,
            ),
            Rearrange("b c h w -> b (h w) c", c=dim),
            ComplexLayerNorm(dim),
        )
        self.pos_embedding = nn.Parameter(
            torch.randn((1, num_patches + 1, dim), dtype=torch.cfloat)
        )
        self.cls_token = nn.Parameter(torch.randn((1, 1, dim), dtype=torch.cfloat))
        self.dropout = ComplexDropout(0.0)
        self.transformer = Transformer(
            dim=dim,
            depth=depth,
            heads=heads,
            dim_head=dim // heads,
            dropout=0.0,
            feedforward=feedforward,
            relu_type=relu_type,
        )
        self.mlp_head = nn.Sequential(
            ComplexLayerNorm(dim),
            nn.Linear(dim, num_outputs, dtype=torch.cfloat),
            ComplexMagnitude(),
        )

    def forward(self, value: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        value = self.to_patch_embedding(value)
        batch_size, num_tokens, _ = value.shape
        cls_tokens = repeat(self.cls_token, "1 1 d -> b 1 d", b=batch_size)
        value = torch.cat((cls_tokens, value), dim=1)
        value = value + self.pos_embedding[:, : num_tokens + 1]
        value = self.dropout(value)
        feature_pre = self.transformer(value)
        feature_last = feature_pre[:, 0]
        return self.mlp_head(feature_last), feature_pre


@dataclass(frozen=True)
class RFCRateTrainingOutput:
    """Training-facing RF-CRATE output with predictions plus auxiliary tensors."""

    predictions: torch.Tensor | dict[str, torch.Tensor]
    auxiliary: dict[str, torch.Tensor]


class RFCRateModel(BoundaryBackedModel):
    """Canonical complex-valued RF-CRATE architecture for ``BCHW`` complex inputs.

    Supports both classification logits (``num_classes``) and structured regression
    (``target_schema`` / pose shorthands).

    Note:
        ``output_type="magnitude"`` applies ``ComplexMagnitude()`` at the output head,
        so all emitted predictions (including structured ``target_schema`` heads) are
        non-negative real magnitudes.
    """

    boundary_model_id = "rf_crate"

    def __init__(
        self,
        *,
        in_channels: int,
        image_size: tuple[int, int],
        patch_size: tuple[int, int] = (16, 16),
        num_classes: int | None = None,
        target_schema: Mapping[str, Sequence[int]] | None = None,
        num_joints: int | None = None,
        joint_dims: int | None = None,
        predict_bbox: bool | None = None,
        num_keypoints: int | None = None,
        keypoint_dims: int | None = None,
        ssr: bool = True,
        ssr_lambda: float = 5.0,
        num_subspace: int = 12,
        feature_dim: int = 576,
        relu_type: str = "crelu",
        feedforward: str = "type1",
        patch_embedding_method: str = "conv_patch",
        mlp_head_type: str = "crate_version",
        output_type: str = "magnitude",
    ) -> None:
        in_channels = int(in_channels)
        image_h, image_w = _pair(image_size)
        patch_h, patch_w = _pair(patch_size)
        feature_dim = int(feature_dim)
        num_subspace = int(num_subspace)
        if in_channels <= 0 or image_h <= 0 or image_w <= 0 or patch_h <= 0 or patch_w <= 0:
            raise ValueError("RFCRateModel channel, image_size, and patch_size dims must be > 0")
        if feature_dim <= 0 or num_subspace <= 0 or feature_dim % num_subspace != 0:
            raise ValueError(
                "RFCRateModel feature_dim must be positive and divisible by num_subspace"
            )

        resolved_classes, resolved_schema, out_dim = resolve_task_head_spec(
            num_classes=num_classes,
            target_schema=target_schema,
            num_joints=num_joints,
            joint_dims=joint_dims,
            predict_bbox=predict_bbox,
            num_keypoints=num_keypoints,
            keypoint_dims=keypoint_dims,
            owner="RFCRateModel",
        )
        entry_overrides: dict[str, object] = {
            "in_channels": in_channels,
            "image_size": (image_h, image_w),
            "patch_size": (patch_h, patch_w),
            "ssr": bool(ssr),
            "ssr_lambda": float(ssr_lambda),
            "num_subspace": num_subspace,
            "feature_dim": feature_dim,
            "relu_type": str(relu_type),
            "feedforward": str(feedforward),
            "patch_embedding_method": str(patch_embedding_method),
            "mlp_head_type": str(mlp_head_type),
            "output_type": str(output_type),
        }
        if resolved_schema is not None:
            entry_overrides["target_schema"] = resolved_schema
        else:
            entry_overrides["num_classes"] = resolved_classes

        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=entry_overrides,
        )
        self.in_channels = in_channels
        self.image_size = (image_h, image_w)
        self.patch_size = (patch_h, patch_w)
        self.num_classes: int | None = resolved_classes
        self.target_schema: TargetSchema | None = resolved_schema
        self.ssr = bool(ssr)
        self.ssr_lambda = float(ssr_lambda)
        self.num_subspace = num_subspace
        self.feature_dim = feature_dim
        self.rfcrate_config = {
            "relu_type": str(relu_type),
            "feedforward": str(feedforward),
            "patch_embedding_method": str(patch_embedding_method),
            "mlp_head_type": str(mlp_head_type),
            "output_type": str(output_type),
        }
        self.rfcrate = RFCRateEncoder(
            image_size=self.image_size,
            patch_size=self.patch_size,
            in_channels=in_channels,
            num_outputs=out_dim,
            dim=feature_dim,
            depth=12,
            heads=num_subspace,
            feedforward=str(feedforward),
            relu_type=str(relu_type),
            patch_embedding_method=str(patch_embedding_method),
            mlp_head_type=str(mlp_head_type),
            output_type=str(output_type),
        )

    def _validate_input(self, value: torch.Tensor) -> torch.Tensor:
        if not torch.is_complex(value):
            raise TypeError("RFCRateModel expects a complex BCHW tensor.")
        if value.ndim != 4:
            raise ValueError(
                f"RFCRateModel expects a BCHW batch tensor, got shape {tuple(value.shape)}"
            )
        expected_shape = (self.in_channels, *self.image_size)
        if tuple(value.shape[1:]) != expected_shape:
            raise ValueError(
                f"RFCRateModel expects BCHW sample shape {expected_shape}, "
                f"got {tuple(value.shape[1:])}."
            )
        return value.to(torch.cfloat)

    def forward(
        self, x: torch.Tensor, *, return_training_output: bool = False
    ) -> torch.Tensor | dict[str, torch.Tensor] | RFCRateTrainingOutput:
        """Encode complex BCHW inputs into logits or structured predictions."""
        flat, feature_pre = self.rfcrate(self._validate_input(x))
        predictions: torch.Tensor | dict[str, torch.Tensor]
        if self.target_schema is not None:
            predictions = split_structured_outputs(flat, self.target_schema)
        else:
            predictions = flat
        if return_training_output:
            return RFCRateTrainingOutput(
                predictions=predictions,
                auxiliary={"rfcrate_feature_pre": feature_pre},
            )
        return predictions


__all__ = [
    "Attention",
    "CReLU",
    "ComplexDropout",
    "ComplexLayerNorm",
    "ComplexMagnitude",
    "ComplexSoftmax",
    "FeedForward",
    "PreNorm",
    "RFCRateEncoder",
    "RFCRateModel",
    "RFCRateTrainingOutput",
    "Transformer",
]
