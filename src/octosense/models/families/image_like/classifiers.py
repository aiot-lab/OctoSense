"""Image-like classification families used by canonical model IDs."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from octosense.models._tensor import apply_tensor_layer
from octosense.models._vision import densenet121, linear_inputs, replace_input_conv
from octosense.models.boundary import BoundaryBackedModel


class _DeterministicAdaptiveAvgPool2d(nn.Module):
    """Parameterless 2D adaptive average pooling with deterministic CUDA backward."""

    def __init__(self, output_size: tuple[int, int] = (6, 6)) -> None:
        super().__init__()
        out_h, out_w = int(output_size[0]), int(output_size[1])
        if out_h <= 0 or out_w <= 0:
            raise ValueError(
                "_DeterministicAdaptiveAvgPool2d output_size must be positive, "
                f"got {(out_h, out_w)}"
            )
        self.output_size = (out_h, out_w)

    @staticmethod
    def _separable_deterministic_pool(
        x: torch.Tensor, output_size: tuple[int, int]
    ) -> torch.Tensor:
        out_h, out_w = output_size
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if h == out_h:
            h_pooled = x
        else:
            h_pooled = torch.stack(
                [
                    x[..., (i * h) // out_h : ((i + 1) * h + out_h - 1) // out_h, :].mean(dim=-2)
                    for i in range(out_h)
                ],
                dim=-2,
            )
        if w == out_w:
            return h_pooled
        return torch.stack(
            [
                h_pooled[..., (j * w) // out_w : ((j + 1) * w + out_w - 1) // out_w].mean(dim=-1)
                for j in range(out_w)
            ],
            dim=-1,
        )

    @classmethod
    def _deterministic_pool(cls, x: torch.Tensor, output_size: tuple[int, int]) -> torch.Tensor:
        out_h, out_w = output_size
        h, w = int(x.shape[-2]), int(x.shape[-1])
        if h > 0 and w > 0 and h % out_h == 0 and w % out_w == 0:
            kernel_size = (h // out_h, w // out_w)
            return F.avg_pool2d(x, kernel_size=kernel_size, stride=kernel_size)
        return cls._separable_deterministic_pool(x, output_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not (
            x.is_cuda
            and torch.are_deterministic_algorithms_enabled()
            and torch.is_grad_enabled()
            and x.requires_grad
        ):
            return F.adaptive_avg_pool2d(x, self.output_size)
        return self._deterministic_pool(x, self.output_size)

    def extra_repr(self) -> str:
        return f"output_size={self.output_size}"


class DenseNetClassifier(BoundaryBackedModel):
    """DenseNet-121 classification head behind canonical ``densenet``."""

    boundary_model_id = "densenet"

    def __init__(self, *, in_channels: int, num_classes: int) -> None:
        """Construct DenseNet-121 with a channel-adapted stem and classification head.

        Args:
            in_channels (int): Number of channels or features expected by the model input
                projection.
            num_classes (int): Number of output classification logits.
        """
        in_channels = int(in_channels)
        num_classes = int(num_classes)
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={"in_channels": in_channels, "num_classes": num_classes},
        )
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.backbone = densenet121(weights=None)
        replace_input_conv(self.backbone, "features.conv0", self.in_channels)
        self.backbone.classifier = nn.Linear(
            linear_inputs(self.backbone, "classifier"), self.num_classes
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify real channel-first feature maps with DenseNet-121.

        Args:
            x (Tensor): Real BCHW tensor with ``in_channels`` channels. Values are cast
                to float32; channel order and metadata must be resolved before entry.

        Returns:
            Tensor: Unnormalized logits shaped ``(batch, num_classes)``.

        Raises:
            ValueError: The input is not rank four.
        """
        if x.ndim != 4:
            raise ValueError(f"DenseNetClassifier expects BCHW input, got {tuple(x.shape)}")
        return apply_tensor_layer(self.backbone, x.float())


class AlexNetClassifier(BoundaryBackedModel):
    """AlexNet-style BCHW classifier behind canonical ``alexnet``."""

    boundary_model_id = "alexnet"

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        dropout: float = 0.5,
    ) -> None:
        """Construct convolutional features, adaptive pooling, and an AlexNet-style classifier.

        Args:
            in_channels (int): Number of channels or features expected by the model input
                projection.
            num_classes (int): Number of output classification logits.
            dropout (float): Dropout probability used in the declared layers.
        """
        in_channels = int(in_channels)
        num_classes = int(num_classes)
        dropout = float(dropout)
        if in_channels <= 0 or num_classes <= 0:
            raise ValueError("AlexNetClassifier dimensions must be positive.")
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "in_channels": in_channels,
                "num_classes": num_classes,
                "dropout": dropout,
            },
        )
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 64, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(64, 192, kernel_size=3, padding=1),
            nn.BatchNorm2d(192),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            _DeterministicAdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(256 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(512, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify real channel-first feature maps with convolution and adaptive pooling.

        Args:
            x (Tensor): Real BCHW tensor with ``in_channels`` channels. Values are cast
                to float32; channel order and metadata must be resolved before entry.

        Returns:
            Tensor: Unnormalized logits shaped ``(batch, num_classes)``.

        Raises:
            ValueError: The input is not rank four.
        """
        if x.ndim != 4:
            raise ValueError(f"AlexNetClassifier expects BCHW input, got {tuple(x.shape)}")
        return apply_tensor_layer(self.classifier, self.features(x.float()))


class SwinTinyClassifier(BoundaryBackedModel):
    """Small Swin-style patch-transformer classifier behind canonical ``swin``.

    The implementation keeps the public contract lightweight and dependency-stable:
    channel-first feature maps are patch-embedded, encoded by a TransformerEncoder,
    and pooled into class logits.
    """

    boundary_model_id = "swin"

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        embed_dim: int = 96,
        patch_size: int = 4,
        depth: int = 2,
        num_heads: int = 3,
        dropout: float = 0.0,
    ) -> None:
        """Construct patch embeddings and a pooled TransformerEncoder classifier.

        Args:
            in_channels (int): Number of channels or features expected by the model input
                projection.
            num_classes (int): Number of output classification logits.
            embed_dim (int): Patch-token embedding width.
            patch_size (int): Patch size used to divide the configured input dimensions.
            depth (int): Number of encoder blocks.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout probability used in the declared layers.
        """
        in_channels = int(in_channels)
        num_classes = int(num_classes)
        embed_dim = int(embed_dim)
        patch_size = int(patch_size)
        depth = int(depth)
        num_heads = int(num_heads)
        dropout = float(dropout)
        if embed_dim <= 0 or patch_size <= 0 or depth <= 0 or num_heads <= 0:
            raise ValueError("SwinTinyClassifier dimensions must be positive.")
        if embed_dim % num_heads != 0:
            raise ValueError("SwinTinyClassifier embed_dim must be divisible by num_heads.")
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "in_channels": in_channels,
                "num_classes": num_classes,
                "embed_dim": embed_dim,
                "patch_size": patch_size,
                "depth": depth,
                "num_heads": num_heads,
                "dropout": dropout,
            },
        )
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.patch_embed = nn.Conv2d(
            in_channels,
            embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=embed_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(embed_dim)
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Embed image patches, mean-pool their encoded tokens, and produce class logits.

        Args:
            x (Tensor): Real BCHW tensor with ``in_channels`` channels. Values are cast
                to float32; channel order and metadata must be resolved before entry.

        Returns:
            Tensor: Unnormalized logits shaped ``(batch, num_classes)``.

        Raises:
            ValueError: The input is not rank four.
        """
        if x.ndim != 4:
            raise ValueError(f"SwinTinyClassifier expects BCHW input, got {tuple(x.shape)}")
        patches = self.patch_embed(x.float()).flatten(2).transpose(1, 2)
        encoded = self.encoder(patches)
        pooled = self.norm(encoded.mean(dim=1))
        return apply_tensor_layer(self.classifier, pooled)


class SLNetClassifier(BoundaryBackedModel):
    """Compact spatial-local convolutional classifier behind canonical ``slnet``."""

    boundary_model_id = "slnet"

    def __init__(
        self,
        *,
        in_channels: int,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        """Construct spatial-local convolutions with global pooling and a classification head.

        Args:
            in_channels (int): Number of channels or features expected by the model input
                projection.
            num_classes (int): Number of output classification logits.
            hidden_dim (int): Hidden representation width.
            dropout (float): Dropout probability used in the declared layers.
        """
        in_channels = int(in_channels)
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        dropout = float(dropout)
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "in_channels": in_channels,
                "num_classes": num_classes,
                "hidden_dim": hidden_dim,
                "dropout": dropout,
            },
        )
        self.in_channels = in_channels
        self.num_classes = num_classes
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=(1, 5), padding=(0, 2)),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_dim, hidden_dim * 2, kernel_size=(5, 1), padding=(2, 0)),
            nn.BatchNorm2d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify real feature maps through spatial-local convolutions and pooling.

        Args:
            x (Tensor): Real BCHW tensor with ``in_channels`` channels. Values are cast
                to float32; channel order and metadata must be resolved before entry.

        Returns:
            Tensor: Unnormalized logits shaped ``(batch, num_classes)``.

        Raises:
            ValueError: The input is not rank four.
        """
        if x.ndim != 4:
            raise ValueError(f"SLNetClassifier expects BCHW input, got {tuple(x.shape)}")
        return apply_tensor_layer(self.net, x.float())


__all__ = ["AlexNetClassifier", "DenseNetClassifier", "SLNetClassifier", "SwinTinyClassifier"]
