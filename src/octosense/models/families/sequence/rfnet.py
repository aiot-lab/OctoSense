"""Canonical RFNet dual time-frequency sequence model implementation."""

from __future__ import annotations

import copy
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm

from octosense.models._task_head import (
    TargetSchema,
    resolve_task_head_spec,
    split_structured_outputs,
)
from octosense.models._tensor import apply_tensor_layer
from octosense.models.boundary import BoundaryBackedModel


def _conv3x3(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 3, stride, 1, bias=False)


def _conv1x1(in_channels: int, out_channels: int, stride: int = 1) -> nn.Conv2d:
    return nn.Conv2d(in_channels, out_channels, 1, stride, bias=False)


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self, inplanes: int, planes: int, stride: int = 1, downsample: nn.Module | None = None
    ) -> None:
        super().__init__()
        self.conv1 = _conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = _conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return apply_tensor_layer(self.relu, out + identity)


class _ResNet18(nn.Module):
    """Standard torchvision ``resnet18(weights=None)`` construction lifecycle."""

    def __init__(self) -> None:
        super().__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(3, 64, 7, 2, 3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, 2, 1)
        self.layer1 = self._make_layer(64, 2)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, 1000)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                _conv1x1(self.inplanes, planes, stride), nn.BatchNorm2d(planes)
            )
        layers: list[nn.Module] = [_BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers.extend(_BasicBlock(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)


def _build_resnet18_features() -> nn.Sequential:
    backbone = _ResNet18()
    return nn.Sequential(*list(backbone.children())[:-1])


def _fc_block(in_feat: int, out_feat: int, win_len: int | None) -> list[nn.Module]:
    layers: list[nn.Module] = [nn.Linear(in_feat, out_feat)]
    if win_len is not None:
        layers.append(nn.BatchNorm1d(win_len, 0.8))
    else:
        layers.append(nn.LayerNorm(out_feat))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class FCNet(nn.Module):
    """Apply a weight-normalized linear projection with optional dropout and activation."""

    def __init__(
        self, in_size: int, out_size: int, activate: str | None = None, drop: float = 0.0
    ) -> None:
        super().__init__()
        self.lin = weight_norm(nn.Linear(in_size, out_size), dim=-1)
        self.drop_value = drop
        self.drop = nn.Dropout(drop)
        self.activate = activate.lower() if (activate is not None) else None
        self.ac_fn: nn.Module
        if self.activate == "relu":
            self.ac_fn = nn.ReLU()
        elif self.activate == "sigmoid":
            self.ac_fn = nn.Sigmoid()
        elif self.activate == "tanh":
            self.ac_fn = nn.Tanh()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_value > 0:
            x = self.drop(x)
        x = self.lin(x)
        if self.activate is not None:
            x = self.ac_fn(x)
        return x


class Fusion(nn.Module):
    """Elementwise dual-branch fusion module."""

    def forward(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return -((x - y) ** 2) + F.relu(x + y)


class BiAttention(nn.Module):
    """Produce jointly normalized time-frequency attention maps for multiple glimpses."""

    def __init__(
        self,
        time_features: int,
        freq_features: int,
        mid_features: int,
        glimpses: int,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.hidden_aug = 3
        self.glimpses = glimpses
        self.lin_time = FCNet(
            time_features, int(mid_features * self.hidden_aug), activate="relu", drop=drop / 2.5
        )
        self.lin_freq = FCNet(
            freq_features, int(mid_features * self.hidden_aug), activate="relu", drop=drop / 2.5
        )
        self.h_weight = nn.Parameter(
            torch.Tensor(1, glimpses, 1, int(mid_features * self.hidden_aug)).normal_()
        )
        self.h_bias = nn.Parameter(torch.Tensor(1, glimpses, 1, 1).normal_())
        self.drop = nn.Dropout(drop)

    def forward(self, time: torch.Tensor, freq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        time_num = time.size(1)
        freq_num = freq.size(1)
        time_ = self.drop(self.lin_time(time).unsqueeze(1))
        freq_ = self.lin_freq(freq).unsqueeze(1)
        h_ = time_ * self.h_weight
        logits = torch.matmul(h_, freq_.transpose(2, 3)) + self.h_bias
        atten = F.softmax(logits.view(-1, self.glimpses, time_num * freq_num), 2)
        return atten.view(-1, self.glimpses, time_num, freq_num), logits


class ApplySingleAttention(nn.Module):
    """Project one attention map into time and frequency features."""

    def __init__(
        self,
        time_features: int,
        freq_features: int,
        mid_features: int,
        num_obj: int,
        drop: float = 0.0,
    ) -> None:
        del mid_features, num_obj
        super().__init__()
        self.lin_time = FCNet(time_features, time_features, activate="relu", drop=drop)
        self.lin_freq = FCNet(freq_features, freq_features, activate="relu", drop=drop)

    def forward(
        self, time: torch.Tensor, freq: torch.Tensor, atten: torch.Tensor, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        del logits
        atten_h_time = self.lin_time((time.permute(0, 2, 1) @ atten).permute(0, 2, 1))
        atten_h_freq = self.lin_freq((freq.permute(0, 2, 1) @ atten).permute(0, 2, 1))
        return atten_h_time, atten_h_freq


class ApplyAttention(nn.Module):
    """Apply successive attention glimpses with residual updates."""

    def __init__(
        self,
        time_features: int,
        freq_features: int,
        mid_features: int,
        glimpses: int,
        num_obj: int,
        drop: float = 0.0,
    ) -> None:
        super().__init__()
        self.glimpses = glimpses
        self.glimpse_layers = nn.ModuleList(
            [
                ApplySingleAttention(time_features, freq_features, mid_features, num_obj, drop)
                for _ in range(self.glimpses)
            ]
        )

    def forward(
        self, time: torch.Tensor, freq: torch.Tensor, atten: torch.Tensor, logits: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        for g in range(self.glimpses):
            atten_h_freq, atten_h_time = self.glimpse_layers[g](
                time, freq, atten[:, g, :, :], logits[:, g, :, :]
            )
            time = atten_h_time + time
            freq = atten_h_freq + freq
        return time, freq


class RFNet(BoundaryBackedModel):
    """Canonical dual time-frequency RFNet for ``(batch, time, feature)`` inputs.

    Supports both classification logits (``num_classes``) and structured regression
    (``target_schema`` / pose shorthands). ``recurrent_batch_first=True`` (default)
    applies recurrent branches over the time axis; set ``recurrent_batch_first=False``
    only when reproducing original sequence-first upstream checkpoints.
    """

    boundary_model_id = "rfnet"

    def __init__(
        self,
        input_shape: tuple[int, int] | None = None,
        num_classes: int | None = None,
        *,
        in_channels: int | None = None,
        target_schema: Mapping[str, Sequence[int]] | None = None,
        num_joints: int | None = None,
        joint_dims: int | None = None,
        predict_bbox: bool | None = None,
        num_keypoints: int | None = None,
        keypoint_dims: int | None = None,
        hidden_dim: int = 512,
        dropout: float = 0.4,
        recurrent_batch_first: bool = True,
    ) -> None:
        if input_shape is None and in_channels is None:
            raise ValueError("RFNet requires input_shape=(time, feature) or in_channels")
        time_steps: int | None
        if input_shape is not None:
            if len(input_shape) != 2:
                raise ValueError(f"RFNet expects input_shape=(time, feature), got {input_shape!r}")
            time_steps, feature_dim = int(input_shape[0]), int(input_shape[1])
            if time_steps <= 0 or feature_dim <= 0:
                raise ValueError(f"RFNet input_shape dims must be > 0, got {input_shape!r}")
            if in_channels is not None and int(in_channels) != feature_dim:
                raise ValueError(
                    f"RFNet conflicting input_shape={input_shape} and in_channels={in_channels}"
                )
        else:
            time_steps = None
            feature_dim = int(in_channels)  # type: ignore[arg-type]
            if feature_dim <= 0:
                raise ValueError(f"RFNet in_channels must be > 0, got {in_channels}")

        hidden_dim = int(hidden_dim)
        if hidden_dim <= 0 or hidden_dim % 2 != 0:
            raise ValueError(f"RFNet hidden_dim must be a positive even int, got {hidden_dim}")
        dropout = float(dropout)
        if not 0.0 <= dropout < 1.0:
            raise ValueError(f"RFNet dropout must be in [0, 1), got {dropout}")
        recurrent_batch_first = bool(recurrent_batch_first)

        resolved_classes, resolved_schema, out_dim = resolve_task_head_spec(
            num_classes=num_classes,
            target_schema=target_schema,
            num_joints=num_joints,
            joint_dims=joint_dims,
            predict_bbox=predict_bbox,
            num_keypoints=num_keypoints,
            keypoint_dims=keypoint_dims,
            owner="RFNet",
        )
        entry_overrides: dict[str, object] = {
            "hidden_dim": hidden_dim,
            "dropout": dropout,
            "recurrent_batch_first": recurrent_batch_first,
        }
        if time_steps is not None:
            entry_overrides["input_shape"] = (time_steps, feature_dim)
        else:
            entry_overrides["in_channels"] = feature_dim
        if resolved_schema is not None:
            entry_overrides["target_schema"] = resolved_schema
        else:
            entry_overrides["num_classes"] = resolved_classes

        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=entry_overrides,
        )

        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.hidden_dim = hidden_dim
        self.hid_dim = hidden_dim
        self.dropout = dropout
        self.recurrent_batch_first = recurrent_batch_first
        self.num_classes: int | None = resolved_classes
        self.target_schema: TargetSchema | None = resolved_schema

        self.fuse = Fusion()
        self.model = _build_resnet18_features()
        if self.hid_dim != 512:
            self.cnn_proj = nn.Linear(512, self.hid_dim)

        self.fc = nn.Sequential(*_fc_block(feature_dim * 2, self.hid_dim, time_steps))
        self.lstm_time = nn.LSTM(
            feature_dim, self.hid_dim // 2, batch_first=self.recurrent_batch_first
        )
        self.lstm_freq = nn.LSTM(
            feature_dim, self.hid_dim // 2, batch_first=self.recurrent_batch_first
        )
        self.classifier = nn.Linear(self.hid_dim, out_dim)
        self.attention = weight_norm(
            BiAttention(
                time_features=self.hid_dim // 2,
                freq_features=self.hid_dim // 2,
                mid_features=self.hid_dim,
                glimpses=1,
                drop=0.5,
            ),
            name="h_weight",
            dim=-1,
        )
        self.apply_attention = ApplyAttention(
            time_features=self.hid_dim // 2,
            freq_features=self.hid_dim // 2,
            mid_features=self.hid_dim // 2,
            glimpses=1,
            num_obj=512,
            drop=0.2,
        )
        self.cnn1 = nn.Conv2d(2, 3, kernel_size=3, stride=1, padding=1)
        self.fc1 = FCNet(self.hid_dim // 2, self.hid_dim // 2, "relu", self.dropout)
        self.fc2 = FCNet(self.hid_dim // 2, self.hid_dim // 2, "relu", self.dropout)
        self.fc3 = FCNet(self.hid_dim, self.hid_dim, drop=self.dropout)

    def __deepcopy__(self, memo: dict[int, Any]) -> RFNet:
        """Clone RFNet safely without failing on legacy ``weight_norm`` non-leaf tensors."""
        cloned = RFNet(
            input_shape=(self.time_steps, self.feature_dim)
            if self.time_steps is not None
            else None,
            num_classes=self.num_classes,
            in_channels=None if self.time_steps is not None else self.feature_dim,
            target_schema=self.target_schema,
            hidden_dim=self.hidden_dim,
            dropout=self.dropout,
            recurrent_batch_first=self.recurrent_batch_first,
        )
        first_param = next(self.parameters(), None)
        if first_param is not None:
            cloned = cloned.to(device=first_param.device, dtype=first_param.dtype)
        cloned.load_state_dict(
            {key: copy.deepcopy(value.detach(), memo) for key, value in self.state_dict().items()},
            strict=True,
        )
        for (_, dst_param), (_, src_param) in zip(
            cloned.named_parameters(), self.named_parameters(), strict=True
        ):
            dst_param.requires_grad_(src_param.requires_grad)
        for (_, dst_mod), (_, src_mod) in zip(
            cloned.named_modules(), self.named_modules(), strict=True
        ):
            dst_mod.train(src_mod.training)
        memo[id(self)] = cloned
        return cloned

    def forward(
        self, x: torch.Tensor, till_layer: str = "final"
    ) -> torch.Tensor | dict[str, torch.Tensor]:
        """Fuse time-domain and FFT-magnitude branches into logits or structured predictions."""
        if x.ndim != 3:
            raise ValueError(
                f"RFNet expects input shaped (batch, time, feature), got {tuple(x.shape)}"
            )
        bs, win_len, dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if (
            win_len <= 0
            or (self.time_steps is not None and win_len != self.time_steps)
            or dim != self.feature_dim
        ):
            expected_time = self.time_steps if self.time_steps is not None else "*"
            raise ValueError(
                f"RFNet input shape mismatch: expected (*, {expected_time}, {self.feature_dim}), "
                f"got {tuple(x.shape)}"
            )

        x = x.float()
        x_freq = torch.fft.fft(x.permute(0, 2, 1).reshape(-1, win_len), dim=-1)
        x_real_freq = x_freq.real.reshape(bs, dim, win_len).permute(0, 2, 1)
        x_img_freq = x_freq.imag.reshape(bs, dim, win_len).permute(0, 2, 1)
        x_absolute = torch.sqrt((x_real_freq**2) + (x_img_freq**2))

        combined = torch.cat([x, x_absolute], -1)
        combined = self.fc(combined)

        heat_map = combined.view(bs, win_len, self.hid_dim // 2, 2).permute(0, 3, 2, 1)
        heat_map = self.cnn1(heat_map)
        feat = apply_tensor_layer(self.model, heat_map).flatten(1)
        if hasattr(self, "cnn_proj"):
            feat = apply_tensor_layer(self.cnn_proj, feat)

        time_feat = self.lstm_time(x)[0]
        freq_feat = self.lstm_freq(x_absolute)[0]

        atten, logits = self.attention(time_feat, freq_feat)
        time_feat, freq_feat = self.apply_attention(time_feat, freq_feat, atten, logits)

        time_summary = self.fc1(time_feat[:, -1, :])
        freq_summary = self.fc2(freq_feat[:, -1, :])

        fused = apply_tensor_layer(self.fc3, torch.cat([time_summary, freq_summary], -1)) + feat
        if till_layer == "feat":
            return fused

        flat = apply_tensor_layer(self.classifier, fused)
        if self.target_schema is not None:
            return split_structured_outputs(flat, self.target_schema)
        return flat


RFNetClassifier = RFNet

__all__ = [
    "ApplyAttention",
    "ApplySingleAttention",
    "BiAttention",
    "FCNet",
    "Fusion",
    "RFNet",
    "RFNetClassifier",
]
