"""Canonical UniTS (Fourier-inspired multi-scale temporal network) implementation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from octosense.models._task_head import (
    TargetSchema,
    resolve_task_head_spec,
    split_structured_outputs,
)
from octosense.models._tensor import apply_tensor_layer
from octosense.models.boundary import BoundaryBackedModel

DEFAULT_UNITS_WINDOW_LIST: tuple[int, ...] = (7, 16, 32, 48, 64, 80, 96, 112, 128)
DEFAULT_UNITS_STRIDE_LIST: tuple[int, ...] = (3, 8, 16, 24, 32, 40, 48, 56, 64)
DEFAULT_UNITS_K_LIST: tuple[int, ...] = (3, 8, 16, 24, 24, 32, 32, 40, 40)


class FIC(nn.Module):
    """Fourier-initialized temporal convolution filter bank."""

    def __init__(self, window_size: int, stride: int) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.k = int(self.window_size / 2)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=2 * self.k,
            kernel_size=self.window_size,
            stride=int(stride),
            padding=0,
            bias=False,
        )
        self.init()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, channels = x.size(0), x.size(1)
        reshaped = torch.reshape(x, (batch_size * channels, -1)).unsqueeze(1)
        projected = self.conv(reshaped)
        return torch.reshape(projected, (batch_size, channels, -1, projected.size(-1)))

    def init(self) -> None:
        basis = torch.tensor([math.pi * 2 * j / self.window_size for j in range(self.window_size)])
        weight = torch.zeros((self.k * 2, self.window_size))
        for i in range(self.k * 2):
            freq = int(i / 2) + 1
            if i % 2 == 0:
                weight[i] = torch.cos(freq * basis)
            else:
                weight[i] = torch.sin(-freq * basis)
        self.conv.weight = nn.Parameter(weight.unsqueeze(1), requires_grad=True)


class TSEnc(nn.Module):
    """Combine selected Fourier magnitudes and indices with learned temporal filters."""

    def __init__(self, window_size: int, stride: int, k: int) -> None:
        super().__init__()
        self.k = int(k)
        self.window_size = int(window_size)
        self.FIC = FIC(window_size=self.window_size, stride=int(stride))
        self.RPC = nn.Conv1d(1, 2 * self.k, kernel_size=self.window_size, stride=int(stride))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x_bcl = x.permute(0, 2, 1)
        h_f = self.FIC(x_bcl)
        h_f_pos, idx_pos = torch.abs(h_f).topk(2 * self.k, dim=-2, largest=True, sorted=True)
        o_f_pos = torch.cat(
            (h_f_pos, idx_pos.to(device=h_f_pos.device, dtype=torch.get_default_dtype())), -2
        )
        batch_size, channels = x_bcl.size(0), x_bcl.size(1)
        flat = torch.reshape(x_bcl, (batch_size * channels, -1)).unsqueeze(1)
        o_t = self.RPC(flat)
        o_t = torch.reshape(o_t, (batch_size, channels, -1, o_t.size(-1)))
        return torch.cat((o_f_pos, o_t), -2)


class resConv1dBlock(nn.Module):
    """Stack temporal residual convolutions with batch normalization."""

    def __init__(self, in_channels: int, kernel_size: int, stride: int, layer_num: int) -> None:
        super().__init__()
        self.layer_num = int(layer_num)
        self.conv1 = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=in_channels,
                    out_channels=2 * in_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=int((kernel_size - 1) / 2),
                )
                for _ in range(self.layer_num)
            ]
        )
        self.bn1 = nn.ModuleList([nn.BatchNorm1d(2 * in_channels) for _ in range(self.layer_num)])
        self.conv2 = nn.ModuleList(
            [
                nn.Conv1d(
                    in_channels=2 * in_channels,
                    out_channels=in_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=int((kernel_size - 1) / 2),
                )
                for _ in range(self.layer_num)
            ]
        )
        self.bn2 = nn.ModuleList([nn.BatchNorm1d(in_channels) for _ in range(self.layer_num)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        for i in range(self.layer_num):
            tmp = F.relu(self.bn1[i](self.conv1[i](x)))
            x = F.relu(self.bn2[i](self.conv2[i](tmp)) + x)
        return x


class UniTS(BoundaryBackedModel):
    """Canonical UniTS multi-scale time-frequency model for ``(batch, time, feature)`` inputs."""

    boundary_model_id = "units"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int],
        num_classes: int | None = None,
        target_schema: Mapping[str, Sequence[int]] | None = None,
        num_joints: int | None = None,
        joint_dims: int | None = None,
        predict_bbox: bool | None = None,
        num_keypoints: int | None = None,
        keypoint_dims: int | None = None,
        layer_num: int = 1,
        window_list: Sequence[int] = DEFAULT_UNITS_WINDOW_LIST,
        stride_list: Sequence[int] = DEFAULT_UNITS_STRIDE_LIST,
        k_list: Sequence[int] = DEFAULT_UNITS_K_LIST,
        hidden_channel: int = 48,
    ) -> None:
        if len(input_shape) != 2:
            raise ValueError(f"UniTS expects input_shape=(time, feature), got {input_shape!r}")
        time_length, in_channels = int(input_shape[0]), int(input_shape[1])
        windows = tuple(int(v) for v in window_list)
        strides = tuple(int(v) for v in stride_list)
        ks = tuple(int(v) for v in k_list)
        layer_num = int(layer_num)
        hidden_channel = int(hidden_channel)

        if not windows or len(windows) != len(strides) or len(windows) != len(ks):
            raise ValueError("UniTS window_list, stride_list, and k_list must have equal length")
        if any(v <= 0 for v in (*windows, *strides, *ks)) or layer_num <= 0 or hidden_channel <= 0:
            raise ValueError("UniTS architectural hyperparameters must be positive")
        for w, k in zip(windows, ks, strict=True):
            if k > w // 2:
                raise ValueError(
                    f"UniTS requires k <= window // 2 for every scale, got k={k} for window={w}"
                )
        min_time = max(windows)
        if time_length < min_time or in_channels <= 0:
            raise ValueError(
                f"UniTS input_shape requires time >= {min_time} and feature > 0, "
                f"got {(time_length, in_channels)}"
            )

        resolved_classes, resolved_schema, out_dim = resolve_task_head_spec(
            num_classes=num_classes,
            target_schema=target_schema,
            num_joints=num_joints,
            joint_dims=joint_dims,
            predict_bbox=predict_bbox,
            num_keypoints=num_keypoints,
            keypoint_dims=keypoint_dims,
            owner="UniTS",
        )
        entry_overrides: dict[str, object] = {
            "input_shape": (time_length, in_channels),
            "layer_num": layer_num,
            "window_list": windows,
            "stride_list": strides,
            "k_list": ks,
            "hidden_channel": hidden_channel,
        }
        if resolved_schema is not None:
            entry_overrides["target_schema"] = resolved_schema
        else:
            entry_overrides["num_classes"] = resolved_classes

        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=entry_overrides,
        )

        self.input_shape = (time_length, in_channels)
        self.num_classes: int | None = resolved_classes
        self.target_schema: TargetSchema | None = resolved_schema
        self.hidden_channel = hidden_channel
        self.window_list = list(windows)

        self.ts_encoders = nn.ModuleList(
            [TSEnc(windows[i], strides[i], ks[i]) for i in range(len(windows))]
        )
        self.num_frequency_channel = [6 * ks[i] for i in range(len(windows))]
        self.current_size = [
            1 + int((time_length - windows[i]) / strides[i]) for i in range(len(windows))
        ]
        self.multi_channel_fusion = nn.ModuleList([nn.ModuleList() for _ in range(len(windows))])
        self.conv_branches = nn.ModuleList([nn.ModuleList() for _ in range(len(windows))])
        self.bns = nn.ModuleList([nn.BatchNorm1d(self.hidden_channel) for _ in range(len(windows))])
        self.multi_channel_fusion = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=in_channels,
                    out_channels=self.hidden_channel,
                    kernel_size=(self.num_frequency_channel[i], 1),
                    stride=(1, 1),
                )
                for i in range(len(windows))
            ]
        )
        self.end_linear = nn.ModuleList([])

        for i in range(len(windows)):
            branch = self.conv_branches[i]
            if not isinstance(branch, nn.ModuleList):
                raise TypeError("UniTS convolution branch must be a ModuleList")
            scale = 1
            while self.current_size[i] >= 3:
                branch.append(
                    resConv1dBlock(
                        in_channels=self.hidden_channel * scale,
                        kernel_size=3,
                        stride=1,
                        layer_num=layer_num,
                    )
                )
                if scale < 2:
                    branch.append(
                        nn.Conv1d(
                            in_channels=self.hidden_channel * scale,
                            out_channels=self.hidden_channel * 2 * scale,
                            kernel_size=1,
                            stride=1,
                        )
                    )
                    scale *= 2
                branch.append(nn.AvgPool1d(kernel_size=2))
                self.current_size[i] = 1 + int((self.current_size[i] - 2) / 2)

            self.end_linear.append(
                nn.Linear(self.hidden_channel * self.current_size[i] * scale, self.hidden_channel)
            )
        self.classifier = nn.Linear(self.hidden_channel * len(self.window_list), out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        """Pool multi-scale temporal features into task predictions."""
        x = x.float()
        multi_scale_x: list[torch.Tensor] = []
        batch_size = x.size(0)

        for i in range(len(self.current_size)):
            tmp = self.ts_encoders[i](x)
            tmp = F.relu(self.bns[i](self.multi_channel_fusion[i](tmp).squeeze(2)))

            branch = self.conv_branches[i]
            if not isinstance(branch, nn.ModuleList):
                raise TypeError("UniTS convolution branch must be a ModuleList")
            for layer in branch:
                tmp = layer(tmp)
            tmp = tmp.view(batch_size, -1)
            tmp = F.relu(self.end_linear[i](tmp))
            multi_scale_x.append(tmp)

        fused = torch.cat(multi_scale_x, -1)
        flat = apply_tensor_layer(self.classifier, fused)
        if self.target_schema is not None:
            return split_structured_outputs(flat, self.target_schema)
        return flat


__all__ = [
    "DEFAULT_UNITS_K_LIST",
    "DEFAULT_UNITS_STRIDE_LIST",
    "DEFAULT_UNITS_WINDOW_LIST",
    "FIC",
    "TSEnc",
    "UniTS",
    "resConv1dBlock",
]
