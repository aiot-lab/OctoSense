"""Standalone RF-CRATE UniTS reference model (zero OctoSense or demo imports).

Based on RF-CRATE-V2@Zhang-xie (eba3d961e01d4945f17da3e5bb620b60fb269ea6)
``Models/units.py``.
"""

from __future__ import annotations

import math
from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class FIC(nn.Module):
    def __init__(self, window_size: int, stride: int):
        super().__init__()
        self.window_size = window_size
        self.k = int(window_size / 2)
        self.conv = nn.Conv1d(
            in_channels=1,
            out_channels=2 * self.k,
            kernel_size=window_size,
            stride=stride,
            padding=0,
            bias=False,
        )
        self.init()

    def forward(self, x):
        b, c = x.size(0), x.size(1)
        x = torch.reshape(x, (b * c, -1)).unsqueeze(1)
        x = self.conv(x)
        return torch.reshape(x, (b, c, -1, x.size(-1)))

    def init(self):
        basis = torch.tensor([math.pi * 2 * j / self.window_size for j in range(self.window_size)])
        weight = torch.zeros((self.k * 2, self.window_size))
        for i in range(self.k * 2):
            f = int(i / 2) + 1
            weight[i] = torch.cos(f * basis) if i % 2 == 0 else torch.sin(-f * basis)
        self.conv.weight = torch.nn.Parameter(weight.unsqueeze(1), requires_grad=True)


class TSEnc(nn.Module):
    def __init__(self, window_size: int, stride: int, k: int):
        super().__init__()
        self.k = k
        self.window_size = window_size
        self.FIC = FIC(window_size=window_size, stride=stride)
        self.RPC = nn.Conv1d(1, 2 * k, kernel_size=window_size, stride=stride)

    def forward(self, x):
        x = x.permute(0, 2, 1)
        h_f = self.FIC(x)
        h_f_pos, idx_pos = torch.abs(h_f).topk(2 * self.k, dim=-2, largest=True, sorted=True)
        o_f_pos = torch.cat((h_f_pos, idx_pos.type(torch.Tensor).to(h_f_pos.device)), -2)
        b, c = x.size(0), x.size(1)
        o_t = self.RPC(torch.reshape(x, (b * c, -1)).unsqueeze(1))
        o_t = torch.reshape(o_t, (b, c, -1, o_t.size(-1)))
        return torch.cat((o_f_pos, o_t), -2)


class resConv1dBlock(nn.Module):
    def __init__(self, in_channels: int, kernel_size: int, stride: int, layer_num: int):
        super().__init__()
        self.layer_num = layer_num
        pad = int((kernel_size - 1) / 2)
        self.conv1 = nn.ModuleList(
            [nn.Conv1d(in_channels, 2 * in_channels, kernel_size, stride=stride, padding=pad) for _ in range(layer_num)]
        )
        self.bn1 = nn.ModuleList([nn.BatchNorm1d(2 * in_channels) for _ in range(layer_num)])
        self.conv2 = nn.ModuleList(
            [nn.Conv1d(2 * in_channels, in_channels, kernel_size, stride=stride, padding=pad) for _ in range(layer_num)]
        )
        self.bn2 = nn.ModuleList([nn.BatchNorm1d(in_channels) for _ in range(layer_num)])

    def forward(self, x):
        for i in range(self.layer_num):
            tmp = F.relu(self.bn1[i](self.conv1[i](x)))
            x = F.relu(self.bn2[i](self.conv2[i](tmp)) + x)
        return x


class UniTS(nn.Module):
    def __init__(
        self,
        input_size: int,
        sensor_num: int,
        out_dim: int,
        layer_num: int,
        window_list: Sequence[int],
        stride_list: Sequence[int],
        k_list: Sequence[int],
        hidden_channel: int = 128,
    ):
        super().__init__()
        assert len(window_list) == len(stride_list) == len(k_list)
        self.hidden_channel = hidden_channel
        self.window_list = list(window_list)
        self.ts_encoders = nn.ModuleList(
            [TSEnc(window_list[i], stride_list[i], k_list[i]) for i in range(len(window_list))]
        )
        self.num_frequency_channel = [6 * k_list[i] for i in range(len(window_list))]
        self.current_size = [
            1 + int((input_size - window_list[i]) / stride_list[i]) for i in range(len(window_list))
        ]
        self.conv_branches = nn.ModuleList([nn.ModuleList() for _ in range(len(window_list))])
        self.bns = nn.ModuleList(
            [nn.BatchNorm1d(self.hidden_channel) for _ in range(len(window_list))]
        )
        self.multi_channel_fusion = nn.ModuleList(
            [
                nn.Conv2d(
                    in_channels=sensor_num,
                    out_channels=self.hidden_channel,
                    kernel_size=(self.num_frequency_channel[i], 1),
                    stride=(1, 1),
                )
                for i in range(len(window_list))
            ]
        )
        self.end_linear = nn.ModuleList([])
        for i in range(len(window_list)):
            scale = 1
            while self.current_size[i] >= 3:
                self.conv_branches[i].append(
                    resConv1dBlock(
                        in_channels=self.hidden_channel * scale,
                        kernel_size=3,
                        stride=1,
                        layer_num=layer_num,
                    )
                )
                if scale < 2:
                    self.conv_branches[i].append(
                        nn.Conv1d(
                            in_channels=self.hidden_channel * scale,
                            out_channels=self.hidden_channel * 2 * scale,
                            kernel_size=1,
                            stride=1,
                        )
                    )
                    scale *= 2
                self.conv_branches[i].append(nn.AvgPool1d(kernel_size=2))
                self.current_size[i] = 1 + int((self.current_size[i] - 2) / 2)
            self.end_linear.append(
                nn.Linear(self.hidden_channel * self.current_size[i] * scale, self.hidden_channel)
            )
        self.classifier = nn.Linear(self.hidden_channel * len(self.window_list), out_dim)

    def forward(self, x):
        multi_scale_x = []
        b = x.size(0)
        for i in range(len(self.current_size)):
            tmp = self.ts_encoders[i](x)
            tmp = F.relu(self.bns[i](self.multi_channel_fusion[i](tmp).squeeze(2)))
            for layer in self.conv_branches[i]:
                tmp = layer(tmp)
            tmp = F.relu(self.end_linear[i](tmp.view(b, -1)))
            multi_scale_x.append(tmp)
        return self.classifier(torch.cat(multi_scale_x, -1))


def build_units_classifier(
    *, input_shape: Sequence[int] = (2560, 180), num_classes: int = 6
) -> UniTS:
    time_length, in_channels = (int(input_shape[0]), int(input_shape[1]))
    return UniTS(
        input_size=time_length,
        sensor_num=in_channels,
        out_dim=int(num_classes),
        layer_num=1,
        window_list=[7, 16, 32, 48, 64, 80, 96, 112, 128],
        stride_list=[3, 8, 16, 24, 32, 40, 48, 56, 64],
        k_list=[3, 8, 16, 24, 24, 32, 32, 40, 40],
        hidden_channel=48,
    )


__all__ = ["FIC", "TSEnc", "UniTS", "build_units_classifier", "resConv1dBlock"]
