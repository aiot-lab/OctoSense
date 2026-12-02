"""Standalone RF-CRATE RFNet reference model (zero OctoSense or demo imports).

Based on RF-CRATE-V2@Zhang-xie (eba3d961e01d4945f17da3e5bb620b60fb269ea6)
``Models/rfnet.py``.
"""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import weight_norm

OUTPUT_DIM = 512


class _BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, 3, stride, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, 3, 1, 1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class _ResNet18(nn.Module):
    def __init__(self):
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
                nn.Conv2d(self.inplanes, planes, 1, stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers = [_BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers.extend(_BasicBlock(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)


def _source_resnet18_features() -> nn.Sequential:
    return nn.Sequential(*list(_ResNet18().children())[:-1])


def _block(name: str, in_feat: int, out_feat: int, win_len: int) -> list[nn.Module]:
    layers: list[nn.Module] = [nn.Linear(in_feat, out_feat)]
    if name == "BN":
        layers.append(nn.BatchNorm1d(win_len, 0.8))
    layers.append(nn.LeakyReLU(0.2, inplace=True))
    return layers


class FCNet(nn.Module):
    def __init__(self, in_size: int, out_size: int, activate: str | None = None, drop: float = 0.0):
        super().__init__()
        self.lin = weight_norm(nn.Linear(in_size, out_size), dim=None)
        self.drop_value = drop
        self.drop = nn.Dropout(drop)
        self.activate = activate.lower() if activate is not None else None
        if activate == "relu":
            self.ac_fn = nn.ReLU()
        elif activate == "sigmoid":
            self.ac_fn = nn.Sigmoid()
        elif activate == "tanh":
            self.ac_fn = nn.Tanh()

    def forward(self, x):
        if self.drop_value > 0:
            x = self.drop(x)
        x = self.lin(x)
        if self.activate is not None:
            x = self.ac_fn(x)
        return x


class Fusion(nn.Module):
    def forward(self, x, y):
        return -((x - y) ** 2) + F.relu(x + y)


class BiAttention(nn.Module):
    def __init__(self, time_features, freq_features, mid_features, glimpses, drop=0.0):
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

    def forward(self, time, freq):
        time_num, freq_num = time.size(1), freq.size(1)
        time_ = self.drop(self.lin_time(time).unsqueeze(1))
        freq_ = self.lin_freq(freq).unsqueeze(1)
        logits = torch.matmul(time_ * self.h_weight, freq_.transpose(2, 3)) + self.h_bias
        atten = F.softmax(logits.view(-1, self.glimpses, time_num * freq_num), 2)
        return atten.view(-1, self.glimpses, time_num, freq_num), logits


class ApplySingleAttention(nn.Module):
    def __init__(self, time_features, freq_features, mid_features, num_obj, drop=0.0):
        del mid_features, num_obj
        super().__init__()
        self.lin_time = FCNet(time_features, time_features, activate="relu", drop=drop)
        self.lin_freq = FCNet(freq_features, freq_features, activate="relu", drop=drop)

    def forward(self, time, freq, atten, logits):
        del logits
        atten_h_time = self.lin_time((time.permute(0, 2, 1) @ atten).permute(0, 2, 1))
        atten_h_freq = self.lin_freq((freq.permute(0, 2, 1) @ atten).permute(0, 2, 1))
        return atten_h_time, atten_h_freq


class ApplyAttention(nn.Module):
    def __init__(self, time_features, freq_features, mid_features, glimpses, num_obj, drop=0.0):
        super().__init__()
        self.glimpses = glimpses
        self.glimpse_layers = nn.ModuleList(
            [
                ApplySingleAttention(time_features, freq_features, mid_features, num_obj, drop)
                for _ in range(glimpses)
            ]
        )

    def forward(self, time, freq, atten, logits):
        for g in range(self.glimpses):
            atten_h_freq, atten_h_time = self.glimpse_layers[g](
                time, freq, atten[:, g, :, :], logits[:, g, :, :]
            )
            time = atten_h_time + time
            freq = atten_h_freq + freq
        return time, freq


class RFCRATERFNet(nn.Module):
    def __init__(self, input_shape=(2560, 180), num_classes=6, model=None, *, batch_first=False):
        super().__init__()
        win_len, input_channel = (int(input_shape[0]), int(input_shape[1]))
        self.fuse = Fusion()
        self.model = _source_resnet18_features() if model is None else model
        self.hid_dim = 512
        self.fc = nn.Sequential(*_block("BN", input_channel * 2, self.hid_dim, win_len))
        self.lstm_time = nn.LSTM(input_channel, self.hid_dim // 2, batch_first=batch_first)
        self.lstm_freq = nn.LSTM(input_channel, self.hid_dim // 2, batch_first=batch_first)
        self.classifier = nn.Linear(OUTPUT_DIM, int(num_classes))
        self.attention = weight_norm(
            BiAttention(
                time_features=self.hid_dim // 2,
                freq_features=self.hid_dim // 2,
                mid_features=self.hid_dim,
                glimpses=1,
                drop=0.5,
            ),
            name="h_weight",
            dim=None,
        )
        self.apply_attention = ApplyAttention(
            time_features=self.hid_dim // 2,
            freq_features=self.hid_dim // 2,
            mid_features=self.hid_dim // 2,
            glimpses=1,
            num_obj=512,
            drop=0.2,
        )
        self.cnn1 = torch.nn.Conv2d(2, 3, kernel_size=3, stride=1, padding=1)
        self.fc1 = FCNet(self.hid_dim // 2, self.hid_dim // 2, "relu", 0.4)
        self.fc2 = FCNet(self.hid_dim // 2, self.hid_dim // 2, "relu", 0.4)
        self.fc3 = FCNet(self.hid_dim, self.hid_dim, drop=0.4)

    def forward(self, x, till_layer="final"):
        bs, win_len, dim = x.shape
        x_freq = torch.fft.fft(x.permute(0, 2, 1).reshape(-1, win_len), dim=-1)
        x_real_freq = x_freq.real.reshape(bs, dim, win_len).permute(0, 2, 1)
        x_img_freq = x_freq.imag.reshape(bs, dim, win_len).permute(0, 2, 1)
        x_absolute = torch.sqrt((x_real_freq**2) + (x_img_freq**2))

        combined = self.fc(torch.cat([x, x_absolute], -1))
        heat_map = combined.view(bs, win_len, self.hid_dim // 2, 2).permute(0, 3, 2, 1)
        feat = self.model(self.cnn1(heat_map)).squeeze(-1).squeeze(-1)

        time = self.lstm_time(x)[0]
        freq = self.lstm_freq(x_absolute)[0]
        atten, logits = self.attention(time, freq)
        time, freq = self.apply_attention(time, freq, atten, logits)
        x_t = self.fc1(time[:, -1, :])
        x_f = self.fc2(freq[:, -1, :])
        feat = self.fc3(torch.cat([x_t, x_f], -1)) + feat
        if till_layer == "feat":
            return feat
        return self.classifier(feat)


def build_rfnet_classifier(
    *, input_shape: Sequence[int] = (2560, 180), num_classes: int = 6, batch_first: bool = False
) -> RFCRATERFNet:
    return RFCRATERFNet(
        input_shape=(int(input_shape[0]), int(input_shape[1])),
        num_classes=int(num_classes),
        batch_first=bool(batch_first),
    )


__all__ = ["RFCRATERFNet", "build_rfnet_classifier"]
