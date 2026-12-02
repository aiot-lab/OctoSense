"""Standalone HuPR pose reference models (zero OctoSense or demo imports).

Each factory returns an ``nn.Module`` whose ``state_dict`` keys match the
corresponding OctoSense registered HuPR pose model after applying the protocol's
``state_dict_prefix``, and whose ``forward(x)`` outputs ``(batch, 14, 2)`` joints.
"""

from __future__ import annotations

import torch
from torch import Tensor, nn

from _reference_models.rfcrate_rfnet import RFCRATERFNet
from _reference_models.rfcrate_stfnet import STFNet, register_source_state
from _reference_models.rfcrate_units import UniTS


class _HuPRBasicBlock(nn.Module):
    expansion = 1

    def __init__(
        self,
        inplanes: int,
        planes: int,
        *,
        stride: int = 1,
        downsample: nn.Module | None = None,
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: Tensor) -> Tensor:
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            identity = self.downsample(x)
        return self.relu(out + identity)


class HuPRResNet18Source(nn.Module):
    """RF-CRATE-V2 HuPR ResNet-18 matching unified ``resnet18`` with pose ``target_schema``."""

    def __init__(self, in_channels: int = 32, num_joints: int = 14, joint_dims: int = 2) -> None:
        super().__init__()
        self._inplanes = 64
        self.num_joints = int(num_joints)
        self.joint_dims = int(joint_dims)
        self.conv1 = nn.Conv2d(in_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(64, blocks=2, stride=1)
        self.layer2 = self._make_layer(128, blocks=2, stride=2)
        self.layer3 = self._make_layer(256, blocks=2, stride=2)
        self.layer4 = self._make_layer(512, blocks=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512, self.num_joints * self.joint_dims)
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(module, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)

    def _make_layer(self, planes: int, *, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self._inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv2d(self._inplanes, planes, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )
        layers: list[nn.Module] = [
            _HuPRBasicBlock(self._inplanes, planes, stride=stride, downsample=downsample)
        ]
        self._inplanes = planes
        layers.extend(_HuPRBasicBlock(self._inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, x: Tensor) -> Tensor:
        out = self.maxpool(self.relu(self.bn1(self.conv1(x))))
        out = self.layer4(self.layer3(self.layer2(self.layer1(out))))
        flat = self.fc(torch.flatten(self.avgpool(out), 1))
        return flat.reshape(x.shape[0], self.num_joints, self.joint_dims)


class HuPRSTFNetSource(STFNet):
    """RF-CRATE-V2 HuPR STFNet matching unified ``stfnet`` with pose ``target_schema``."""

    _batch_slots = 32

    def __init__(self) -> None:
        super().__init__(
            GEN_FFT_N=[16, 32, 64, 128],
            GEN_FFT_N2=[12, 24, 48, 96],
            GEN_FFT_STEP=[16, 32, 64, 128],
            FILTER_LEN=[3, 3, 3, 3],
            DILATION_LEN=[1, 2, 4, 8],
            sensor_in_channels=16,
            seq_length=4096,
            feature_dim=72,
            num_labels=28,
            sensor_num=2,
            batch_size=self._batch_slots,
            freq_conv_flag=False,
            filter_flag=True,
            act_domain="time",
        )
        register_source_state(self)

    def forward(self, x: Tensor) -> Tensor:
        batch = int(x.shape[0])
        if batch < 1 or batch > self._batch_slots:
            raise ValueError(f"HuPR STFNet requires 1 <= batch <= {self._batch_slots}, got {batch}")
        if self.training and batch != self._batch_slots:
            raise ValueError(
                f"HuPR STFNet training requires batch_size={self._batch_slots} with drop_last=True"
            )
        if batch == self._batch_slots:
            flat = super().forward(x.float())
        else:
            pad = torch.zeros(
                (self._batch_slots - batch, *x.shape[1:]), dtype=x.dtype, device=x.device
            )
            flat = super().forward(torch.cat((x, pad), dim=0).float())[:batch]
        return flat.reshape(batch, 14, 2)


class HuPRRFNetFixedSource(RFCRATERFNet):
    """RF-CRATE-V2 HuPR RFNet matching unified ``rfnet(..., recurrent_batch_first=True)``."""

    def __init__(self) -> None:
        super().__init__(input_shape=(64, 2048), num_classes=28, batch_first=True)

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).reshape(x.shape[0], 14, 2)


class HuPRUniTSSource(UniTS):
    """RF-CRATE-V2 HuPR UniTS matching unified ``units`` with pose ``target_schema``."""

    def __init__(self) -> None:
        super().__init__(
            input_size=4096,
            sensor_num=32,
            out_dim=28,
            layer_num=1,
            window_list=[7, 16, 32, 48, 64, 80, 96, 112, 128],
            stride_list=[3, 8, 16, 24, 32, 40, 48, 56, 64],
            k_list=[3, 8, 16, 24, 24, 32, 32, 40, 40],
            hidden_channel=48,
        )

    def forward(self, x: Tensor) -> Tensor:
        return super().forward(x.float()).reshape(x.shape[0], 14, 2)


def build_hupr_resnet18() -> HuPRResNet18Source:
    return HuPRResNet18Source()


def build_hupr_stfnet() -> HuPRSTFNetSource:
    return HuPRSTFNetSource()


def build_hupr_rfnet_fixed() -> HuPRRFNetFixedSource:
    return HuPRRFNetFixedSource()


def build_hupr_units() -> HuPRUniTSSource:
    return HuPRUniTSSource()


__all__ = [
    "HuPRRFNetFixedSource",
    "HuPRResNet18Source",
    "HuPRSTFNetSource",
    "HuPRUniTSSource",
    "build_hupr_resnet18",
    "build_hupr_rfnet_fixed",
    "build_hupr_stfnet",
    "build_hupr_units",
]
