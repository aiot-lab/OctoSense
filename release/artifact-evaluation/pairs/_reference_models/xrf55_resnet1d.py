"""Standalone XRF55 Wi-Fi ResNet1D reference implementation (zero OctoSense dependencies).

Matches the active ResNet1D-18 architecture (with unused dead layers from upstream
``XRF55-repo@aiotgroup`` pruned on both arms so canonical ``resnet1d`` stays clean
with exact parameter and strict ``state_dict`` parity).
"""

from __future__ import annotations

from torch import Tensor, nn


class XRF55BasicBlock(nn.Module):
    """Two-convolution 1D residual block with optional projection downsample."""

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

    def forward(self, value: Tensor) -> Tensor:
        residual = value
        value = self.relu(self.bn1(self.conv1(value)))
        value = self.bn2(self.conv2(value))
        if self.downsample is not None:
            residual = self.downsample(residual)
        return self.relu(value + residual)


class XRF55ResNet1D(nn.Module):
    """Clean active ResNet1D-18 topology for Wi-Fi BCL inputs."""

    def __init__(self, in_channels: int = 270, num_classes: int = 55) -> None:
        super().__init__()
        self.inplanes = 128
        self.conv1 = nn.Conv1d(int(in_channels), 128, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm1d(128)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool1d(3, stride=2, padding=1)
        self.layer1 = self._make_layer(128, 2)
        self.layer2 = self._make_layer(128, 2, stride=2)
        self.layer3 = self._make_layer(256, 2, stride=2)
        self.layer4 = self._make_layer(512, 2, stride=2)
        self.avg_pool = nn.AdaptiveAvgPool1d(1)
        self.fc = nn.Linear(512, int(num_classes))

    def _make_layer(self, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        downsample: nn.Module | None = None
        if stride != 1 or self.inplanes != planes:
            downsample = nn.Sequential(
                nn.Conv1d(self.inplanes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm1d(planes),
            )
        layers: list[nn.Module] = [XRF55BasicBlock(self.inplanes, planes, stride, downsample)]
        self.inplanes = planes
        layers.extend(XRF55BasicBlock(self.inplanes, planes) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(self, value: Tensor) -> Tensor:
        value = self.maxpool(self.relu(self.bn1(self.conv1(value))))
        value = self.layer1(value)
        value = self.layer2(value)
        value = self.layer3(value)
        value = self.layer4(value)
        return self.fc(self.avg_pool(value).flatten(1))


def build_xrf55_resnet1d(*, in_channels: int = 270, num_classes: int = 55) -> XRF55ResNet1D:
    """Factory entry point referenced by ``protocol/xrf55_wifi_resnet18.json``."""
    return XRF55ResNet1D(in_channels=int(in_channels), num_classes=int(num_classes))


__all__ = ["XRF55BasicBlock", "XRF55ResNet1D", "build_xrf55_resnet1d"]
