"""Torchvision's untyped factories at the model construction boundary."""

from importlib import import_module

from torch import nn

_models = import_module("torchvision.models")
default_resnet18_weights: object = _models.ResNet18_Weights.DEFAULT


def resnet18(*, weights: object, num_classes: int | None = None) -> nn.Module:
    if num_classes is None:
        model = _models.resnet18(weights=weights)
    else:
        model = _models.resnet18(weights=weights, num_classes=num_classes)
    if not isinstance(model, nn.Module):
        raise TypeError("torchvision resnet18 must return a PyTorch module")
    return model


def densenet121(*, weights: object) -> nn.Module:
    model = _models.densenet121(weights=weights)
    if not isinstance(model, nn.Module):
        raise TypeError("torchvision densenet121 must return a PyTorch module")
    return model


def replace_input_conv(module: nn.Module, name: str, in_channels: int) -> None:
    conv = module.get_submodule(name)
    if not isinstance(conv, nn.Conv2d):
        raise TypeError(f"Expected Conv2d at {name}")
    if conv.in_channels == in_channels:
        return
    height, width = conv.kernel_size
    sy, sx = conv.stride
    padding: str | tuple[int, int]
    if isinstance(conv.padding, str):
        padding = conv.padding
    else:
        py, px = conv.padding
        padding = (py, px)
    module.set_submodule(
        name,
        nn.Conv2d(
            in_channels,
            conv.out_channels,
            (height, width),
            (sy, sx),
            padding,
            bias=conv.bias is not None,
        ),
    )


def linear_inputs(module: nn.Module, name: str) -> int:
    head = module.get_submodule(name)
    if not isinstance(head, nn.Linear):
        raise TypeError(f"Expected Linear at {name}")
    return head.in_features
