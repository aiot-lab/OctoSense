"""Component training and inference for initialized PyTorch models."""

from octosense.pipelines.execution.component_train import train
from octosense.pipelines.execution.infer import infer

__all__ = ["infer", "train"]
