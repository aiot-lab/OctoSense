"""Batch independent samples and concatenate their predictions in input order."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from itertools import chain

import torch
from torch import Tensor, nn

from octosense.io.tensor import RadioTensor

type Sample = RadioTensor | Tensor
type Prediction = Tensor | dict[str, Tensor]


def _batch_prediction(value: object, size: int) -> Prediction:
    if isinstance(value, Tensor):
        if value.ndim == 0 or value.shape[0] != size:
            raise ValueError(f"Inference predictions must start with batch size {size}")
        return value
    if isinstance(value, Mapping) and value:
        output: dict[str, Tensor] = {}
        for key, tensor in value.items():
            if not isinstance(key, str) or not isinstance(tensor, Tensor):
                raise TypeError("Inference output mappings require string keys and tensors")
            if tensor.ndim == 0 or tensor.shape[0] != size:
                raise ValueError(f"Inference prediction {key!r} must start with batch size {size}")
            output[key] = tensor
        return output
    raise TypeError("Inference requires a tensor or a nonempty mapping of tensors")


def _merge_outputs(outputs: list[Prediction]) -> Prediction:
    first = outputs[0]
    if len(outputs) == 1:
        return first
    if isinstance(first, Tensor):
        tensors = []
        for output in outputs:
            if not isinstance(output, Tensor):
                raise TypeError("Model output type changed between inference batches")
            tensors.append(output)
        return torch.cat(tensors, dim=0)

    columns: dict[str, list[Tensor]] = {key: [] for key in first}
    for output in outputs:
        if not isinstance(output, dict) or output.keys() != first.keys():
            raise ValueError("Model output keys changed between inference batches")
        for key, tensor in output.items():
            columns[key].append(tensor)
    return {key: torch.cat(tensors, dim=0) for key, tensors in columns.items()}


def infer(
    inputs: Sample | Sequence[Sample],
    *,
    model: nn.Module,
    transform: Callable[[Sample], Sample] | None = None,
    batch_size: int | None = None,
    device: str | torch.device | None = None,
) -> Prediction:
    """Predict from unbatched samples and return one tensor or tensor mapping.

    Apply the transform to each sample before stacking. An explicit device moves the
    model and batches. Otherwise batches follow the model's existing device when known.
    """
    if not isinstance(model, nn.Module):
        raise TypeError("pipelines.infer requires an initialized torch.nn.Module")
    if transform is not None and not callable(transform):
        raise TypeError("Inference transform must be callable")
    samples = (inputs,) if isinstance(inputs, (RadioTensor, Tensor)) else inputs
    if not isinstance(samples, Sequence) or isinstance(samples, (str, bytes)) or not samples:
        raise ValueError("pipelines.infer requires at least one unbatched sample")
    size = len(samples) if batch_size is None else batch_size
    if isinstance(size, bool) or not isinstance(size, int) or size < 1:
        raise ValueError("batch_size must be a positive integer")
    if device is not None:
        model.to(device)
    model_tensor = next(chain(model.parameters(), model.buffers()), None)
    resolved_device = model_tensor.device if device is None and model_tensor is not None else device

    modes = [(module, module.training) for module in model.modules()]
    outputs = []
    try:
        model.eval()
        with torch.no_grad():
            for start in range(0, len(samples), size):
                batch_items = []
                for sample in samples[start : start + size]:
                    value = transform(sample) if transform is not None else sample
                    tensor = value.as_tensor() if isinstance(value, RadioTensor) else value
                    if not isinstance(tensor, Tensor):
                        raise TypeError("Inference samples and transforms must provide tensors")
                    batch_items.append(tensor)
                batch = torch.stack(batch_items)
                if resolved_device is not None:
                    batch = batch.to(resolved_device)
                outputs.append(_batch_prediction(model(batch), len(batch_items)))
    finally:
        for module, was_training in modes:
            module.training = was_training
    return _merge_outputs(outputs)
