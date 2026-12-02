"""Declarative, dataset-agnostic model-boundary contracts and validators."""

from __future__ import annotations

from collections.abc import Buffer, Mapping
from dataclasses import asdict, dataclass
from numbers import Integral
from typing import Literal, Protocol, SupportsIndex, SupportsInt, runtime_checkable

import torch
from torch import nn

from octosense.core.contracts.model import ModelInputContract, ModelOutputContract
from octosense.core.errors import DimensionError
from octosense.models._task_head import normalize_target_schema

ArchetypeKind = Literal["image_2d", "conv1d_bcl", "sequence_btf", "mlp"]
SequenceShapeMode = Literal["fixed_shape", "shape_or_feature", "feature_only"]
DtypeKind = Literal["real", "complex"]


@runtime_checkable
class _SupportsTrunc(Protocol):
    def __trunc__(self) -> int: ...


def _dimension_int(value: object) -> int:
    if isinstance(value, (str, Buffer, SupportsInt, SupportsIndex, _SupportsTrunc)):
        return int(value)
    raise TypeError(f"Expected an integer-compatible dimension, got {type(value).__name__}")


def _validate_positive_int(value: object, *, key: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{key} must be a positive int, got {value!r}")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{key} must be a positive int, got {parsed}")
    return parsed


def _validate_optional_num_classes(entry_overrides: Mapping[str, object]) -> None:
    if entry_overrides.get("num_classes") is not None:
        _validate_positive_int(entry_overrides["num_classes"], key="num_classes")


def _normalize_optional_int_tuple(
    value: object,
    *,
    key: str,
    expected_len: int | None = None,
) -> tuple[int, ...] | None:
    if value is None:
        return None
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{key} must be a sequence of ints, got {type(value)!r}")
    normalized = tuple(int(item) for item in value)
    if expected_len is not None and len(normalized) != expected_len:
        raise ValueError(f"{key} must contain exactly {expected_len} ints, got {normalized}")
    return normalized


@dataclass(frozen=True)
class ModelBoundarySpec:
    """Resolved boundary metadata for one model family plus entry overrides."""

    model_id: str
    input_contract: ModelInputContract
    output_contract: ModelOutputContract
    required_entry_overrides: tuple[str, ...] = ()
    optional_entry_overrides: tuple[str, ...] = ()
    unresolved_entry_overrides: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, object]:
        """Serialize boundary metadata with nested input and output contract dictionaries."""
        payload = asdict(self)
        payload["input_contract"] = self.input_contract.to_dict()
        payload["output_contract"] = self.output_contract.to_dict()
        return payload


@dataclass(frozen=True)
class ModelArchetypeSpec:
    """Dataset-agnostic topological contract specification for one canonical architecture."""

    model_id: str
    archetype: ArchetypeKind
    dtype_kind: DtypeKind = "real"
    sequence_shape_mode: SequenceShapeMode = "fixed_shape"
    requires_image_size: bool = False
    supports_structured_output: bool = False
    optional_entry_overrides: tuple[str, ...] = ()
    notes: str = ""


MODEL_ARCHETYPE_SPECS: dict[str, ModelArchetypeSpec] = {
    # Image-like 2D (BCHW) architectures
    "resnet18": ModelArchetypeSpec(
        model_id="resnet18",
        archetype="image_2d",
        supports_structured_output=True,
        optional_entry_overrides=("in_channels", "target_schema"),
        notes=(
            "Height and width remain task-specific; only the channel count is fixed once known."
        ),
    ),
    "densenet": ModelArchetypeSpec(
        model_id="densenet",
        archetype="image_2d",
        optional_entry_overrides=("in_channels",),
        notes="DenseNet consumes real BCHW RF feature maps; height and width are task-specific.",
    ),
    "alexnet": ModelArchetypeSpec(
        model_id="alexnet",
        archetype="image_2d",
        optional_entry_overrides=("in_channels", "dropout"),
        notes="AlexNet consumes real BCHW RF feature maps with adaptive spatial pooling.",
    ),
    "swin": ModelArchetypeSpec(
        model_id="swin",
        archetype="image_2d",
        optional_entry_overrides=(
            "in_channels",
            "embed_dim",
            "patch_size",
            "depth",
            "num_heads",
            "dropout",
        ),
        notes="Swin consumes real BCHW maps, partitions spatial patches, and pools tokens.",
    ),
    "slnet": ModelArchetypeSpec(
        model_id="slnet",
        archetype="image_2d",
        optional_entry_overrides=("in_channels", "hidden_dim", "dropout"),
        notes="SLNet consumes real BCHW RF maps through spatial-local convolutional stages.",
    ),
    "rf_crate": ModelArchetypeSpec(
        model_id="rf_crate",
        archetype="image_2d",
        dtype_kind="complex",
        requires_image_size=True,
        supports_structured_output=True,
        optional_entry_overrides=(
            "in_channels",
            "image_size",
            "patch_size",
            "target_schema",
            "ssr",
            "ssr_lambda",
            "num_subspace",
            "feature_dim",
            "relu_type",
            "feedforward",
            "patch_embedding_method",
            "mlp_head_type",
            "output_type",
        ),
        notes="RF-CRATE consumes complex BCHW feature maps with fixed channel and spatial size.",
    ),
    # Channel-first 1D convolution (BCL) architectures
    "resnet1d": ModelArchetypeSpec(
        model_id="resnet1d",
        archetype="conv1d_bcl",
        supports_structured_output=True,
        optional_entry_overrides=("in_channels", "target_schema"),
        notes="ResNet1D consumes real BCL (channel, time) sequences with global temporal pooling.",
    ),
    # Time-major sequence (BTF) architectures
    "cnn1d": ModelArchetypeSpec(
        model_id="cnn1d",
        archetype="sequence_btf",
        sequence_shape_mode="feature_only",
        optional_entry_overrides=(
            "in_channels",
            "hidden_dim",
            "num_layers",
            "kernel_size",
            "dropout",
        ),
        notes="SimpleCNN1D consumes real BTF trajectories with adaptive temporal pooling.",
    ),
    "lstm": ModelArchetypeSpec(
        model_id="lstm",
        archetype="sequence_btf",
        sequence_shape_mode="shape_or_feature",
        optional_entry_overrides=(
            "input_shape",
            "in_channels",
            "hidden_dim",
            "num_layers",
            "dropout",
            "bidirectional",
        ),
        notes="LSTM consumes real BTF sequences; time length may remain dynamic via in_channels.",
    ),
    "cnn_gru": ModelArchetypeSpec(
        model_id="cnn_gru",
        archetype="sequence_btf",
        sequence_shape_mode="shape_or_feature",
        optional_entry_overrides=(
            "input_shape",
            "in_channels",
            "hidden_dim",
            "conv_channels",
            "kernel_size",
            "num_layers",
            "dropout",
        ),
        notes="CNN-GRU consumes real BTF sequences through temporal conv and GRU layers.",
    ),
    "gaitfi": ModelArchetypeSpec(
        model_id="gaitfi",
        archetype="sequence_btf",
        sequence_shape_mode="shape_or_feature",
        optional_entry_overrides=(
            "input_shape",
            "in_channels",
            "hidden_dim",
            "conv_channels",
            "kernel_size",
            "num_layers",
            "dropout",
        ),
        notes="GaitFi consumes real BTF sequences through conv-recurrent temporal fusion.",
    ),
    "matlab_cnn": ModelArchetypeSpec(
        model_id="matlab_cnn",
        archetype="sequence_btf",
        sequence_shape_mode="shape_or_feature",
        optional_entry_overrides=("input_shape", "in_channels", "hidden_dim", "dropout"),
        notes="MATLAB-CNN applies 2D convolutions over real BTF sequence maps.",
    ),
    "rfnet": ModelArchetypeSpec(
        model_id="rfnet",
        archetype="sequence_btf",
        sequence_shape_mode="shape_or_feature",
        supports_structured_output=True,
        optional_entry_overrides=(
            "input_shape",
            "in_channels",
            "target_schema",
            "hidden_dim",
            "dropout",
            "recurrent_batch_first",
        ),
        notes="RFNet fuses time-domain and FFT-magnitude BTF branches with bi-attention and CNN.",
    ),
    "stfnet": ModelArchetypeSpec(
        model_id="stfnet",
        archetype="sequence_btf",
        sequence_shape_mode="fixed_shape",
        supports_structured_output=True,
        optional_entry_overrides=(
            "input_shape",
            "target_schema",
            "sensor_num",
            "feature_dim",
            "act_domain",
            "batch_size",
            "gen_fft_n",
            "gen_fft_n2",
        ),
        notes="STFNet fuses multi-resolution STFT branches over fixed-shape real BTF sequences.",
    ),
    "units": ModelArchetypeSpec(
        model_id="units",
        archetype="sequence_btf",
        sequence_shape_mode="fixed_shape",
        supports_structured_output=True,
        optional_entry_overrides=(
            "input_shape",
            "target_schema",
            "layer_num",
            "window_list",
            "stride_list",
            "k_list",
            "hidden_channel",
        ),
        notes="UniTS encodes fixed-shape real BTF sequences with multi-scale Fourier filter banks.",
    ),
    "laxcat": ModelArchetypeSpec(
        model_id="laxcat",
        archetype="sequence_btf",
        sequence_shape_mode="fixed_shape",
        optional_entry_overrides=("input_shape", "hidden_dim", "kernel_size", "stride"),
        notes="LAXCAT consumes fixed-shape real BTF trajectories with cross-variable attention.",
    ),
    "transformer": ModelArchetypeSpec(
        model_id="transformer",
        archetype="sequence_btf",
        sequence_shape_mode="fixed_shape",
        optional_entry_overrides=("input_shape", "hidden_dim", "depth", "num_heads", "dropout"),
        notes="Transformer consumes fixed-shape real BTF trajectories and pools time tokens.",
    ),
    "that": ModelArchetypeSpec(
        model_id="that",
        archetype="sequence_btf",
        sequence_shape_mode="fixed_shape",
        optional_entry_overrides=(
            "input_shape",
            "hidden_dim",
            "depth",
            "num_heads",
            "conv_channels",
            "kernel_size",
            "dropout",
        ),
        notes="THAT consumes fixed-shape real BTF trajectories with temporal hybrid attention.",
    ),
    "patchtst": ModelArchetypeSpec(
        model_id="patchtst",
        archetype="sequence_btf",
        sequence_shape_mode="fixed_shape",
        optional_entry_overrides=(
            "input_shape",
            "hidden_dim",
            "patch_size",
            "depth",
            "num_heads",
            "dropout",
        ),
        notes="PatchTST partitions fixed-shape real BTF trajectories into temporal patches.",
    ),
    "timesformer1d": ModelArchetypeSpec(
        model_id="timesformer1d",
        archetype="sequence_btf",
        sequence_shape_mode="fixed_shape",
        optional_entry_overrides=("input_shape", "hidden_dim", "depth", "num_heads", "dropout"),
        notes="TimeSformer1D applies factorized temporal/feature attention to real BTF sequences.",
    ),
    # Generic flat / adaptive-pool MLP
    "mlp": ModelArchetypeSpec(
        model_id="mlp",
        archetype="mlp",
        optional_entry_overrides=("input_dim", "hidden_dims", "dropout", "adaptive_shape"),
        notes=(
            "MLP flattens real feature tensors after optional adaptive pooling; "
            "when adaptive_shape is provided, axis sizes remain dynamic."
        ),
    ),
}


def _resolve_output_contract(
    spec: ModelArchetypeSpec,
    entry_overrides: Mapping[str, object],
) -> tuple[ModelOutputContract, bool]:
    """Return ``(output_contract, is_task_resolved)`` for ``spec`` and ``entry_overrides``."""
    _validate_optional_num_classes(entry_overrides)
    target_schema = normalize_target_schema(entry_overrides, owner=spec.model_id)
    if target_schema is not None:
        if not spec.supports_structured_output:
            raise ValueError(
                f"Model '{spec.model_id}' only supports classification_logits via num_classes "
                "and does not accept structured target_schema."
            )
        return (
            ModelOutputContract(
                kind="structured_dict",
                required_keys=tuple(target_schema.keys()),
                notes=(
                    f"{spec.model_id} emits structured predictions with keys "
                    f"{tuple(target_schema.keys())}."
                ),
            ),
            True,
        )
    has_num_classes = entry_overrides.get("num_classes") is not None
    return (
        ModelOutputContract(
            kind="classification_logits",
            notes=f"{spec.model_id} emits classification logits shaped (batch, class).",
        ),
        has_num_classes,
    )


def _build_boundary_from_archetype(
    spec: ModelArchetypeSpec,
    entry_overrides: Mapping[str, object],
) -> ModelBoundarySpec:
    output_contract, task_resolved = _resolve_output_contract(spec, entry_overrides)
    unresolved: list[str] = []
    if not task_resolved:
        unresolved.append("num_classes")

    if spec.archetype == "image_2d":
        fixed_sizes: dict[str, int] = {}
        in_channels = entry_overrides.get("in_channels")
        if in_channels is not None:
            fixed_sizes["channel"] = _validate_positive_int(in_channels, key="in_channels")
        else:
            unresolved.append("in_channels")

        if spec.requires_image_size:
            raw_image_size = entry_overrides.get("image_size")
            if raw_image_size is not None:
                image_h, image_w = _normalize_optional_int_tuple(
                    raw_image_size, key="image_size", expected_len=2
                ) or (0, 0)
                fixed_sizes["height"] = _validate_positive_int(image_h, key="image_size[0]")
                fixed_sizes["width"] = _validate_positive_int(image_w, key="image_size[1]")
            else:
                unresolved.append("image_size")

        is_complex = spec.dtype_kind == "complex"
        input_contract = ModelInputContract(
            axes=("channel", "height", "width"),
            dtype_kind=spec.dtype_kind,
            fixed_sizes=fixed_sizes,
            layout="BCHW",
            channel_semantics=(
                "Complex RF feature-map channels aligned via AutoAlign."
                if is_complex
                else (
                    "Real-valued RF feature-map channels stacked along the channel axis "
                    "via AutoAlign."
                )
            ),
            canonicalization_assumption=(
                "Input must preserve complex dtype in channel-first BCHW layout at model entry."
                if is_complex
                else "Input must be a real-valued channel-first BCHW tensor at model entry."
            ),
            notes=spec.notes,
        )
        required = ("num_classes",) if not spec.supports_structured_output else ()
        return ModelBoundarySpec(
            model_id=spec.model_id,
            input_contract=input_contract,
            output_contract=output_contract,
            required_entry_overrides=required,
            optional_entry_overrides=spec.optional_entry_overrides,
            unresolved_entry_overrides=tuple(unresolved),
        )

    if spec.archetype == "conv1d_bcl":
        fixed_sizes = {}
        in_channels = entry_overrides.get("in_channels")
        if in_channels is not None:
            fixed_sizes["channel"] = _validate_positive_int(in_channels, key="in_channels")
        else:
            unresolved.append("in_channels")
        input_contract = ModelInputContract(
            axes=("channel", "time"),
            dtype_kind=spec.dtype_kind,
            fixed_sizes=fixed_sizes,
            layout="BCL",
            channel_semantics="Channel-first 1D sequence features stacked along the channel axis.",
            canonicalization_assumption=(
                "Input must be a real-valued channel-first (channel, time) tensor at model entry."
            ),
            notes=spec.notes,
        )
        return ModelBoundarySpec(
            model_id=spec.model_id,
            input_contract=input_contract,
            output_contract=output_contract,
            required_entry_overrides=(),
            optional_entry_overrides=spec.optional_entry_overrides,
            unresolved_entry_overrides=tuple(unresolved),
        )

    if spec.archetype == "sequence_btf":
        fixed_sizes = {}
        raw_input_shape = entry_overrides.get("input_shape")
        raw_in_channels = entry_overrides.get("in_channels")
        if spec.sequence_shape_mode == "feature_only":
            if raw_in_channels is not None:
                fixed_sizes["feature"] = _validate_positive_int(raw_in_channels, key="in_channels")
            else:
                unresolved.append("in_channels")
        elif spec.sequence_shape_mode == "shape_or_feature":
            if raw_input_shape is not None:
                time_steps, feature_dim = _normalize_optional_int_tuple(
                    raw_input_shape, key="input_shape", expected_len=2
                ) or (0, 0)
                time_steps = _validate_positive_int(time_steps, key="input_shape[0]")
                feature_dim = _validate_positive_int(feature_dim, key="input_shape[1]")
                if raw_in_channels is not None and _dimension_int(raw_in_channels) != feature_dim:
                    raise ValueError(
                        f"{spec.model_id} conflicting input_shape={raw_input_shape} "
                        f"and in_channels={raw_in_channels}"
                    )
                fixed_sizes = {"time": time_steps, "feature": feature_dim}
            elif raw_in_channels is not None:
                fixed_sizes = {
                    "feature": _validate_positive_int(raw_in_channels, key="in_channels")
                }
            else:
                unresolved.append("input_shape")
        else:
            if raw_input_shape is not None:
                time_steps, feature_dim = _normalize_optional_int_tuple(
                    raw_input_shape, key="input_shape", expected_len=2
                ) or (0, 0)
                fixed_sizes = {
                    "time": _validate_positive_int(time_steps, key="input_shape[0]"),
                    "feature": _validate_positive_int(feature_dim, key="input_shape[1]"),
                }
            else:
                unresolved.append("input_shape")

        input_contract = ModelInputContract(
            axes=("time", "feature"),
            dtype_kind=spec.dtype_kind,
            fixed_sizes=fixed_sizes,
            layout="BTF",
            channel_semantics="Time-major sequence features aligned via AutoAlign.",
            canonicalization_assumption=(
                "Input must be a real-valued (time, feature) tensor at model entry."
            ),
            notes=spec.notes,
        )
        required = ("num_classes",) if not spec.supports_structured_output else ()
        return ModelBoundarySpec(
            model_id=spec.model_id,
            input_contract=input_contract,
            output_contract=output_contract,
            required_entry_overrides=required,
            optional_entry_overrides=spec.optional_entry_overrides,
            unresolved_entry_overrides=tuple(unresolved),
        )

    # archetype == "mlp"
    raw_adaptive = entry_overrides.get("adaptive_shape")
    adaptive_shape = (
        None
        if raw_adaptive is None
        else _normalize_optional_int_tuple(raw_adaptive, key="adaptive_shape")
    )
    input_dim = entry_overrides.get("input_dim")
    fixed_sizes = {}
    if adaptive_shape is None:
        if input_dim is not None:
            fixed_sizes["feature"] = _validate_positive_int(input_dim, key="input_dim")
        else:
            unresolved.append("input_dim")
    axes: tuple[str, ...] = (
        ("feature",)
        if adaptive_shape is None
        else tuple(f"feature_dim_{index + 1}" for index in range(len(adaptive_shape)))
    )
    return ModelBoundarySpec(
        model_id=spec.model_id,
        input_contract=ModelInputContract(
            axes=axes,
            dtype_kind="real",
            fixed_sizes=fixed_sizes,
            layout="B*",
            channel_semantics=(
                "Generic real-valued feature tensors flattened after optional adaptive pooling."
            ),
            canonicalization_assumption=(
                "Input must be a real-valued tensor ready for direct flattening at model entry."
            ),
            notes=spec.notes,
        ),
        output_contract=output_contract,
        required_entry_overrides=("num_classes",),
        optional_entry_overrides=spec.optional_entry_overrides,
        unresolved_entry_overrides=tuple(unresolved),
    )


class BaseContractModel(nn.Module):
    """Base PyTorch module with explicit input and output contract metadata."""

    def __init__(
        self,
        *,
        input_contract: ModelInputContract,
        output_contract: ModelOutputContract,
    ) -> None:
        super().__init__()
        if not isinstance(input_contract, ModelInputContract):
            raise TypeError(
                "BaseContractModel expects input_contract to be a ModelInputContract, "
                f"got {type(input_contract)!r}"
            )
        if not isinstance(output_contract, ModelOutputContract):
            raise TypeError(
                "BaseContractModel expects output_contract to be a ModelOutputContract, "
                f"got {type(output_contract)!r}"
            )
        self._input_contract = input_contract
        self._output_contract = output_contract

    @property
    def input_contract(self) -> ModelInputContract:
        """Return the input contract stored on this module."""
        return self._input_contract

    @property
    def output_contract(self) -> ModelOutputContract:
        """Return the output contract stored on this module."""
        return self._output_contract

    def get_input_contract(self) -> ModelInputContract:
        """Return this module's unbatched axes, dtype kind, and fixed input sizes."""
        return self._input_contract

    def get_output_contract(self) -> ModelOutputContract:
        """Return this module's prediction kind and required structured keys."""
        return self._output_contract


class BoundaryBackedModel(BaseContractModel):
    """Base class for registered model families resolved through canonical boundaries."""

    boundary_model_id: str

    def __init__(
        self,
        *,
        boundary_model_id: str | None = None,
        entry_overrides: Mapping[str, object] | None = None,
    ) -> None:
        resolved_model_id = str(boundary_model_id or getattr(self, "boundary_model_id", "")).strip()
        if not resolved_model_id:
            raise ValueError(
                f"{self.__class__.__name__} must provide boundary_model_id during initialization."
            )
        resolved_entry_overrides = (
            {}
            if entry_overrides is None
            else {str(key): value for key, value in entry_overrides.items()}
        )
        boundary = describe_model_boundary(
            resolved_model_id,
            entry_overrides=resolved_entry_overrides,
        )
        super().__init__(
            input_contract=boundary.input_contract,
            output_contract=boundary.output_contract,
        )
        self.boundary_model_id = resolved_model_id
        self._boundary_entry_overrides = resolved_entry_overrides
        self._boundary_spec = boundary

    @property
    def boundary_spec(self) -> ModelBoundarySpec:
        """Return the resolved model boundary captured during construction."""
        return self._boundary_spec

    def boundary_entry_overrides(self) -> Mapping[str, object]:
        """Return a copy of the normalized boundary constructor overrides."""
        return dict(self._boundary_entry_overrides)


def _resolve_model_boundary(
    model_id: str,
    *,
    entry_overrides: Mapping[str, object] | None = None,
    **kwargs: object,
) -> tuple[dict[str, object], ModelBoundarySpec]:
    from octosense.models.registry import (
        _get_model_registration,
        _normalize_entry_overrides,
    )

    normalized = _normalize_entry_overrides(
        model_id,
        entry_overrides=entry_overrides,
        **kwargs,
    )
    registration = _get_model_registration(model_id)
    try:
        spec = MODEL_ARCHETYPE_SPECS[registration.boundary_id]
    except KeyError as exc:
        raise ValueError(
            f"Model '{registration.model_id}' declares unknown boundary_id "
            f"'{registration.boundary_id}'."
        ) from exc
    return normalized, _build_boundary_from_archetype(spec, normalized)


def describe_model_boundary(
    model_id: str,
    *,
    entry_overrides: Mapping[str, object] | None = None,
    **kwargs: object,
) -> ModelBoundarySpec:
    """Resolve model input and output contracts without constructing network parameters."""
    _, boundary = _resolve_model_boundary(
        model_id,
        entry_overrides=entry_overrides,
        **kwargs,
    )
    return boundary


def get_model_input_contract(model: torch.nn.Module | object) -> ModelInputContract:
    """Read and type-check the model's explicit input-contract provider."""
    provider = getattr(model, "get_input_contract", None)
    if callable(provider):
        contract = provider()
        if not isinstance(contract, ModelInputContract):
            raise TypeError(
                f"{model.__class__.__name__}.get_input_contract() must return ModelInputContract"
            )
        return contract
    raise ValueError(
        f"Model {model.__class__.__name__} does not declare a model-entry contract. "
        "Implement get_input_contract()."
    )


def get_model_output_contract(model: torch.nn.Module | object) -> ModelOutputContract:
    """Read and type-check the model's explicit output-contract provider."""
    provider = getattr(model, "get_output_contract", None)
    if callable(provider):
        contract = provider()
        if not isinstance(contract, ModelOutputContract):
            raise TypeError(
                f"{model.__class__.__name__}.get_output_contract() must return ModelOutputContract"
            )
        return contract
    raise ValueError(
        f"Model {model.__class__.__name__} does not declare an output contract. "
        "Implement get_output_contract()."
    )


def validate_model_input(
    tensor: torch.Tensor,
    contract: ModelInputContract,
    *,
    batched: bool = False,
) -> None:
    """Check tensor rank, real or complex dtype kind, and declared fixed axis sizes."""
    expected_axes = contract.batched_axes if batched else contract.axes
    if tensor.ndim != len(expected_axes):
        raise DimensionError(
            f"Model input rank mismatch.\n"
            f"Expected axes: {expected_axes}\n"
            f"Got shape: {tuple(tensor.shape)}\n"
            f"Fix: Ensure the model-entry bridge produces the expected layout."
        )

    if contract.dtype_kind == "real" and tensor.is_complex():
        raise DimensionError(
            f"Model input dtype mismatch.\n"
            f"Expected: real tensor for axes {expected_axes}\n"
            f"Got: {tensor.dtype}\n"
            f"Fix: Convert complex RF tensors to a real-valued model representation "
            f"before model entry."
        )
    if contract.dtype_kind == "complex" and not tensor.is_complex():
        raise DimensionError(
            f"Model input dtype mismatch.\n"
            f"Expected: complex tensor for axes {expected_axes}\n"
            f"Got: {tensor.dtype}\n"
            f"Fix: Preserve complex semantics until model entry for this model family."
        )

    for axis_name, expected_size in contract.fixed_sizes.items():
        axis_idx = expected_axes.index(axis_name)
        actual = int(tensor.shape[axis_idx])
        if actual != expected_size:
            raise DimensionError(
                f"Model input axis '{axis_name}' mismatch.\n"
                f"Expected {axis_name}={expected_size} under axes {expected_axes}\n"
                f"Got shape: {tuple(tensor.shape)}\n"
                f"Fix: Ensure the representation bridge uses the same canonicalization "
                f"assumed by the target model."
            )


def validate_model_entry(
    model: torch.nn.Module | object,
    sample_tensor: torch.Tensor,
) -> ModelInputContract:
    """Validate one unbatched sample and its singleton-batch shape against the model contract."""
    contract = get_model_input_contract(model)
    validate_model_input(sample_tensor, contract, batched=False)
    validate_model_input(sample_tensor.unsqueeze(0), contract, batched=True)
    return contract


def validate_model_output(
    model: torch.nn.Module | object,
    outputs: object,
    *,
    batch_size: int | None = None,
    target_schema: Mapping[str, object] | None = None,
) -> ModelOutputContract:
    """Validate classification logits or required structured predictions against their contract."""
    contract = get_model_output_contract(model)
    if contract.kind == "classification_logits":
        if not torch.is_tensor(outputs):
            raise TypeError(
                f"Classification model {model.__class__.__name__} must return a Tensor, "
                f"got {type(outputs)!r}"
            )
        if outputs.ndim != 2:
            raise DimensionError(
                f"Classification outputs must have shape (batch, class), got {tuple(outputs.shape)}"
            )
        if batch_size is not None and int(outputs.shape[0]) != int(batch_size):
            raise DimensionError(
                "Classification outputs batch mismatch: "
                f"expected {batch_size}, got {int(outputs.shape[0])}"
            )
        return contract

    if not isinstance(outputs, dict):
        raise TypeError(
            f"Structured-output model {model.__class__.__name__} must return dict[str, Tensor], "
            f"got {type(outputs)!r}"
        )
    for key in contract.required_keys:
        if key not in outputs:
            raise KeyError(
                f"Structured-output model {model.__class__.__name__} is missing "
                f"required key '{key}'"
            )
    if batch_size is not None:
        for key in contract.required_keys:
            value = outputs[key]
            if not torch.is_tensor(value):
                raise TypeError(
                    f"Structured-output model key '{key}' must be a Tensor, got {type(value)!r}"
                )
            if value.ndim < 1 or int(value.shape[0]) != int(batch_size):
                raise DimensionError(
                    f"Structured-output model key '{key}' must start with batch={batch_size}, "
                    f"got shape {tuple(value.shape)}"
                )
    expected_shapes = _normalize_output_shapes(target_schema)
    for key, expected_shape in expected_shapes.items():
        value = outputs.get(key)
        if not torch.is_tensor(value):
            continue
        if tuple(value.shape[1:]) != expected_shape:
            raise DimensionError(
                f"Structured-output model key '{key}' shape mismatch after batch axis. "
                f"Expected {expected_shape}, got {tuple(value.shape[1:])}"
            )
    return contract


def _normalize_output_shapes(
    target_schema: Mapping[str, object] | None,
) -> dict[str, tuple[int, ...]]:
    if target_schema is None:
        return {}
    if not isinstance(target_schema, Mapping):
        raise TypeError(f"Unsupported target_schema type: {type(target_schema)!r}")

    normalized: dict[str, tuple[int, ...]] = {}
    for key, shape in target_schema.items():
        normalized_shape = _normalize_output_shape(shape)
        if normalized_shape is not None:
            normalized[str(key)] = normalized_shape
    return normalized


def _normalize_output_shape(shape: object) -> tuple[int, ...] | None:
    if isinstance(shape, torch.Size):
        dims = tuple(int(dim) for dim in shape)
    elif isinstance(shape, (tuple, list)):
        dims = tuple(shape)
    else:
        return None

    normalized: list[int] = []
    for dim in dims:
        if isinstance(dim, int):
            normalized.append(int(dim))
            continue
        text = str(dim).strip()
        if not text:
            continue
        if text.isdigit():
            normalized.append(int(text))
            continue
        return None
    return tuple(normalized) if normalized else None


__all__ = [
    "BaseContractModel",
    "BoundaryBackedModel",
    "MODEL_ARCHETYPE_SPECS",
    "ModelArchetypeSpec",
    "ModelBoundarySpec",
    "_resolve_model_boundary",
    "_validate_positive_int",
    "describe_model_boundary",
    "get_model_input_contract",
    "get_model_output_contract",
    "validate_model_entry",
    "validate_model_input",
    "validate_model_output",
]
