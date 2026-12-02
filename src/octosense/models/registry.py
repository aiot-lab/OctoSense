"""Internal registry of canonical dataset-agnostic model architectures."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING, Any

from octosense.models._task_head import TASK_HEAD_OVERRIDE_KEYS, normalize_target_schema
from octosense.models.families.image_like.classifiers import (
    AlexNetClassifier,
    DenseNetClassifier,
    SLNetClassifier,
    SwinTinyClassifier,
)
from octosense.models.families.image_like.resnet import ResNet18
from octosense.models.families.reference.cnn1d import SimpleCNN1D
from octosense.models.families.reference.mlp import MLPClassifier
from octosense.models.families.sequence.classifiers import (
    CNNGRUClassifier,
    GaitFiClassifier,
    LaxCatClassifier,
    LSTMClassifier,
    MATLABCNNClassifier,
    PatchTSTClassifier,
    THATClassifier,
    TimeSformer1DClassifier,
    TransformerClassifier,
)
from octosense.models.families.sequence.resnet1d import ResNet1D
from octosense.models.families.sequence.rfnet import RFNet
from octosense.models.families.sequence.units import (
    DEFAULT_UNITS_K_LIST,
    DEFAULT_UNITS_STRIDE_LIST,
    DEFAULT_UNITS_WINDOW_LIST,
    UniTS,
)
from octosense.models.weights.loaders import get_default_weights_id

if TYPE_CHECKING:
    import torch

    _ModelFactory = Callable[..., torch.nn.Module]
else:
    _ModelFactory = Callable[..., Any]


def _normalize_bool(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, Integral):
        numeric = int(value)
        if numeric in {0, 1}:
            return bool(numeric)
        raise ValueError(f"Boolean override must be bool or 0/1, got {value!r}")
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in {"true", "1", "yes", "on"}:
            return True
        if normalized in {"false", "0", "no", "off"}:
            return False
        raise ValueError(f"Cannot parse boolean override from string {value!r}")
    raise TypeError(f"Boolean override must be bool, 0/1, or bool string, got {type(value)!r}")


def _normalize_positive_int(value: Any, *, key: str, owner: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral):
        raise ValueError(f"{owner} {key} must be a positive int, got {value!r}")
    parsed = int(value)
    if parsed <= 0:
        raise ValueError(f"{owner} {key} must be a positive int, got {parsed}")
    return parsed


def _normalize_int_tuple(
    value: Any,
    *,
    key: str,
    expected_len: int | None = None,
) -> tuple[int, ...]:
    if not isinstance(value, (list, tuple)):
        raise TypeError(f"{key} must be a sequence of ints, got {type(value)!r}")
    normalized = tuple(int(item) for item in value)
    if expected_len is not None and len(normalized) != expected_len:
        raise ValueError(f"{key} must contain exactly {expected_len} ints, got {normalized}")
    return normalized


def _normalize_task_overrides(
    entry_overrides: Mapping[str, Any],
    *,
    owner: str,
    supports_structured_output: bool,
) -> dict[str, Any]:
    normalized: dict[str, Any] = {}
    target_schema = normalize_target_schema(entry_overrides, owner=owner)
    if target_schema is not None:
        if not supports_structured_output:
            raise ValueError(
                f"{owner} only supports classification via num_classes and does not accept "
                "target_schema or pose overrides."
            )
        normalized["target_schema"] = target_schema
        return normalized
    if "num_classes" in entry_overrides and entry_overrides["num_classes"] is not None:
        normalized["num_classes"] = _normalize_positive_int(
            entry_overrides["num_classes"], key="num_classes", owner=owner
        )
        return normalized
    partial_pose_keys = sorted(
        key
        for key in TASK_HEAD_OVERRIDE_KEYS
        if key != "num_classes" and entry_overrides.get(key) is not None
    )
    if partial_pose_keys:
        if not supports_structured_output:
            raise ValueError(f"{owner} does not accept entry overrides {partial_pose_keys!r}")
        for key in partial_pose_keys:
            value = entry_overrides[key]
            if key == "predict_bbox":
                normalized[key] = _normalize_bool(value)
            elif key in {"joint_dims", "keypoint_dims"}:
                normalized[key] = _normalize_positive_int(value, key=key, owner=owner)
    return normalized


def _normalize_image_overrides(
    entry_overrides: Mapping[str, Any],
    *,
    owner: str,
    supports_structured_output: bool = False,
    optional_int_keys: set[str] | None = None,
    optional_float_keys: set[str] | None = None,
) -> dict[str, Any]:
    normalized = _normalize_task_overrides(
        entry_overrides, owner=owner, supports_structured_output=supports_structured_output
    )
    int_keys = {"in_channels"} | (optional_int_keys or set())
    float_keys = optional_float_keys or set()
    for key, value in entry_overrides.items():
        if key in TASK_HEAD_OVERRIDE_KEYS:
            continue
        if key == "in_channels":
            normalized[key] = _normalize_positive_int(value, key=key, owner=owner)
        elif key in int_keys:
            normalized[key] = int(value)
        elif key in float_keys:
            normalized[key] = float(value)
        else:
            raise ValueError(f"{owner} does not accept entry override '{key}'")
    return normalized


def _normalize_resnet18_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_image_overrides(
        entry_overrides, owner="resnet18", supports_structured_output=True
    )


def _normalize_densenet_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_image_overrides(entry_overrides, owner="densenet")


def _normalize_alexnet_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_image_overrides(
        entry_overrides, owner="alexnet", optional_float_keys={"dropout"}
    )


def _normalize_swin_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_image_overrides(
        entry_overrides,
        owner="swin",
        optional_int_keys={"embed_dim", "patch_size", "depth", "num_heads"},
        optional_float_keys={"dropout"},
    )


def _normalize_slnet_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_image_overrides(
        entry_overrides,
        owner="slnet",
        optional_int_keys={"hidden_dim"},
        optional_float_keys={"dropout"},
    )


def _normalize_resnet1d_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_image_overrides(
        entry_overrides, owner="resnet1d", supports_structured_output=True
    )


def _normalize_rfcrate_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    owner = "rf_crate"
    normalized = _normalize_task_overrides(
        entry_overrides, owner=owner, supports_structured_output=True
    )
    for key, value in entry_overrides.items():
        if key in TASK_HEAD_OVERRIDE_KEYS:
            continue
        if key in {"in_channels", "num_subspace", "feature_dim"}:
            normalized[key] = _normalize_positive_int(value, key=key, owner=owner)
        elif key in {"image_size", "patch_size"}:
            dims = _normalize_int_tuple(value, key=key, expected_len=2)
            if dims[0] <= 0 or dims[1] <= 0:
                raise ValueError(f"{owner} {key} entries must be positive, got {dims}")
            normalized[key] = dims
        elif key == "ssr_lambda":
            normalized[key] = float(value)
        elif key == "ssr":
            normalized[key] = _normalize_bool(value)
        elif key in {
            "relu_type",
            "feedforward",
            "patch_embedding_method",
            "mlp_head_type",
            "output_type",
        }:
            normalized[key] = str(value)
        else:
            raise ValueError(f"{owner} does not accept entry override '{key}'")
    return normalized


def _normalize_sequence_overrides(
    entry_overrides: Mapping[str, Any],
    *,
    owner: str,
    supports_structured_output: bool = False,
    supports_in_channels: bool = False,
    supports_input_shape: bool = True,
    optional_int_keys: set[str] | None = None,
    optional_float_keys: set[str] | None = None,
    optional_bool_keys: set[str] | None = None,
) -> dict[str, Any]:
    normalized = _normalize_task_overrides(
        entry_overrides, owner=owner, supports_structured_output=supports_structured_output
    )
    int_keys = set(optional_int_keys or set())
    float_keys = set(optional_float_keys or set())
    bool_keys = set(optional_bool_keys or set())
    for key, value in entry_overrides.items():
        if key in TASK_HEAD_OVERRIDE_KEYS:
            continue
        if key == "input_shape" and supports_input_shape:
            shape = _normalize_int_tuple(value, key=key, expected_len=2)
            if shape[0] <= 0 or shape[1] <= 0:
                raise ValueError(f"{owner} input_shape must be positive, got {shape}")
            normalized[key] = shape
        elif key == "in_channels" and supports_in_channels:
            normalized[key] = _normalize_positive_int(value, key=key, owner=owner)
        elif key in int_keys:
            normalized[key] = int(value)
        elif key in float_keys:
            normalized[key] = float(value)
        elif key in bool_keys:
            normalized[key] = _normalize_bool(value)
        else:
            raise ValueError(f"{owner} does not accept entry override '{key}'")
    if (
        "input_shape" in normalized
        and "in_channels" in normalized
        and normalized["input_shape"][1] != normalized["in_channels"]
    ):
        raise ValueError(
            f"{owner} conflicting input_shape={normalized['input_shape']} "
            f"and in_channels={normalized['in_channels']}"
        )
    return normalized


def _normalize_cnn1d_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="cnn1d",
        supports_in_channels=True,
        supports_input_shape=False,
        optional_int_keys={"hidden_dim", "num_layers", "kernel_size"},
        optional_float_keys={"dropout"},
    )


def _normalize_lstm_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="lstm",
        supports_in_channels=True,
        optional_int_keys={"hidden_dim", "num_layers"},
        optional_float_keys={"dropout"},
        optional_bool_keys={"bidirectional"},
    )


def _normalize_cnn_gru_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="cnn_gru",
        supports_in_channels=True,
        optional_int_keys={"hidden_dim", "conv_channels", "kernel_size", "num_layers"},
        optional_float_keys={"dropout"},
    )


def _normalize_gaitfi_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="gaitfi",
        supports_in_channels=True,
        optional_int_keys={"hidden_dim", "conv_channels", "kernel_size", "num_layers"},
        optional_float_keys={"dropout"},
    )


def _normalize_matlab_cnn_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="matlab_cnn",
        supports_in_channels=True,
        optional_int_keys={"hidden_dim"},
        optional_float_keys={"dropout"},
    )


def _normalize_rfnet_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="rfnet",
        supports_structured_output=True,
        supports_in_channels=True,
        optional_int_keys={"hidden_dim"},
        optional_float_keys={"dropout"},
        optional_bool_keys={"recurrent_batch_first"},
    )


def _normalize_stfnet_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    owner = "stfnet"
    normalized = _normalize_task_overrides(
        entry_overrides, owner=owner, supports_structured_output=True
    )
    for key, value in entry_overrides.items():
        if key in TASK_HEAD_OVERRIDE_KEYS:
            continue
        if key == "input_shape":
            shape = _normalize_int_tuple(value, key=key, expected_len=2)
            if shape[0] <= 0 or shape[1] <= 0:
                raise ValueError(f"{owner} input_shape must be positive, got {shape}")
            normalized[key] = shape
        elif key in {"sensor_num", "feature_dim", "batch_size"}:
            normalized[key] = _normalize_positive_int(value, key=key, owner=owner)
        elif key == "act_domain":
            act_domain = str(value).strip().lower()
            if act_domain not in {"freq", "time"}:
                raise ValueError(f"{owner} act_domain must be 'freq' or 'time', got {act_domain!r}")
            normalized[key] = act_domain
        elif key in {"gen_fft_n", "gen_fft_n2"}:
            fft_sizes = _normalize_int_tuple(value, key=key, expected_len=4)
            if any(size <= 0 for size in fft_sizes):
                raise ValueError(f"{owner} {key} entries must be positive, got {fft_sizes}")
            normalized[key] = fft_sizes
        else:
            raise ValueError(f"{owner} does not accept entry override '{key}'")

    sensor_num_eff = int(normalized.get("sensor_num", 3))
    feature_dim_eff = int(normalized.get("feature_dim", 72))
    if feature_dim_eff % sensor_num_eff != 0:
        raise ValueError(
            f"{owner} feature_dim must be divisible by sensor_num "
            f"(got feature_dim={feature_dim_eff}, sensor_num={sensor_num_eff})"
        )
    if "input_shape" in normalized and normalized["input_shape"][1] % sensor_num_eff != 0:
        raise ValueError(
            f"{owner} input_shape[1] (feature) must be divisible by sensor_num "
            f"(got feature={normalized['input_shape'][1]}, sensor_num={sensor_num_eff})"
        )
    return normalized


def _normalize_units_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    owner = "units"
    normalized = _normalize_task_overrides(
        entry_overrides, owner=owner, supports_structured_output=True
    )
    for key, value in entry_overrides.items():
        if key in TASK_HEAD_OVERRIDE_KEYS:
            continue
        if key == "input_shape":
            shape = _normalize_int_tuple(value, key=key, expected_len=2)
            if shape[0] <= 0 or shape[1] <= 0:
                raise ValueError(f"{owner} input_shape must be positive, got {shape}")
            normalized[key] = shape
        elif key in {"layer_num", "hidden_channel"}:
            normalized[key] = _normalize_positive_int(value, key=key, owner=owner)
        elif key in {"window_list", "stride_list", "k_list"}:
            seq = _normalize_int_tuple(value, key=key)
            if not seq or any(item <= 0 for item in seq):
                raise ValueError(f"{owner} {key} must contain positive ints, got {seq}")
            normalized[key] = seq
        else:
            raise ValueError(f"{owner} does not accept entry override '{key}'")

    windows = normalized.get("window_list", DEFAULT_UNITS_WINDOW_LIST)
    strides = normalized.get("stride_list", DEFAULT_UNITS_STRIDE_LIST)
    ks = normalized.get("k_list", DEFAULT_UNITS_K_LIST)
    if len(windows) != len(strides) or len(windows) != len(ks):
        raise ValueError(
            f"{owner} window_list, stride_list, and k_list must have equal length, "
            f"got {(len(windows), len(strides), len(ks))}"
        )
    for w, k in zip(windows, ks, strict=True):
        if k > w // 2:
            raise ValueError(
                f"{owner} requires k <= window // 2 for every scale, got k={k} for window={w}"
            )
    min_time = max(windows)
    if "input_shape" in normalized and normalized["input_shape"][0] < min_time:
        raise ValueError(
            f"{owner} input_shape requires time >= {min_time}, got {normalized['input_shape']}"
        )
    return normalized


def _normalize_laxcat_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="laxcat",
        optional_int_keys={"hidden_dim", "kernel_size", "stride"},
    )


def _normalize_transformer_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="transformer",
        optional_int_keys={"hidden_dim", "depth", "num_heads"},
        optional_float_keys={"dropout"},
    )


def _normalize_that_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="that",
        optional_int_keys={"hidden_dim", "depth", "num_heads", "conv_channels", "kernel_size"},
        optional_float_keys={"dropout"},
    )


def _normalize_patchtst_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="patchtst",
        optional_int_keys={"hidden_dim", "patch_size", "depth", "num_heads"},
        optional_float_keys={"dropout"},
    )


def _normalize_timesformer1d_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    return _normalize_sequence_overrides(
        entry_overrides,
        owner="timesformer1d",
        optional_int_keys={"hidden_dim", "depth", "num_heads"},
        optional_float_keys={"dropout"},
    )


def _normalize_mlp_overrides(entry_overrides: Mapping[str, Any]) -> dict[str, Any]:
    owner = "mlp"
    normalized = _normalize_task_overrides(
        entry_overrides, owner=owner, supports_structured_output=False
    )
    for key, value in entry_overrides.items():
        if key in TASK_HEAD_OVERRIDE_KEYS:
            continue
        if key == "input_dim":
            normalized[key] = _normalize_positive_int(value, key=key, owner=owner)
        elif key == "hidden_dims":
            normalized[key] = _normalize_int_tuple(value, key=key)
        elif key == "dropout":
            normalized[key] = float(value)
        elif key == "adaptive_shape":
            shape = _normalize_int_tuple(value, key=key)
            if not shape or any(dim <= 0 for dim in shape):
                raise ValueError(f"{owner} adaptive_shape must contain positive ints, got {shape}")
            normalized[key] = shape
        else:
            raise ValueError(f"{owner} does not accept entry override '{key}'")
    return normalized


def _build_rfcrate_model(**kwargs: Any) -> torch.nn.Module:
    from octosense.models.families.rfcrate import RFCRateModel

    return RFCRateModel(**kwargs)


def _build_stfnet_model(**kwargs: Any) -> torch.nn.Module:
    from octosense.models.families.sequence.stfnet import STFNet

    return STFNet(**kwargs)


@dataclass(frozen=True)
class ModelRegistration:
    """Registry entry binding one canonical model ID to its factory and boundary."""

    model_id: str
    family: str
    task: str
    factory: _ModelFactory
    boundary_id: str
    entry_override_normalizer: Callable[[Mapping[str, Any]], dict[str, Any]]
    description: str
    default_weights_id: str | None = None


_MODEL_REGISTRY: dict[str, ModelRegistration] = {
    "alexnet": ModelRegistration(
        model_id="alexnet",
        family="image_like",
        task="classification",
        factory=AlexNetClassifier,
        boundary_id="alexnet",
        entry_override_normalizer=_normalize_alexnet_overrides,
        description="Canonical AlexNet-style image-like classifier with configurable channels.",
    ),
    "cnn1d": ModelRegistration(
        model_id="cnn1d",
        family="sequence",
        task="classification",
        factory=SimpleCNN1D,
        boundary_id="cnn1d",
        entry_override_normalizer=_normalize_cnn1d_overrides,
        description="Canonical Conv1D baseline for time-major BTF sequence tensors.",
    ),
    "cnn_gru": ModelRegistration(
        model_id="cnn_gru",
        family="sequence",
        task="classification",
        factory=CNNGRUClassifier,
        boundary_id="cnn_gru",
        entry_override_normalizer=_normalize_cnn_gru_overrides,
        description="Canonical CNN-GRU classifier for real-valued BTF sequence features.",
    ),
    "densenet": ModelRegistration(
        model_id="densenet",
        family="image_like",
        task="classification",
        factory=DenseNetClassifier,
        boundary_id="densenet",
        entry_override_normalizer=_normalize_densenet_overrides,
        description="Canonical DenseNet-121 image-like classifier with configurable channels.",
    ),
    "gaitfi": ModelRegistration(
        model_id="gaitfi",
        family="sequence",
        task="classification",
        factory=GaitFiClassifier,
        boundary_id="gaitfi",
        entry_override_normalizer=_normalize_gaitfi_overrides,
        description="Canonical GaitFi-style temporal convolution/recurrent classifier.",
    ),
    "laxcat": ModelRegistration(
        model_id="laxcat",
        family="sequence",
        task="classification",
        factory=LaxCatClassifier,
        boundary_id="laxcat",
        entry_override_normalizer=_normalize_laxcat_overrides,
        description="Canonical LAXCAT-style attentive classifier for RF time-series features.",
    ),
    "lstm": ModelRegistration(
        model_id="lstm",
        family="sequence",
        task="classification",
        factory=LSTMClassifier,
        boundary_id="lstm",
        entry_override_normalizer=_normalize_lstm_overrides,
        description="Canonical real-valued LSTM classifier for BTF sequence features.",
    ),
    "matlab_cnn": ModelRegistration(
        model_id="matlab_cnn",
        family="sequence",
        task="classification",
        factory=MATLABCNNClassifier,
        boundary_id="matlab_cnn",
        entry_override_normalizer=_normalize_matlab_cnn_overrides,
        description="Canonical MATLAB-CNN-style 2D convolutional baseline over BTF feature maps.",
    ),
    "mlp": ModelRegistration(
        model_id="mlp",
        family="reference",
        task="classification",
        factory=MLPClassifier,
        boundary_id="mlp",
        entry_override_normalizer=_normalize_mlp_overrides,
        description="Canonical MLP baseline for flattened or adaptively pooled real features.",
    ),
    "patchtst": ModelRegistration(
        model_id="patchtst",
        family="sequence",
        task="classification",
        factory=PatchTSTClassifier,
        boundary_id="patchtst",
        entry_override_normalizer=_normalize_patchtst_overrides,
        description="Canonical PatchTST-style temporal patch classifier for RF time series.",
    ),
    "resnet18": ModelRegistration(
        model_id="resnet18",
        family="image_like",
        task="classification_or_structured",
        factory=ResNet18,
        boundary_id="resnet18",
        entry_override_normalizer=_normalize_resnet18_overrides,
        description="Canonical ResNet18 backbone supporting classification and structured outputs.",
        default_weights_id=get_default_weights_id("resnet18"),
    ),
    "resnet1d": ModelRegistration(
        model_id="resnet1d",
        family="sequence",
        task="classification_or_structured",
        factory=ResNet1D,
        boundary_id="resnet1d",
        entry_override_normalizer=_normalize_resnet1d_overrides,
        description="Canonical 1D ResNet18 backbone for BCL (channel, time) RF inputs.",
    ),
    "rf_crate": ModelRegistration(
        model_id="rf_crate",
        family="rfcrate",
        task="classification_or_structured",
        factory=_build_rfcrate_model,
        boundary_id="rf_crate",
        entry_override_normalizer=_normalize_rfcrate_overrides,
        description="Canonical complex-valued RF-CRATE Vision Transformer for BCHW inputs.",
    ),
    "rfnet": ModelRegistration(
        model_id="rfnet",
        family="sequence",
        task="classification_or_structured",
        factory=RFNet,
        boundary_id="rfnet",
        entry_override_normalizer=_normalize_rfnet_overrides,
        description=(
            "Canonical dual time-frequency RFNet supporting classification and structured outputs."
        ),
    ),
    "slnet": ModelRegistration(
        model_id="slnet",
        family="image_like",
        task="classification",
        factory=SLNetClassifier,
        boundary_id="slnet",
        entry_override_normalizer=_normalize_slnet_overrides,
        description="Canonical spatial-local convolutional classifier for RF feature maps.",
    ),
    "stfnet": ModelRegistration(
        model_id="stfnet",
        family="sequence",
        task="classification_or_structured",
        factory=_build_stfnet_model,
        boundary_id="stfnet",
        entry_override_normalizer=_normalize_stfnet_overrides,
        description="Canonical Short-Time Fourier Neural Network for BTF sequence inputs.",
    ),
    "swin": ModelRegistration(
        model_id="swin",
        family="image_like",
        task="classification",
        factory=SwinTinyClassifier,
        boundary_id="swin",
        entry_override_normalizer=_normalize_swin_overrides,
        description="Canonical Swin-style patch-transformer classifier for image-like RF maps.",
    ),
    "that": ModelRegistration(
        model_id="that",
        family="sequence",
        task="classification",
        factory=THATClassifier,
        boundary_id="that",
        entry_override_normalizer=_normalize_that_overrides,
        description="Canonical THAT-style temporal hybrid attention classifier.",
    ),
    "timesformer1d": ModelRegistration(
        model_id="timesformer1d",
        family="sequence",
        task="classification",
        factory=TimeSformer1DClassifier,
        boundary_id="timesformer1d",
        entry_override_normalizer=_normalize_timesformer1d_overrides,
        description="Canonical TimeSformer-inspired classifier for BTF sequence features.",
    ),
    "transformer": ModelRegistration(
        model_id="transformer",
        family="sequence",
        task="classification",
        factory=TransformerClassifier,
        boundary_id="transformer",
        entry_override_normalizer=_normalize_transformer_overrides,
        description="Canonical Transformer encoder classifier for BTF sequence features.",
    ),
    "units": ModelRegistration(
        model_id="units",
        family="sequence",
        task="classification_or_structured",
        factory=UniTS,
        boundary_id="units",
        entry_override_normalizer=_normalize_units_overrides,
        description="Canonical UniTS multi-scale Fourier network for BTF sequence inputs.",
    ),
}

_MODEL_ALIASES: dict[str, str] = {
    "crate_small": "rf_crate",
    "rf_crate_small": "rf_crate",
    "alex_net": "alexnet",
    "dense_net": "densenet",
    "dense_net121": "densenet",
    "densenet121": "densenet",
    "slnet_standard": "slnet",
    "swin_t": "swin",
    "swin_tiny": "swin",
    "swint": "swin",
    "gaitfi_crnn": "gaitfi",
    "gaitfi_lrcn": "gaitfi",
    "gaitfi_lstm": "gaitfi",
    "hartrans": "that",
    "official_matlab_cnn": "matlab_cnn",
    "simplecnn": "cnn1d",
    "simple_cnn": "cnn1d",
    "time_sformer_1d": "timesformer1d",
    "timesformer": "timesformer1d",
    "timesformer_1d": "timesformer1d",
    "vit": "patchtst",
    "vision_transformer": "patchtst",
    "vit_1d": "patchtst",
    "resnet18_1d": "resnet1d",
}


def list_models() -> list[str]:
    """Return sorted canonical model identifiers registered in ``octosense.models``."""
    return sorted(_MODEL_REGISTRY)


def _normalize_model_id(model_id: str) -> str:
    normalized = model_id.strip().lower().replace("-", "_")
    return _MODEL_ALIASES.get(normalized, normalized)


def _get_model_registration(model_id: str) -> ModelRegistration:
    normalized = _normalize_model_id(model_id)
    try:
        return _MODEL_REGISTRY[normalized]
    except KeyError as exc:
        supported = ", ".join(list_models())
        raise ValueError(f"Unsupported model '{model_id}'. Supported: {supported}") from exc


def _normalize_entry_overrides(
    model_id: str,
    *,
    entry_overrides: Mapping[str, Any] | None = None,
    **kwargs: Any,
) -> dict[str, Any]:
    merged: dict[str, Any] = {}
    if entry_overrides is not None:
        merged.update(dict(entry_overrides))
    duplicate_keys = set(merged).intersection(kwargs)
    if duplicate_keys:
        duplicates = ", ".join(sorted(duplicate_keys))
        raise ValueError(f"Duplicate entry override keys provided twice: {duplicates}")
    merged.update(kwargs)
    merged = {key: value for key, value in merged.items() if value is not None}
    registration = _get_model_registration(model_id)
    return registration.entry_override_normalizer(merged)


def _build_model_from_normalized(
    model_id: str,
    normalized_overrides: Mapping[str, Any],
    *,
    weights_id: str | None = None,
) -> torch.nn.Module:
    registration = _get_model_registration(model_id)
    factory_kwargs = dict(normalized_overrides)
    if weights_id is not None:
        factory_kwargs["weights_id"] = weights_id
    return registration.factory(**factory_kwargs)
