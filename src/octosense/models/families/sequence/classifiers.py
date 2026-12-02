"""Sequence classification families used by canonical model IDs."""

from __future__ import annotations

import torch
import torch.nn as nn

from octosense.models._tensor import apply_tensor_layer
from octosense.models.boundary import BoundaryBackedModel


def _resolve_sequence_dims(
    owner: str,
    input_shape: tuple[int, int] | None,
    in_channels: int | None,
) -> tuple[int | None, int]:
    if input_shape is None and in_channels is None:
        raise ValueError(f"{owner} requires input_shape=(time, feature) or in_channels")
    if input_shape is not None:
        if len(input_shape) != 2:
            raise ValueError(f"{owner} expects input_shape=(time, feature), got {input_shape}")
        time_steps, feature_dim = int(input_shape[0]), int(input_shape[1])
        if time_steps <= 0 or feature_dim <= 0:
            raise ValueError(f"{owner} dimensions must be positive.")
        if in_channels is not None and int(in_channels) != feature_dim:
            raise ValueError(
                f"{owner} conflicting input_shape={input_shape} and in_channels={in_channels}"
            )
        return time_steps, feature_dim
    feature_dim = int(in_channels)  # type: ignore[arg-type]
    if feature_dim <= 0:
        raise ValueError(f"{owner} dimensions must be positive.")
    return None, feature_dim


def _validate_btf_input(
    owner: str,
    x: torch.Tensor,
    *,
    time_steps: int | None,
    feature_dim: int,
) -> None:
    if x.ndim != 3:
        raise ValueError(f"{owner} expects BTF input, got {tuple(x.shape)}")
    if (
        int(x.shape[1]) <= 0
        or (time_steps is not None and int(x.shape[1]) != time_steps)
        or int(x.shape[2]) != feature_dim
    ):
        expected_time = time_steps if time_steps is not None else "*"
        raise ValueError(
            f"{owner} input shape mismatch: "
            f"expected (*,{expected_time},{feature_dim}), got {tuple(x.shape)}"
        )


class LSTMClassifier(BoundaryBackedModel):
    """Canonical real-valued sequence LSTM classifier."""

    boundary_model_id = "lstm"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int] | None = None,
        in_channels: int | None = None,
        num_classes: int,
        hidden_dim: int = 128,
        num_layers: int = 1,
        bidirectional: bool = False,
        dropout: float = 0.0,
    ) -> None:
        """Construct a batch-first recurrent encoder and a final-time-step classifier.

        Args:
            input_shape (tuple[int, int] | None): Optional fixed ``(time, feature)`` dimensions.
            in_channels (int | None): Per-step feature count for variable-length time sequences.
            num_classes (int): Number of output classification logits.
            hidden_dim (int): Hidden representation width.
            num_layers (int): Number of stacked recurrent layers.
            bidirectional (bool): Whether the recurrent encoder uses both temporal directions.
            dropout (float): Dropout probability used in the declared layers.
        """
        time_steps, feature_dim = _resolve_sequence_dims("LSTMClassifier", input_shape, in_channels)
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        num_layers = int(num_layers)
        bidirectional = bool(bidirectional)
        dropout = float(dropout)
        if hidden_dim <= 0 or num_layers <= 0:
            raise ValueError("LSTMClassifier dimensions must be positive.")
        overrides: dict[str, object] = {
            "num_classes": num_classes,
            "hidden_dim": hidden_dim,
            "num_layers": num_layers,
            "bidirectional": bidirectional,
            "dropout": dropout,
        }
        if time_steps is not None:
            overrides["input_shape"] = (time_steps, feature_dim)
        else:
            overrides["in_channels"] = feature_dim
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=overrides,
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.num_classes = num_classes
        self.lstm = nn.LSTM(
            input_size=feature_dim,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        head_dim = hidden_dim * (2 if bidirectional else 1)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(head_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify the output at the final input time step of a real-valued temporal sequence."""
        _validate_btf_input(
            "LSTMClassifier",
            x,
            time_steps=self.time_steps,
            feature_dim=self.feature_dim,
        )
        outputs, _ = self.lstm(x.float())
        return apply_tensor_layer(self.classifier, outputs[:, -1, :])


class CNNGRUClassifier(BoundaryBackedModel):
    """Canonical generic CNN-GRU classifier for BTF sequence features."""

    boundary_model_id = "cnn_gru"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int] | None = None,
        in_channels: int | None = None,
        num_classes: int,
        hidden_dim: int = 128,
        conv_channels: int = 64,
        kernel_size: int = 5,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        """Construct temporal convolutions followed by a GRU classification head."""
        time_steps, feature_dim = _resolve_sequence_dims(
            "CNNGRUClassifier", input_shape, in_channels
        )
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        conv_channels = int(conv_channels)
        kernel_size = int(kernel_size)
        num_layers = int(num_layers)
        dropout = float(dropout)
        overrides: dict[str, object] = {
            "num_classes": num_classes,
            "hidden_dim": hidden_dim,
            "conv_channels": conv_channels,
            "kernel_size": kernel_size,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        if time_steps is not None:
            overrides["input_shape"] = (time_steps, feature_dim)
        else:
            overrides["in_channels"] = feature_dim
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=overrides,
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.temporal_conv = nn.Sequential(
            nn.Conv1d(
                feature_dim,
                conv_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.gru = nn.GRU(
            input_size=conv_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify the final GRU state after temporal convolution."""
        _validate_btf_input(
            "CNNGRUClassifier",
            x,
            time_steps=self.time_steps,
            feature_dim=self.feature_dim,
        )
        conv = self.temporal_conv(x.float().transpose(1, 2)).transpose(1, 2)
        outputs, _ = self.gru(conv)
        return apply_tensor_layer(self.classifier, outputs[:, -1, :])


class GaitFiClassifier(BoundaryBackedModel):
    """GaitFi-style temporal convolution + recurrent classifier for BTF gait traces."""

    boundary_model_id = "gaitfi"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int] | None = None,
        in_channels: int | None = None,
        num_classes: int,
        hidden_dim: int = 128,
        conv_channels: int = 64,
        kernel_size: int = 5,
        num_layers: int = 1,
        dropout: float = 0.2,
    ) -> None:
        """Construct a temporal convolutional encoder followed by a recurrent gait classifier."""
        time_steps, feature_dim = _resolve_sequence_dims(
            "GaitFiClassifier", input_shape, in_channels
        )
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        conv_channels = int(conv_channels)
        kernel_size = int(kernel_size)
        num_layers = int(num_layers)
        dropout = float(dropout)
        if min(feature_dim, num_classes, hidden_dim, conv_channels, kernel_size, num_layers) <= 0:
            raise ValueError("GaitFiClassifier dimensions must be positive.")
        overrides: dict[str, object] = {
            "num_classes": num_classes,
            "hidden_dim": hidden_dim,
            "conv_channels": conv_channels,
            "kernel_size": kernel_size,
            "num_layers": num_layers,
            "dropout": dropout,
        }
        if time_steps is not None:
            overrides["input_shape"] = (time_steps, feature_dim)
        else:
            overrides["in_channels"] = feature_dim
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=overrides,
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.temporal_encoder = nn.Sequential(
            nn.Conv1d(
                feature_dim,
                conv_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(
                conv_channels,
                conv_channels,
                kernel_size=kernel_size,
                padding=kernel_size // 2,
            ),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
        )
        self.recurrent = nn.LSTM(
            input_size=conv_channels,
            hidden_size=hidden_dim,
            num_layers=num_layers,
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Classify the output at the final input time step after gait-feature convolution."""
        _validate_btf_input(
            "GaitFiClassifier",
            x,
            time_steps=self.time_steps,
            feature_dim=self.feature_dim,
        )
        encoded = self.temporal_encoder(x.float().transpose(1, 2)).transpose(1, 2)
        outputs, _ = self.recurrent(encoded)
        return apply_tensor_layer(self.classifier, outputs[:, -1, :])


class MATLABCNNClassifier(BoundaryBackedModel):
    """MATLAB-CNN-style 2D convolutional classifier for BTF traces."""

    boundary_model_id = "matlab_cnn"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int] | None = None,
        in_channels: int | None = None,
        num_classes: int,
        hidden_dim: int = 64,
        dropout: float = 0.2,
    ) -> None:
        """Construct a two-dimensional convolutional classifier for sequence maps."""
        time_steps, feature_dim = _resolve_sequence_dims(
            "MATLABCNNClassifier", input_shape, in_channels
        )
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        dropout = float(dropout)
        if min(feature_dim, num_classes, hidden_dim) <= 0:
            raise ValueError("MATLABCNNClassifier dimensions must be positive.")
        overrides: dict[str, object] = {
            "num_classes": num_classes,
            "hidden_dim": hidden_dim,
            "dropout": dropout,
        }
        if time_steps is not None:
            overrides["input_shape"] = (time_steps, feature_dim)
        else:
            overrides["in_channels"] = feature_dim
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=overrides,
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.net = nn.Sequential(
            nn.Conv2d(1, hidden_dim, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2),
            nn.Conv2d(hidden_dim, hidden_dim * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(hidden_dim * 2),
            nn.ReLU(inplace=True),
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim * 2, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Insert a singleton image channel and classify the time-feature map."""
        _validate_btf_input(
            "MATLABCNNClassifier",
            x,
            time_steps=self.time_steps,
            feature_dim=self.feature_dim,
        )
        return apply_tensor_layer(self.net, x.float().unsqueeze(1))


class LaxCatClassifier(BoundaryBackedModel):
    """LAXCAT-style attentive time-series classifier for BTF RF features."""

    boundary_model_id = "laxcat"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int],
        num_classes: int,
        hidden_dim: int = 32,
        kernel_size: int = 64,
        stride: int = 16,
    ) -> None:
        """Construct per-feature temporal convolutions with variable and temporal attention.

        Args:
            input_shape (tuple[int, int]): Unbatched ``(time, feature)`` input dimensions.
            num_classes (int): Number of output classification logits.
            hidden_dim (int): Hidden representation width.
            kernel_size (int): Temporal convolution kernel width.
            stride (int): Convolution stride.
        """
        if len(input_shape) != 2:
            raise ValueError(
                f"LaxCatClassifier expects input_shape=(time, feature), got {input_shape}"
            )
        time_steps, feature_dim = int(input_shape[0]), int(input_shape[1])
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        kernel_size = int(kernel_size)
        stride = int(stride)
        if min(time_steps, feature_dim, num_classes, hidden_dim, kernel_size, stride) <= 0:
            raise ValueError("LaxCatClassifier dimensions must be positive.")
        if time_steps < kernel_size:
            raise ValueError("LaxCatClassifier kernel_size cannot exceed time dimension.")
        num_windows = int((time_steps - kernel_size) / stride) + 1
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "input_shape": (time_steps, feature_dim),
                "num_classes": num_classes,
                "hidden_dim": hidden_dim,
                "kernel_size": kernel_size,
                "stride": stride,
            },
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.temporal_convs = nn.ModuleList(
            [
                nn.Conv1d(1, hidden_dim, kernel_size=kernel_size, stride=stride)
                for _ in range(feature_dim)
            ]
        )
        self.variable_weight1 = nn.Parameter(torch.ones(feature_dim, 1))
        self.variable_bias1 = nn.Parameter(torch.zeros(hidden_dim))
        self.variable_weight2 = nn.Parameter(torch.ones(hidden_dim, feature_dim))
        self.variable_bias2 = nn.Parameter(torch.zeros(feature_dim))
        self.temporal_weight1 = nn.Parameter(torch.ones(num_windows, 1))
        self.temporal_bias1 = nn.Parameter(torch.zeros(hidden_dim))
        self.temporal_weight2 = nn.Parameter(torch.ones(hidden_dim, num_windows))
        self.temporal_bias2 = nn.Parameter(torch.zeros(num_windows))
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Combine variable and temporal attention over per-feature convolution outputs.

        Args:
            x (Tensor): Real input with shape ``(batch, time_steps, feature_dim)``;
                the last two dimensions must equal the configured ``input_shape``.
                Values are cast to float32. Named-axis metadata is not interpreted.

        Returns:
            Tensor: Unnormalized class logits with shape ``(batch, num_classes)``.

        Raises:
            ValueError: Input rank or configured time/feature dimensions differ.
        """
        if x.ndim != 3:
            raise ValueError(f"LaxCatClassifier expects BTF input, got {tuple(x.shape)}")
        if int(x.shape[1]) != self.time_steps or int(x.shape[2]) != self.feature_dim:
            raise ValueError(
                "LaxCatClassifier input shape mismatch: "
                f"expected (*,{self.time_steps},{self.feature_dim}), got {tuple(x.shape)}"
            )
        per_feature = torch.split(x.float().transpose(1, 2), 1, dim=1)
        conv_outputs = [
            conv(feature_trace).unsqueeze(-1)
            for conv, feature_trace in zip(self.temporal_convs, per_feature, strict=True)
        ]
        hidden = torch.cat(conv_outputs, dim=-1).permute(0, 3, 1, 2)
        variable_attended = self._input_attention(hidden)
        temporal_attended = self._temporal_attention(variable_attended)
        return apply_tensor_layer(self.classifier, temporal_attended)

    def _input_attention(self, x: torch.Tensor) -> torch.Tensor:
        # x: batch, feature, hidden, window
        windows = x.size(3)
        by_window = x.transpose(1, 3)
        attended = []
        for index in range(windows):
            scores = torch.relu(
                torch.matmul(by_window[:, index, :, :], self.variable_weight1).squeeze(-1)
                + self.variable_bias1
            )
            scores = torch.relu(torch.matmul(scores, self.variable_weight2) + self.variable_bias2)
            weights = torch.softmax(scores, dim=-1).unsqueeze(1)
            attended.append(torch.sum(weights * by_window[:, index, :, :], dim=-1).unsqueeze(-1))
        return torch.cat(attended, dim=-1)

    def _temporal_attention(self, x: torch.Tensor) -> torch.Tensor:
        scores = torch.relu(
            torch.matmul(x, self.temporal_weight1).squeeze(-1) + self.temporal_bias1
        )
        scores = torch.relu(torch.matmul(scores, self.temporal_weight2) + self.temporal_bias2)
        weights = torch.softmax(scores, dim=-1).unsqueeze(1)
        return torch.sum(weights * x, dim=-1)


class TransformerClassifier(BoundaryBackedModel):
    """Generic Transformer encoder classifier for real-valued BTF features."""

    boundary_model_id = "transformer"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int],
        num_classes: int,
        hidden_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        """Construct projected temporal tokens, learned positions, and a pooled encoder classifier.

        Args:
            input_shape (tuple[int, int]): Unbatched ``(time, feature)`` input dimensions.
            num_classes (int): Number of output classification logits.
            hidden_dim (int): Hidden representation width.
            depth (int): Number of encoder blocks.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout probability used in the declared layers.
        """
        if len(input_shape) != 2:
            raise ValueError(
                f"TransformerClassifier expects input_shape=(time, feature), got {input_shape}"
            )
        time_steps, feature_dim = int(input_shape[0]), int(input_shape[1])
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        depth = int(depth)
        num_heads = int(num_heads)
        dropout = float(dropout)
        if min(time_steps, feature_dim, num_classes, hidden_dim, depth, num_heads) <= 0:
            raise ValueError("TransformerClassifier dimensions must be positive.")
        if hidden_dim % num_heads != 0:
            raise ValueError("TransformerClassifier hidden_dim must be divisible by num_heads.")
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "input_shape": (time_steps, feature_dim),
                "num_classes": num_classes,
                "hidden_dim": hidden_dim,
                "depth": depth,
                "num_heads": num_heads,
                "dropout": dropout,
            },
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.input_projection = nn.Linear(feature_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, time_steps, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mean-pool encoded temporal tokens and produce class logits.

        Args:
            x (Tensor): Real input with shape ``(batch, time_steps, feature_dim)``;
                the last two dimensions must equal the configured ``input_shape``.
                Values are cast to float32. Named-axis metadata is not interpreted.

        Returns:
            Tensor: Unnormalized class logits with shape ``(batch, num_classes)``.

        Raises:
            ValueError: Input rank or configured time/feature dimensions differ.
        """
        if x.ndim != 3:
            raise ValueError(f"TransformerClassifier expects BTF input, got {tuple(x.shape)}")
        if int(x.shape[1]) != self.time_steps or int(x.shape[2]) != self.feature_dim:
            raise ValueError(
                "TransformerClassifier input shape mismatch: "
                f"expected (*,{self.time_steps},{self.feature_dim}), got {tuple(x.shape)}"
            )
        encoded = self.input_projection(x.float()) + self.position
        encoded = self.encoder(encoded)
        pooled = self.norm(encoded.mean(dim=1))
        return apply_tensor_layer(self.classifier, pooled)


class THATClassifier(BoundaryBackedModel):
    """Device-agnostic THAT-style temporal hybrid attention classifier for BTF traces."""

    boundary_model_id = "that"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int],
        num_classes: int,
        hidden_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        conv_channels: int = 64,
        kernel_size: int = 5,
        dropout: float = 0.1,
    ) -> None:
        """Construct temporal attention with a residual local-convolution context branch.

        Args:
            input_shape (tuple[int, int]): Unbatched ``(time, feature)`` input dimensions.
            num_classes (int): Number of output classification logits.
            hidden_dim (int): Hidden representation width.
            depth (int): Number of encoder blocks.
            num_heads (int): Number of attention heads.
            conv_channels (int): Channel count in the temporal convolutional encoder.
            kernel_size (int): Temporal convolution kernel width.
            dropout (float): Dropout probability used in the declared layers.
        """
        if len(input_shape) != 2:
            raise ValueError(
                f"THATClassifier expects input_shape=(time, feature), got {input_shape}"
            )
        time_steps, feature_dim = int(input_shape[0]), int(input_shape[1])
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        depth = int(depth)
        num_heads = int(num_heads)
        conv_channels = int(conv_channels)
        kernel_size = int(kernel_size)
        dropout = float(dropout)
        if (
            min(
                time_steps,
                feature_dim,
                num_classes,
                hidden_dim,
                depth,
                num_heads,
                conv_channels,
                kernel_size,
            )
            <= 0
        ):
            raise ValueError("THATClassifier dimensions must be positive.")
        if hidden_dim % num_heads != 0:
            raise ValueError("THATClassifier hidden_dim must be divisible by num_heads.")
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "input_shape": (time_steps, feature_dim),
                "num_classes": num_classes,
                "hidden_dim": hidden_dim,
                "depth": depth,
                "num_heads": num_heads,
                "conv_channels": conv_channels,
                "kernel_size": kernel_size,
                "dropout": dropout,
            },
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.input_projection = nn.Linear(feature_dim, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, time_steps, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_attention = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.local_context = nn.Sequential(
            nn.Conv1d(hidden_dim, conv_channels, kernel_size=kernel_size, padding=kernel_size // 2),
            nn.BatchNorm1d(conv_channels),
            nn.ReLU(inplace=True),
            nn.Conv1d(conv_channels, hidden_dim, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(hidden_dim, num_classes))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse attention tokens with local convolution context before classification.

        Args:
            x (Tensor): Real input with shape ``(batch, time_steps, feature_dim)``;
                the last two dimensions must equal the configured ``input_shape``.
                Values are cast to float32. Named-axis metadata is not interpreted.

        Returns:
            Tensor: Unnormalized class logits with shape ``(batch, num_classes)``.

        Raises:
            ValueError: Input rank or configured time/feature dimensions differ.
        """
        if x.ndim != 3:
            raise ValueError(f"THATClassifier expects BTF input, got {tuple(x.shape)}")
        if int(x.shape[1]) != self.time_steps or int(x.shape[2]) != self.feature_dim:
            raise ValueError(
                "THATClassifier input shape mismatch: "
                f"expected (*,{self.time_steps},{self.feature_dim}), got {tuple(x.shape)}"
            )
        tokens = self.input_projection(x.float()) + self.position
        attended = self.temporal_attention(tokens)
        local = self.local_context(attended.transpose(1, 2)).transpose(1, 2)
        pooled = self.norm((attended + local).mean(dim=1))
        return apply_tensor_layer(self.classifier, pooled)


class PatchTSTClassifier(BoundaryBackedModel):
    """PatchTST-style temporal patch classifier for RF time-series tasks."""

    boundary_model_id = "patchtst"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int],
        num_classes: int,
        hidden_dim: int = 128,
        patch_size: int = 16,
        depth: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        """Construct temporal patch projections and a pooled TransformerEncoder classifier.

        Args:
            input_shape (tuple[int, int]): Unbatched ``(time, feature)`` input dimensions.
            num_classes (int): Number of output classification logits.
            hidden_dim (int): Hidden representation width.
            patch_size (int): Patch size used to divide the configured input dimensions.
            depth (int): Number of encoder blocks.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout probability used in the declared layers.
        """
        if len(input_shape) != 2:
            raise ValueError(
                f"PatchTSTClassifier expects input_shape=(time, feature), got {input_shape}"
            )
        time_steps, feature_dim = int(input_shape[0]), int(input_shape[1])
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        patch_size = int(patch_size)
        depth = int(depth)
        num_heads = int(num_heads)
        dropout = float(dropout)
        if min(time_steps, feature_dim, num_classes, hidden_dim, patch_size, depth, num_heads) <= 0:
            raise ValueError("PatchTSTClassifier dimensions must be positive.")
        if hidden_dim % num_heads != 0:
            raise ValueError("PatchTSTClassifier hidden_dim must be divisible by num_heads.")
        patch_count = max(1, (time_steps + patch_size - 1) // patch_size)
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "input_shape": (time_steps, feature_dim),
                "num_classes": num_classes,
                "hidden_dim": hidden_dim,
                "patch_size": patch_size,
                "depth": depth,
                "num_heads": num_heads,
                "dropout": dropout,
            },
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.patch_size = patch_size
        self.patch_projection = nn.Linear(feature_dim * patch_size, hidden_dim)
        self.position = nn.Parameter(torch.zeros(1, patch_count, hidden_dim))
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(hidden_dim)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Pad the time tail to whole patches and classify pooled patch tokens.

        Args:
            x (Tensor): Real input with shape ``(batch, time_steps, feature_dim)``;
                the last two dimensions must equal the configured ``input_shape``.
                Values are cast to float32. Named-axis metadata is not interpreted.

        Returns:
            Tensor: Unnormalized class logits with shape ``(batch, num_classes)``.

        Raises:
            ValueError: Input rank or configured time/feature dimensions differ.
        """
        if x.ndim != 3:
            raise ValueError(f"PatchTSTClassifier expects BTF input, got {tuple(x.shape)}")
        if int(x.shape[1]) != self.time_steps or int(x.shape[2]) != self.feature_dim:
            raise ValueError(
                "PatchTSTClassifier input shape mismatch: "
                f"expected (*,{self.time_steps},{self.feature_dim}), got {tuple(x.shape)}"
            )
        pad = (-self.time_steps) % self.patch_size
        if pad:
            x = nn.functional.pad(x.float(), (0, 0, 0, pad))
        else:
            x = x.float()
        patches = x.reshape(x.shape[0], -1, self.patch_size * self.feature_dim)
        encoded = self.patch_projection(patches) + self.position[:, : patches.shape[1], :]
        encoded = self.encoder(encoded)
        pooled = self.norm(encoded.mean(dim=1))
        return apply_tensor_layer(self.classifier, pooled)


class TimeSformer1DClassifier(BoundaryBackedModel):
    """TimeSformer-inspired factorized temporal-feature attention for BTF inputs."""

    boundary_model_id = "timesformer1d"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int],
        num_classes: int,
        hidden_dim: int = 128,
        depth: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
    ) -> None:
        """Construct separate temporal and feature attention encoders with a fused classifier.

        Args:
            input_shape (tuple[int, int]): Unbatched ``(time, feature)`` input dimensions.
            num_classes (int): Number of output classification logits.
            hidden_dim (int): Hidden representation width.
            depth (int): Number of encoder blocks.
            num_heads (int): Number of attention heads.
            dropout (float): Dropout probability used in the declared layers.
        """
        if len(input_shape) != 2:
            raise ValueError(
                f"TimeSformer1DClassifier expects input_shape=(time, feature), got {input_shape}"
            )
        time_steps, feature_dim = int(input_shape[0]), int(input_shape[1])
        num_classes = int(num_classes)
        hidden_dim = int(hidden_dim)
        depth = int(depth)
        num_heads = int(num_heads)
        dropout = float(dropout)
        if min(time_steps, feature_dim, num_classes, hidden_dim, depth, num_heads) <= 0:
            raise ValueError("TimeSformer1DClassifier dimensions must be positive.")
        if hidden_dim % num_heads != 0:
            raise ValueError("TimeSformer1DClassifier hidden_dim must be divisible by num_heads.")
        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides={
                "input_shape": (time_steps, feature_dim),
                "num_classes": num_classes,
                "hidden_dim": hidden_dim,
                "depth": depth,
                "num_heads": num_heads,
                "dropout": dropout,
            },
        )
        self.time_steps = time_steps
        self.feature_dim = feature_dim
        self.temporal_projection = nn.Linear(feature_dim, hidden_dim)
        self.feature_projection = nn.Linear(time_steps, hidden_dim)
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=hidden_dim * 4,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.temporal_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.feature_encoder = nn.TransformerEncoder(encoder_layer, num_layers=depth)
        self.norm = nn.LayerNorm(hidden_dim * 2)
        self.classifier = nn.Linear(hidden_dim * 2, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Fuse pooled temporal and feature attention branches into class logits.

        Args:
            x (Tensor): Real input with shape ``(batch, time_steps, feature_dim)``;
                the last two dimensions must equal the configured ``input_shape``.
                Values are cast to float32. Named-axis metadata is not interpreted.

        Returns:
            Tensor: Unnormalized class logits with shape ``(batch, num_classes)``.

        Raises:
            ValueError: Input rank or configured time/feature dimensions differ.
        """
        if x.ndim != 3:
            raise ValueError(f"TimeSformer1DClassifier expects BTF input, got {tuple(x.shape)}")
        if int(x.shape[1]) != self.time_steps or int(x.shape[2]) != self.feature_dim:
            raise ValueError(
                "TimeSformer1DClassifier input shape mismatch: "
                f"expected (*,{self.time_steps},{self.feature_dim}), got {tuple(x.shape)}"
            )
        temporal_tokens = self.temporal_projection(x.float())
        feature_tokens = self.feature_projection(x.float().transpose(1, 2))
        temporal = self.temporal_encoder(temporal_tokens).mean(dim=1)
        feature = self.feature_encoder(feature_tokens).mean(dim=1)
        return apply_tensor_layer(self.classifier, self.norm(torch.cat([temporal, feature], dim=1)))


__all__ = [
    "CNNGRUClassifier",
    "GaitFiClassifier",
    "LaxCatClassifier",
    "LSTMClassifier",
    "MATLABCNNClassifier",
    "PatchTSTClassifier",
    "THATClassifier",
    "TimeSformer1DClassifier",
    "TransformerClassifier",
]
