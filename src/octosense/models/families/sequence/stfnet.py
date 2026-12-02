"""Canonical Short-Time Fourier Neural Network (STFNet) implementation."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from importlib import import_module
from typing import Self

import torch
import torch.nn.functional as rF
from torch import nn

from octosense.models._task_head import (
    TargetSchema,
    resolve_task_head_spec,
    split_structured_outputs,
)
from octosense.models._tensor import apply_tensor_layer
from octosense.models.boundary import BoundaryBackedModel

# pytorch-complex and torchvision do not ship type stubs for these modules.
complex_nn = import_module("torchcomplex.nn")
complex_F = import_module("torchcomplex.nn.functional")
vision_transforms = import_module("torchvision.transforms")


def _spectral_tensor(value: float | torch.Tensor) -> torch.Tensor:
    if not isinstance(value, torch.Tensor):
        raise RuntimeError("The selected FFT branch has no spectral tensor")
    return value


def complex_glorot_uniform(
    c_in: int,
    c_out_total: int,
    fft_list: list[int],
    fft_n: int,
    use_bias: bool = True,
    name: str = "complex_mat",
) -> tuple[dict[int, torch.Tensor], torch.Tensor]:
    """Initialize complex spectral kernels from a shared real Xavier-uniform filter."""
    del use_bias, name
    c_out = int(c_out_total / len(fft_list))
    kernel = torch.empty((1, 1, int(c_in * c_out), int(fft_n)))
    kernel = torch.nn.init.xavier_uniform_(kernel)
    kernel_complex_org = torch.fft.fft(torch.complex(kernel, 0.0 * kernel))
    kernel_complex_org = kernel_complex_org.transpose(1, 2)
    kernel_complex_org = kernel_complex_org[:, :, :, : int(fft_n / 2) + 1]
    kernel_complex_dict: dict[int, torch.Tensor] = {}
    for fft_elem in fft_list:
        if fft_elem != fft_n:
            resize = vision_transforms.Resize((1, int(fft_elem / 2) + 1))
            kernel_complex_r = resize(kernel_complex_org.real).transpose(1, 3)
            kernel_complex_i = resize(kernel_complex_org.imag).transpose(1, 3)
            kernel_complex_dict[fft_elem] = (
                torch.complex(kernel_complex_r, kernel_complex_i)
                .reshape((1, 1, int(fft_elem / 2) + 1, int(c_in), int(c_out)))
                .detach()
            )
        else:
            kernel_complex_dict[fft_elem] = kernel_complex_org.reshape(
                (1, 1, int(fft_elem / 2) + 1, int(c_in), int(c_out))
            ).detach()

    bias_complex_r = torch.zeros(c_out * len(fft_list))
    bias_complex_i = torch.zeros(c_out * len(fft_list))
    bias_complex = torch.complex(bias_complex_r, bias_complex_i).detach()
    return kernel_complex_dict, bias_complex


def zero_interp(in_patch: torch.Tensor, ratio: int, out_fft_n: int) -> torch.Tensor:
    """Insert zero spectral bins between existing bins and truncate the result."""
    in_patch = in_patch.unsqueeze(3)
    in_patch_zero = torch.tile(torch.zeros_like(in_patch), [1, 1, 1, ratio - 1, 1])
    in_patch = torch.reshape(
        torch.cat((in_patch, in_patch_zero), 3),
        (in_patch.size(0), in_patch.size(1), -1, in_patch.size(-1)),
    )
    return in_patch[:, :, :out_fft_n, :]


def contracted_atten_merge(
    patch: torch.Tensor, kernel: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    """Merge complex patch groups using an algebraically contracted attention operation."""
    ratio = int(patch.shape[-1])
    mixed = torch.matmul(patch, kernel.to(patch.device).reshape(ratio, ratio))
    attention = rF.softmax(torch.abs(mixed + bias.to(patch.device)), dim=-1)
    return torch.sum(patch * torch.complex(attention, torch.zeros_like(attention)), dim=4)


def complex_merge(merge_ratio: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Create zero-initialized frozen complex attention-mixing kernels and biases."""
    kernel_r = torch.zeros((1, 1, 1, 1, merge_ratio, merge_ratio))
    kernel_i = torch.zeros((1, 1, 1, 1, merge_ratio, merge_ratio))
    kernel_complex = torch.complex(kernel_r, kernel_i).detach()

    bias_r = torch.zeros(merge_ratio)
    bias_i = torch.zeros(merge_ratio)
    bias_complex = torch.complex(bias_r, bias_i).detach()

    return kernel_complex, bias_complex


def _centered_reflect_stft(inputs: torch.Tensor, n_fft: int) -> torch.Tensor:
    """Match centered STFT reflection without CUDA reflection-pad backward atomics."""
    padding = n_fft // 2
    if padding >= inputs.shape[-1]:
        raise RuntimeError("STFT reflection padding must be smaller than the input length")
    if padding:
        inputs = torch.cat(
            (
                inputs[..., 1 : padding + 1].flip(-1),
                inputs,
                inputs[..., -padding - 1 : -1].flip(-1),
            ),
            dim=-1,
        )
    return torch.stft(
        inputs,
        n_fft=n_fft,
        hop_length=n_fft,
        center=False,
        return_complex=True,
        onesided=False,
    )


class STFlayer(nn.Module):
    """Multi-resolution short-time Fourier spectral fusion layer."""

    patch_kernel_dict: dict[int, torch.Tensor]
    _octosense_stf_buffer_slots: tuple[tuple[str, str, int, int], ...] = ()

    def _sync_stf_buffer_refs(self) -> None:
        for name, kind, first, second in self._octosense_stf_buffer_slots:
            value = self._buffers.get(name)
            if value is None:
                raise RuntimeError(f"STF buffer disappeared during synchronization: {name}")
            if kind == "patch_kernel":
                self.patch_kernel_dict[first] = value
            elif kind == "patch_bias":
                self.patch_bias = value
            elif kind == "merge_kernel":
                self.merge_kernel[first][second] = value
            else:
                self.merge_bias[first][second] = value

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        parent_apply: Callable[[Callable[[torch.Tensor], torch.Tensor], bool], nn.Module] = (
            super()._apply
        )
        parent_apply(fn, recurse)
        self._sync_stf_buffer_refs()
        return self

    def _get_patch_kernel(self, fft_n: int) -> torch.Tensor:
        buf = self._buffers.get(f"_paired_patch_kernel_{int(fft_n)}")
        return buf if buf is not None else self.patch_kernel_dict[fft_n]

    def _get_patch_bias(self) -> torch.Tensor:
        buf = self._buffers.get("_paired_patch_bias")
        return buf if buf is not None else self.patch_bias

    def _get_merge_kernel(self, fft_idx: int, fft_idx2: int) -> torch.Tensor:
        buf = self._buffers.get(f"_paired_merge_kernel_{fft_idx}_{fft_idx2}")
        return buf if buf is not None else _spectral_tensor(self.merge_kernel[fft_idx][fft_idx2])

    def _get_merge_bias(self, fft_idx: int, fft_idx2: int) -> torch.Tensor:
        buf = self._buffers.get(f"_paired_merge_bias_{fft_idx}_{fft_idx2}")
        return buf if buf is not None else _spectral_tensor(self.merge_bias[fft_idx][fft_idx2])

    def __init__(
        self,
        fft_list: list[int],
        f_step_list: list[int],
        kernel_len_list: list[int],
        dilation_len_list: list[int],
        c_in: int,
        c_out: int,
        out_fft_list: list[int] | None = None,
        ser_size: int = 0,
        pooling: bool = False,
        BATCH_SIZE: int = 64,
        FREQ_CONV_FLAG: bool = False,
        FILTER_FLAG: bool = False,
        ACT_DOMAIN: str = "time",
    ) -> None:
        del f_step_list, ser_size
        super().__init__()
        resolved_out_fft = [0] if out_fft_list is None else list(out_fft_list)
        if pooling:
            if len(fft_list) != len(resolved_out_fft):
                raise ValueError("fft_list and out_fft_list must have identical length")
            self.fft_n_list = resolved_out_fft
        else:
            self.fft_n_list = list(fft_list)
        self.fft_list = list(fft_list)
        self.pooling = pooling
        self.kernel_len_list = list(kernel_len_list)
        self.dilation_len_list = list(dilation_len_list)
        self.c_in = int(c_in)
        self.c_out = int(c_out)
        self.BATCH_SIZE = int(BATCH_SIZE)

        self.FREQ_CONV_FLAG = bool(FREQ_CONV_FLAG)
        self.FILTER_FLAG = bool(FILTER_FLAG)
        self.ACT_DOMAIN = str(ACT_DOMAIN)

        kernel_fft = self.fft_list[1]
        self.FFT_L_SIZE = len(self.fft_n_list)

        self.patch_kernel_dict, self.patch_bias = complex_glorot_uniform(
            self.c_in, self.c_out, self.fft_n_list, kernel_fft
        )

        self.layerNorms = nn.ModuleList(
            [complex_nn.BatchNorm2d(self.BATCH_SIZE) for _ in range(len(self.fft_n_list))]
        )
        self.convLayers = nn.ModuleList(
            [
                complex_nn.Conv2d(
                    self.c_in,
                    int(self.c_out / len(self.fft_n_list)),
                    (self.kernel_len_list[i], 1),
                    stride=1,
                    padding=0,
                    dilation=self.dilation_len_list[i],
                )
                for i in range(len(self.kernel_len_list))
            ]
        )

        self.merge_kernel: list[list[torch.Tensor | int]] = []
        self.merge_bias: list[list[torch.Tensor | int]] = []

        for fft_idx, fft_n in enumerate(self.fft_n_list):
            self.merge_kernel.append([])
            self.merge_bias.append([])
            for tar_fft_n in self.fft_n_list:
                if tar_fft_n >= fft_n:
                    time_ratio = int(tar_fft_n / fft_n)
                    kernel, bias = complex_merge(time_ratio)
                    self.merge_kernel[fft_idx].append(kernel)
                    self.merge_bias[fft_idx].append(bias)
                else:
                    self.merge_kernel[fft_idx].append(0)
                    self.merge_bias[fft_idx].append(0)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Transform channel-first time series through multi-resolution spectral fusion."""
        patch_fft_list: list[float | torch.Tensor] = [0.0 for _ in range(len(self.fft_n_list))]
        patch_mask_list: list[list[torch.Tensor]] = [[] for _ in range(len(self.fft_n_list))]

        inputs = inputs.reshape((inputs.size(0) * inputs.size(1), -1))
        for fft_idx, fft_n in enumerate(self.fft_n_list):
            in_f_step = self.fft_list[fft_idx] if self.pooling else fft_n
            patch_fft = _centered_reflect_stft(inputs, in_f_step).transpose(1, 2)
            patch_fft = patch_fft.reshape(
                self.BATCH_SIZE, -1, patch_fft.size(-2), patch_fft.size(-1)
            )
            patch_fft = patch_fft[:, :, :-1, : int(fft_n / 2) + 1]
            patch_fft = patch_fft.permute(0, 2, 3, 1)

            for fft_idx2, tar_fft_n in enumerate(self.fft_n_list):
                if tar_fft_n < fft_n:
                    continue
                if tar_fft_n == fft_n:
                    patch_mask = torch.ones_like(patch_fft)
                    for exist_mask in patch_mask_list[fft_idx2]:
                        patch_mask = patch_mask - exist_mask
                    patch_fft_list[fft_idx2] = patch_fft_list[fft_idx2] + patch_mask * patch_fft
                else:
                    time_ratio = int(tar_fft_n / fft_n)
                    patch_fft_mod = torch.reshape(
                        patch_fft,
                        (patch_fft.size(0), -1, time_ratio, patch_fft.size(-2), patch_fft.size(-1)),
                    ).permute(0, 1, 3, 4, 2)
                    patch_fft_mod = contracted_atten_merge(
                        patch_fft_mod,
                        self._get_merge_kernel(fft_idx, fft_idx2),
                        self._get_merge_bias(fft_idx, fft_idx2),
                    ) * float(time_ratio)
                    patch_mask = zero_interp(
                        torch.ones_like(patch_fft_mod), time_ratio, int(tar_fft_n / 2) + 1
                    )
                    for exist_mask in patch_mask_list[fft_idx2]:
                        patch_mask = patch_mask - exist_mask
                    patch_mask_list[fft_idx2].append(patch_mask)
                    patch_fft_mod = zero_interp(patch_fft_mod, time_ratio, int(tar_fft_n / 2) + 1)
                    patch_fft_list[fft_idx2] = patch_fft_list[fft_idx2] + patch_mask * patch_fft_mod

        patch_time_list: list[torch.Tensor] = []
        for fft_idx, fft_n in enumerate(self.fft_n_list):
            k_len = self.kernel_len_list[fft_idx]
            d_len = self.dilation_len_list[fft_idx]
            paddings = [int((k_len * d_len - d_len) / 2), int((k_len * d_len - d_len) / 2)]

            patch_fft = _spectral_tensor(patch_fft_list[fft_idx]).permute(3, 0, 1, 2)
            patch_fft = self.layerNorms[fft_idx](patch_fft).permute(1, 2, 3, 0)
            patch_fft_r, patch_fft_i = patch_fft.real, patch_fft.imag

            if self.FREQ_CONV_FLAG:
                real_pad_l = torch.flip(patch_fft_r[:, :, 1 : 1 + paddings[0], :], [2])
                real_pad_r = torch.flip(patch_fft_r[:, :, -1 - paddings[1] : -1, :], [2])
                patch_fft_r = torch.cat((real_pad_l, patch_fft_r, real_pad_r), 2)

                imag_pad_l = torch.flip(patch_fft_i[:, :, 1 : 1 + paddings[0], :], [2])
                imag_pad_r = torch.flip(patch_fft_i[:, :, -1 - paddings[1] : -1, :], [2])
                patch_fft_i = torch.cat((-imag_pad_l, patch_fft_i, -imag_pad_r), 2)

                patch_fft = torch.complex(patch_fft_r, patch_fft_i).transpose(1, 3)
                patch_fft = self.convLayers[fft_idx](patch_fft).transpose(1, 3)

            if self.FILTER_FLAG:
                patch_kernel = self._get_patch_kernel(fft_n)
                patch_fft = torch.complex(patch_fft_r, patch_fft_i)
                patch_fft = torch.tile(
                    patch_fft.unsqueeze(4), (1, 1, 1, 1, int(self.c_out / self.FFT_L_SIZE))
                )
                patch_fft = torch.sum(patch_fft * patch_kernel, 3)

            patch_out = complex_F.crelu(patch_fft) if self.ACT_DOMAIN == "freq" else patch_fft
            patch_fft_fin = patch_out.permute((0, 3, 2, 1)).reshape(
                patch_out.size(0) * patch_out.size(3), -1, patch_out.size(1)
            )
            patch_fft_fin = torch.cat((patch_fft_fin, patch_fft_fin[:, :, 0].unsqueeze(-1)), -1)
            patch_time = torch.istft(patch_fft_fin, n_fft=fft_n, hop_length=fft_n)

            patch_time = patch_time.reshape(self.BATCH_SIZE, -1, patch_time.size(-1)).transpose(
                1, 2
            )
            patch_time_list.append(patch_time)

        patch_time_final = torch.cat(patch_time_list, 2)

        if self.FILTER_FLAG:
            patch_time_final = patch_time_final + self._get_patch_bias().real

        if self.ACT_DOMAIN == "time":
            patch_time_final = rF.relu(patch_time_final)

        return patch_time_final.transpose(1, 2)


def _bind_stf_buffer(
    layer: STFlayer,
    slots: list[tuple[str, str, int, int]],
    name: str,
    kind: str,
    first: int,
    second: int,
    value: torch.Tensor,
) -> None:
    layer.register_buffer(name, value, persistent=True)
    slots.append((name, kind, first, second))


def register_source_state(model: torch.nn.Module) -> None:
    """Register time-domain spectral filter tensors as persistent synchronized buffers."""
    for layer in model.modules():
        if not isinstance(layer, STFlayer) or layer._octosense_stf_buffer_slots:
            continue
        slots: list[tuple[str, str, int, int]] = []
        for fft_size in sorted(layer.patch_kernel_dict):
            _bind_stf_buffer(
                layer,
                slots,
                f"_paired_patch_kernel_{int(fft_size)}",
                "patch_kernel",
                int(fft_size),
                -1,
                layer.patch_kernel_dict[fft_size],
            )
        _bind_stf_buffer(layer, slots, "_paired_patch_bias", "patch_bias", -1, -1, layer.patch_bias)
        for row_index, row in enumerate(layer.merge_kernel):
            for column_index, value in enumerate(row):
                if isinstance(value, torch.Tensor):
                    _bind_stf_buffer(
                        layer,
                        slots,
                        f"_paired_merge_kernel_{row_index}_{column_index}",
                        "merge_kernel",
                        row_index,
                        column_index,
                        value,
                    )
        for row_index, row in enumerate(layer.merge_bias):
            for column_index, value in enumerate(row):
                if isinstance(value, torch.Tensor):
                    _bind_stf_buffer(
                        layer,
                        slots,
                        f"_paired_merge_bias_{row_index}_{column_index}",
                        "merge_bias",
                        row_index,
                        column_index,
                        value,
                    )
        layer._octosense_stf_buffer_slots = tuple(slots)
        layer.register_load_state_dict_post_hook(  # type: ignore[no-untyped-call]
            _sync_loaded_stf_buffers
        )


def _sync_loaded_stf_buffers(module: nn.Module, incompatible_keys: object) -> None:
    del incompatible_keys
    if isinstance(module, STFlayer):
        module._sync_stf_buffer_refs()


class STFNet(BoundaryBackedModel):
    """Canonical Short-Time Fourier Neural Network for ``(batch, time, feature)`` inputs."""

    boundary_model_id = "stfnet"

    def __init__(
        self,
        *,
        input_shape: tuple[int, int],
        num_classes: int | None = None,
        target_schema: Mapping[str, Sequence[int]] | None = None,
        num_joints: int | None = None,
        joint_dims: int | None = None,
        predict_bbox: bool | None = None,
        num_keypoints: int | None = None,
        keypoint_dims: int | None = None,
        sensor_num: int = 3,
        feature_dim: int = 72,
        act_domain: str = "freq",
        batch_size: int = 32,
        gen_fft_n: Sequence[int] = (16, 32, 64, 128),
        gen_fft_n2: Sequence[int] = (12, 24, 48, 96),
    ) -> None:
        if len(input_shape) != 2:
            raise ValueError(f"STFNet expects input_shape=(time, feature), got {input_shape!r}")
        seq_length, in_channels = int(input_shape[0]), int(input_shape[1])
        sensor_num = int(sensor_num)
        feature_dim = int(feature_dim)
        batch_size = int(batch_size)
        act_domain = str(act_domain).strip().lower()
        fft_n = tuple(int(v) for v in gen_fft_n)
        fft_n2 = tuple(int(v) for v in gen_fft_n2)

        if seq_length <= 0 or in_channels <= 0:
            raise ValueError(
                f"STFNet input_shape must be positive, got {(seq_length, in_channels)}"
            )
        if sensor_num <= 0 or feature_dim <= 0 or batch_size <= 0:
            raise ValueError("STFNet sensor_num, feature_dim, and batch_size must be positive")
        if act_domain not in {"freq", "time"}:
            raise ValueError(f"STFNet act_domain must be 'freq' or 'time', got {act_domain!r}")
        if len(fft_n) != 4 or len(fft_n2) != 4 or any(v <= 0 for v in (*fft_n, *fft_n2)):
            raise ValueError("STFNet gen_fft_n and gen_fft_n2 must each contain 4 positive ints")
        if feature_dim % sensor_num != 0:
            raise ValueError(
                f"STFNet feature_dim must be divisible by sensor_num "
                f"(got feature_dim={feature_dim}, sensor_num={sensor_num})"
            )
        if in_channels % sensor_num != 0:
            raise ValueError(
                f"STFNet input_shape[1] (feature) must be divisible by sensor_num "
                f"(got feature={in_channels}, sensor_num={sensor_num})"
            )

        resolved_classes, resolved_schema, out_dim = resolve_task_head_spec(
            num_classes=num_classes,
            target_schema=target_schema,
            num_joints=num_joints,
            joint_dims=joint_dims,
            predict_bbox=predict_bbox,
            num_keypoints=num_keypoints,
            keypoint_dims=keypoint_dims,
            owner="STFNet",
        )
        entry_overrides: dict[str, object] = {
            "input_shape": (seq_length, in_channels),
            "sensor_num": sensor_num,
            "feature_dim": feature_dim,
            "act_domain": act_domain,
            "batch_size": batch_size,
            "gen_fft_n": fft_n,
            "gen_fft_n2": fft_n2,
        }
        if resolved_schema is not None:
            entry_overrides["target_schema"] = resolved_schema
        else:
            entry_overrides["num_classes"] = resolved_classes

        super().__init__(
            boundary_model_id=self.boundary_model_id,
            entry_overrides=entry_overrides,
        )

        self.input_shape = (seq_length, in_channels)
        self.num_classes: int | None = resolved_classes
        self.target_schema: TargetSchema | None = resolved_schema
        self.feature_dim = feature_dim
        self.act_domain = act_domain
        self._batch_slots = batch_size

        series_size = 512
        series_size2 = int(0.75 * 512)
        sensor_in_channels = in_channels // sensor_num
        freq_conv_flag = act_domain == "freq"
        filter_flag = act_domain == "time"
        filter_len = [3, 3, 3, 3]
        dilation_len = [1, 2, 4, 8]
        fft_list = list(fft_n)
        fft_list2 = list(fft_n2)

        self.sensor_in_channels = sensor_in_channels
        self.sensor_num = sensor_num
        self.head = nn.Linear(seq_length, series_size)

        self.SENSOR_NUM = sensor_num
        self.SENSOR_AXIS = sensor_in_channels

        self.layers1 = nn.ModuleList([])
        self.layers2 = nn.ModuleList([])
        self.layers3 = nn.ModuleList([])
        self.drop_layers1 = nn.ModuleList([])
        self.drop_layers2 = nn.ModuleList([])
        self.drop_layers3 = nn.ModuleList([])
        for _ in range(sensor_num):
            self.layers1.append(
                STFlayer(
                    fft_list,
                    fft_list,
                    filter_len,
                    dilation_len,
                    sensor_in_channels,
                    feature_dim,
                    ser_size=series_size,
                    BATCH_SIZE=batch_size,
                    FREQ_CONV_FLAG=freq_conv_flag,
                    FILTER_FLAG=filter_flag,
                    ACT_DOMAIN=act_domain,
                )
            )
            self.layers2.append(
                STFlayer(
                    fft_list,
                    fft_list,
                    filter_len,
                    dilation_len,
                    feature_dim,
                    feature_dim,
                    ser_size=series_size,
                    BATCH_SIZE=batch_size,
                    FREQ_CONV_FLAG=freq_conv_flag,
                    FILTER_FLAG=filter_flag,
                    ACT_DOMAIN=act_domain,
                )
            )
            self.layers3.append(
                STFlayer(
                    fft_list,
                    fft_list,
                    filter_len,
                    dilation_len,
                    feature_dim,
                    int(feature_dim / sensor_num),
                    ser_size=series_size,
                    BATCH_SIZE=batch_size,
                    FREQ_CONV_FLAG=freq_conv_flag,
                    FILTER_FLAG=filter_flag,
                    ACT_DOMAIN=act_domain,
                )
            )
            self.drop_layers1.append(nn.Dropout(p=0.2))
            self.drop_layers2.append(nn.Dropout(p=0.2))
            self.drop_layers3.append(nn.Dropout(p=0.2))

        self.sensor_layer1 = STFlayer(
            fft_list,
            fft_list,
            filter_len,
            dilation_len,
            int((feature_dim / 2) / len(fft_list)) * len(fft_list) * 2,
            feature_dim,
            out_fft_list=fft_list2,
            ser_size=series_size2,
            pooling=True,
            BATCH_SIZE=batch_size,
            FREQ_CONV_FLAG=freq_conv_flag,
            FILTER_FLAG=filter_flag,
            ACT_DOMAIN=act_domain,
        )
        self.sensor_layer2 = STFlayer(
            fft_list,
            fft_list,
            filter_len,
            dilation_len,
            feature_dim,
            feature_dim,
            ser_size=series_size2,
            BATCH_SIZE=batch_size,
            FREQ_CONV_FLAG=freq_conv_flag,
            FILTER_FLAG=filter_flag,
            ACT_DOMAIN=act_domain,
        )
        self.sensor_layer3 = STFlayer(
            fft_list,
            fft_list,
            filter_len,
            dilation_len,
            feature_dim,
            feature_dim,
            ser_size=series_size2,
            BATCH_SIZE=batch_size,
            FREQ_CONV_FLAG=freq_conv_flag,
            FILTER_FLAG=filter_flag,
            ACT_DOMAIN=act_domain,
        )
        self.sensor_drop1 = nn.Dropout(p=0.2)
        self.sensor_drop2 = nn.Dropout(p=0.2)
        self.sensor_drop3 = nn.Dropout(p=0.2)
        self.linear = nn.Linear(feature_dim, out_dim)

        if act_domain == "time":
            register_source_state(self)

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        parent_apply: Callable[[Callable[[torch.Tensor], torch.Tensor], bool], nn.Module] = (
            super()._apply
        )
        parent_apply(fn, recurse)
        for layer in self.modules():
            if not isinstance(layer, STFlayer) or layer._octosense_stf_buffer_slots:
                continue
            for fft_size, kernel in list(layer.patch_kernel_dict.items()):
                if isinstance(kernel, torch.Tensor):
                    layer.patch_kernel_dict[fft_size] = fn(kernel)
            if isinstance(layer.patch_bias, torch.Tensor):
                layer.patch_bias = fn(layer.patch_bias)
            for row in layer.merge_kernel:
                for idx, val in enumerate(row):
                    if isinstance(val, torch.Tensor):
                        row[idx] = fn(val)
            for row in layer.merge_bias:
                for idx, val in enumerate(row):
                    if isinstance(val, torch.Tensor):
                        row[idx] = fn(val)
        return self

    def _forward_full_batch(self, inputs: torch.Tensor) -> torch.Tensor:
        projected = self.head(inputs.transpose(1, 2))
        batch_size = projected.size(0)
        grouped = torch.reshape(
            projected, (batch_size, self.SENSOR_NUM, self.SENSOR_AXIS, projected.size(-1))
        )
        splits = list(torch.split(grouped, 1, 1))
        for i in range(len(splits)):
            branch = torch.squeeze(splits[i], 1)
            branch = self.drop_layers1[i](self.layers1[i](branch))
            branch = self.drop_layers2[i](self.layers2[i](branch))
            branch = self.drop_layers3[i](self.layers3[i](branch))
            splits[i] = branch

        out = torch.cat(splits, 1)
        out = self.sensor_drop1(self.sensor_layer1(out))
        out = self.sensor_drop2(self.sensor_layer2(out))
        out = self.sensor_drop3(self.sensor_layer3(out))
        return apply_tensor_layer(self.linear, torch.mean(out, -1))

    def forward(self, inputs: torch.Tensor) -> torch.Tensor | dict[str, torch.Tensor]:
        """Run STFNet over an aligned real ``(batch, time, feature)`` batch."""
        batch = int(inputs.shape[0])
        if batch < 1 or batch > self._batch_slots:
            raise ValueError(f"STFNet requires 1 <= batch <= {self._batch_slots}, got {batch}")
        if self.training and batch != self._batch_slots:
            raise ValueError(
                f"STFNet training requires batch == {self._batch_slots} "
                f"(use drop_last=True or pass batch_size={batch}), got {batch}"
            )
        x = inputs.float()
        if batch == self._batch_slots:
            flat = self._forward_full_batch(x)
        else:
            pad = torch.zeros(
                (self._batch_slots - batch, *x.shape[1:]), dtype=x.dtype, device=x.device
            )
            flat = self._forward_full_batch(torch.cat((x, pad), dim=0))[:batch]
        if self.target_schema is not None:
            return split_structured_outputs(flat, self.target_schema)
        return flat


__all__ = ["STFNet", "STFlayer", "contracted_atten_merge", "register_source_state"]
