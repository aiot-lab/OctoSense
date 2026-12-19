"""Standalone RF-CRATE STFNet reference model (zero OctoSense or demo imports).

Based on RF-CRATE-V2@Zhang-xie (eba3d961e01d4945f17da3e5bb620b60fb269ea6)
``Models/stfnet.py`` with device-neutral initialization and deterministic
centered reflection STFT.
"""

from __future__ import annotations

from functools import partial
from typing import Sequence

import torch
import torch.nn.functional as rF
import torchcomplex.nn as nn
import torchcomplex.nn.functional as F
import torchvision


def complex_glorot_uniform(c_in, c_out_total, fft_list, fft_n, use_bias=True, name="complex_mat"):
    del use_bias, name
    c_out = int(c_out_total / len(fft_list))
    kernel = torch.empty((1, 1, int(c_in * c_out), int(fft_n)))
    kernel = torch.nn.init.xavier_uniform_(kernel)
    kernel_complex_org = torch.fft.fft(torch.complex(kernel, 0.0 * kernel))
    kernel_complex_org = kernel_complex_org.transpose(1, 2)
    kernel_complex_org = kernel_complex_org[:, :, :, : int(fft_n / 2) + 1]
    kernel_complex_dict = {}
    for fft_elem in fft_list:
        if fft_elem != fft_n:
            resize = torchvision.transforms.Resize((1, int(fft_elem / 2) + 1))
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
        kernel_complex_dict[fft_elem].requires_grad = True

    bias_complex_r = torch.zeros((c_out * len(fft_list)), requires_grad=True).detach()
    bias_complex_i = torch.zeros((c_out * len(fft_list)), requires_grad=True).detach()
    bias_complex = torch.complex(bias_complex_r, bias_complex_i)
    return kernel_complex_dict, bias_complex


def zero_interp(in_patch, ratio, out_fft_n):
    in_patch = in_patch.unsqueeze(3)
    in_patch_zero = torch.tile(torch.zeros_like(in_patch), [1, 1, 1, ratio - 1, 1])
    in_patch = torch.reshape(
        torch.cat((in_patch, in_patch_zero), 3),
        (in_patch.size(0), in_patch.size(1), -1, in_patch.size(-1)),
    )
    return in_patch[:, :, :out_fft_n, :]


def contracted_atten_merge(patch, kernel, bias):
    ratio = int(patch.shape[-1])
    mixed = torch.matmul(patch, kernel.to(patch.device).reshape(ratio, ratio))
    attention = rF.softmax(torch.abs(mixed + bias.to(patch.device)), dim=-1)
    return torch.sum(patch * torch.complex(attention, torch.zeros_like(attention)), dim=4)


def complex_merge(merge_ratio):
    kernel_r = torch.zeros((1, 1, 1, 1, merge_ratio, merge_ratio), requires_grad=True)
    kernel_i = torch.zeros((1, 1, 1, 1, merge_ratio, merge_ratio), requires_grad=True)
    kernel_complex = torch.complex(kernel_r, kernel_i).detach()
    bias_r = torch.zeros((merge_ratio), requires_grad=True)
    bias_i = torch.zeros((merge_ratio), requires_grad=True)
    bias_complex = torch.complex(bias_r, bias_i).detach()
    return kernel_complex, bias_complex


def _centered_reflect_stft(inputs: torch.Tensor, n_fft: int) -> torch.Tensor:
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
    def __init__(
        self,
        fft_list,
        f_step_list,
        kernel_len_list,
        dilation_len_list,
        c_in,
        c_out,
        out_fft_list=[0],
        ser_size=0,
        pooling=False,
        BATCH_SIZE=64,
        FREQ_CONV_FLAG=False,
        FILTER_FLAG=False,
        ACT_DOMAIN="time",
    ):
        del f_step_list, ser_size
        super().__init__()
        if pooling:
            assert len(fft_list) == len(out_fft_list)
            self.fft_n_list = out_fft_list
        else:
            self.fft_n_list = fft_list
        self.fft_list = fft_list
        self.pooling = pooling
        self.kernel_len_list = kernel_len_list
        self.dilation_len_list = dilation_len_list
        self.c_in = c_in
        self.c_out = c_out
        self.BATCH_SIZE = BATCH_SIZE
        self.FREQ_CONV_FLAG = FREQ_CONV_FLAG
        self.FILTER_FLAG = FILTER_FLAG
        self.ACT_DOMAIN = ACT_DOMAIN

        kernel_fft = fft_list[1]
        self.FFT_L_SIZE = len(self.fft_n_list)
        self.patch_kernel_dict, self.patch_bias = complex_glorot_uniform(
            c_in, c_out, self.fft_n_list, kernel_fft
        )
        self.layerNorms = nn.ModuleList(
            [nn.BatchNorm2d(BATCH_SIZE) for _ in range(len(self.fft_n_list))]
        )
        self.convLayers = nn.ModuleList(
            [
                nn.Conv2d(
                    c_in,
                    int(c_out / len(self.fft_n_list)),
                    (kernel_len_list[i], 1),
                    stride=1,
                    padding=0,
                    dilation=dilation_len_list[i],
                )
                for i in range(len(self.kernel_len_list))
            ]
        )

        self.merge_kernel = []
        self.merge_bias = []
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

    def forward(self, inputs):
        patch_fft_list = [0.0 for _ in range(len(self.fft_n_list))]
        patch_mask_list = [[] for _ in range(len(self.fft_n_list))]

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
                    patch_fft_mod = (
                        contracted_atten_merge(
                            patch_fft_mod,
                            self.merge_kernel[fft_idx][fft_idx2],
                            self.merge_bias[fft_idx][fft_idx2],
                        )
                        * float(time_ratio)
                    )
                    patch_mask = zero_interp(
                        torch.ones_like(patch_fft_mod), time_ratio, int(tar_fft_n / 2) + 1
                    )
                    for exist_mask in patch_mask_list[fft_idx2]:
                        patch_mask = patch_mask - exist_mask
                    patch_mask_list[fft_idx2].append(patch_mask)
                    patch_fft_mod = zero_interp(patch_fft_mod, time_ratio, int(tar_fft_n / 2) + 1)
                    patch_fft_list[fft_idx2] = patch_fft_list[fft_idx2] + patch_mask * patch_fft_mod

        patch_time_list = []
        for fft_idx, fft_n in enumerate(self.fft_n_list):
            k_len = self.kernel_len_list[fft_idx]
            d_len = self.dilation_len_list[fft_idx]
            paddings = [int((k_len * d_len - d_len) / 2), int((k_len * d_len - d_len) / 2)]

            patch_fft = patch_fft_list[fft_idx].permute(3, 0, 1, 2)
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
                patch_kernel = self.patch_kernel_dict[fft_n]
                patch_fft = torch.complex(patch_fft_r, patch_fft_i)
                patch_fft = torch.tile(
                    patch_fft.unsqueeze(4), (1, 1, 1, 1, int(self.c_out / self.FFT_L_SIZE))
                )
                patch_fft = torch.sum(patch_fft * patch_kernel, 3)

            patch_out = F.crelu(patch_fft) if self.ACT_DOMAIN == "freq" else patch_fft
            patch_fft_fin = patch_out.permute((0, 3, 2, 1)).reshape(
                patch_out.size(0) * patch_out.size(3), -1, patch_out.size(1)
            )
            patch_fft_fin = torch.cat((patch_fft_fin, patch_fft_fin[:, :, 0].unsqueeze(-1)), -1)
            patch_time = torch.istft(patch_fft_fin, n_fft=fft_n, hop_length=fft_n)
            patch_time = patch_time.reshape(self.BATCH_SIZE, -1, patch_time.size(-1)).transpose(1, 2)
            patch_time_list.append(patch_time)

        patch_time_final = torch.cat(patch_time_list, 2)
        if self.FILTER_FLAG:
            patch_time_final = patch_time_final + self.patch_bias.real
        if self.ACT_DOMAIN == "time":
            patch_time_final = rF.relu(patch_time_final)
        return patch_time_final.transpose(1, 2)


class STFNet(nn.Module):
    def __init__(
        self,
        GEN_FFT_N=[64, 128, 256, 512],
        GEN_FFT_N2=[64, 128, 256, 512],
        GEN_FFT_STEP=[64, 128, 256, 512],
        FILTER_LEN=[3, 3, 3, 3],
        DILATION_LEN=[1, 1, 1, 1],
        sensor_in_channels=3,
        seq_length=4000,
        feature_dim=72,
        num_labels=5,
        sensor_num=3,
        batch_size=64,
        freq_conv_flag=False,
        filter_flag=False,
        act_domain="time",
    ):
        super().__init__()
        series_size = 512
        series_size2 = int(0.75 * 512)
        self.sensor_in_channels = sensor_in_channels
        self.sensor_num = sensor_num
        self.head = torch.nn.Linear(seq_length, 512)
        self.SENSOR_NUM = sensor_num
        self.SENSOR_AXIS = sensor_in_channels
        assert feature_dim % sensor_num == 0

        self.layers1 = nn.ModuleList([])
        self.layers2 = nn.ModuleList([])
        self.layers3 = nn.ModuleList([])
        self.drop_layers1 = nn.ModuleList([])
        self.drop_layers2 = nn.ModuleList([])
        self.drop_layers3 = nn.ModuleList([])
        for _ in range(sensor_num):
            self.layers1.append(
                STFlayer(
                    GEN_FFT_N, GEN_FFT_STEP, FILTER_LEN, DILATION_LEN,
                    sensor_in_channels, feature_dim, ser_size=series_size,
                    BATCH_SIZE=batch_size, FREQ_CONV_FLAG=freq_conv_flag,
                    FILTER_FLAG=filter_flag, ACT_DOMAIN=act_domain,
                )
            )
            self.layers2.append(
                STFlayer(
                    GEN_FFT_N, GEN_FFT_STEP, FILTER_LEN, DILATION_LEN,
                    feature_dim, feature_dim, ser_size=series_size,
                    BATCH_SIZE=batch_size, FREQ_CONV_FLAG=freq_conv_flag,
                    FILTER_FLAG=filter_flag, ACT_DOMAIN=act_domain,
                )
            )
            self.layers3.append(
                STFlayer(
                    GEN_FFT_N, GEN_FFT_STEP, FILTER_LEN, DILATION_LEN,
                    feature_dim, int(feature_dim / sensor_num), ser_size=series_size,
                    BATCH_SIZE=batch_size, FREQ_CONV_FLAG=freq_conv_flag,
                    FILTER_FLAG=filter_flag, ACT_DOMAIN=act_domain,
                )
            )
            self.drop_layers1.append(torch.nn.Dropout(p=0.2))
            self.drop_layers2.append(torch.nn.Dropout(p=0.2))
            self.drop_layers3.append(torch.nn.Dropout(p=0.2))

        self.sensor_layer1 = STFlayer(
            GEN_FFT_N, GEN_FFT_STEP, FILTER_LEN, DILATION_LEN,
            int((feature_dim / 2) / len(GEN_FFT_N)) * len(GEN_FFT_N) * 2,
            feature_dim, out_fft_list=GEN_FFT_N2, ser_size=series_size2,
            pooling=True, BATCH_SIZE=batch_size, FREQ_CONV_FLAG=freq_conv_flag,
            FILTER_FLAG=filter_flag, ACT_DOMAIN=act_domain,
        )
        self.sensor_layer2 = STFlayer(
            GEN_FFT_N, GEN_FFT_STEP, FILTER_LEN, DILATION_LEN,
            feature_dim, feature_dim, ser_size=series_size2,
            BATCH_SIZE=batch_size, FREQ_CONV_FLAG=freq_conv_flag,
            FILTER_FLAG=filter_flag, ACT_DOMAIN=act_domain,
        )
        self.sensor_layer3 = STFlayer(
            GEN_FFT_N, GEN_FFT_STEP, FILTER_LEN, DILATION_LEN,
            feature_dim, feature_dim, ser_size=series_size2,
            BATCH_SIZE=batch_size, FREQ_CONV_FLAG=freq_conv_flag,
            FILTER_FLAG=filter_flag, ACT_DOMAIN=act_domain,
        )
        self.sensor_drop1 = torch.nn.Dropout(p=0.2)
        self.sensor_drop2 = torch.nn.Dropout(p=0.2)
        self.sensor_drop3 = torch.nn.Dropout(p=0.2)
        self.linear = torch.nn.Linear(feature_dim, num_labels)

    def forward(self, inputs):
        inputs = self.head(inputs.transpose(1, 2))
        batch_size = inputs.size(0)
        inputs = torch.reshape(
            inputs, (batch_size, self.SENSOR_NUM, self.SENSOR_AXIS, inputs.size(-1))
        )
        splits = list(torch.split(inputs, 1, 1))
        for i in range(len(splits)):
            splits[i] = torch.squeeze(splits[i], 1)
            splits[i] = self.drop_layers1[i](self.layers1[i](splits[i]))
            splits[i] = self.drop_layers2[i](self.layers2[i](splits[i]))
            splits[i] = self.drop_layers3[i](self.layers3[i](splits[i]))
        out = torch.cat(splits, 1)
        out = self.sensor_drop1(self.sensor_layer1(out))
        out = self.sensor_drop2(self.sensor_layer2(out))
        out = self.sensor_drop3(self.sensor_layer3(out))
        return self.linear(torch.mean(out, -1))


def _bind_stf_buffer(layer, slots, name, kind, first, second, value):
    layer.register_buffer(name, value, persistent=True)
    slots.append((name, kind, first, second))


def register_source_state(model):
    """Register source spectral tensors as persistent buffers synchronized on device moves."""
    layer_type = STFlayer
    if not getattr(layer_type, "_ae_stf_buffer_apply", False):
        original_apply = layer_type._apply

        def synced_apply(self, fn):
            slots = tuple(getattr(self, "_ae_stf_buffer_slots", ()))
            old_kernels = {
                name: self._buffers[name]
                for name, kind, _, _ in slots
                if kind == "patch_kernel" and isinstance(self._buffers.get(name), torch.Tensor)
            }
            result = original_apply(self, fn)
            for name, kind, first, second in slots:
                value = self._buffers[name]
                old = old_kernels.get(name)
                if old is not None and old.requires_grad:
                    moved = value.detach().requires_grad_(True)
                    if old.grad is not None:
                        moved.grad = fn(old.grad).detach()
                    self._buffers[name] = moved
                    value = moved
                if kind == "patch_kernel":
                    self.patch_kernel_dict[first] = value
                elif kind == "patch_bias":
                    self.patch_bias = value
                elif kind == "merge_kernel":
                    self.merge_kernel[first][second] = value
                else:
                    self.merge_bias[first][second] = value
            return result

        layer_type._apply = synced_apply
        layer_type._ae_stf_buffer_apply = True

    for layer in model.modules():
        if not isinstance(layer, layer_type) or hasattr(layer, "_ae_stf_buffer_slots"):
            continue
        slots = []
        for fft_size in sorted(layer.patch_kernel_dict):
            _bind_stf_buffer(
                layer, slots, f"_paired_patch_kernel_{int(fft_size)}",
                "patch_kernel", int(fft_size), -1, layer.patch_kernel_dict[fft_size],
            )
        _bind_stf_buffer(layer, slots, "_paired_patch_bias", "patch_bias", -1, -1, layer.patch_bias)
        for row_idx, row in enumerate(layer.merge_kernel):
            for col_idx, val in enumerate(row):
                if isinstance(val, torch.Tensor):
                    _bind_stf_buffer(
                        layer, slots, f"_paired_merge_kernel_{row_idx}_{col_idx}",
                        "merge_kernel", row_idx, col_idx, val,
                    )
        for row_idx, row in enumerate(layer.merge_bias):
            for col_idx, val in enumerate(row):
                if isinstance(val, torch.Tensor):
                    _bind_stf_buffer(
                        layer, slots, f"_paired_merge_bias_{row_idx}_{col_idx}",
                        "merge_bias", row_idx, col_idx, val,
                    )
        layer._ae_stf_buffer_slots = tuple(slots)


class STFNetClassifier(STFNet):
    """Configurable RF-CRATE STFNet classifier matching ``octo.models.load('stfnet', **overrides)``."""

    def __init__(
        self,
        *,
        input_shape: Sequence[int] = (2560, 180),
        num_classes: int = 6,
        sensor_num: int = 3,
        feature_dim: int = 72,
        act_domain: str = "freq",
        batch_size: int = 32,
        gen_fft_n: Sequence[int] = (16, 32, 64, 128),
        gen_fft_n2: Sequence[int] = (12, 24, 48, 96),
    ) -> None:
        seq_length, in_channels = (int(input_shape[0]), int(input_shape[1]))
        super().__init__(
            GEN_FFT_N=list(gen_fft_n),
            GEN_FFT_N2=list(gen_fft_n2),
            GEN_FFT_STEP=list(gen_fft_n),
            FILTER_LEN=[3, 3, 3, 3],
            DILATION_LEN=[1, 2, 4, 8],
            sensor_in_channels=in_channels // int(sensor_num),
            seq_length=seq_length,
            feature_dim=int(feature_dim),
            num_labels=int(num_classes),
            sensor_num=int(sensor_num),
            batch_size=int(batch_size),
            freq_conv_flag=(act_domain == "freq"),
            filter_flag=(act_domain == "time"),
            act_domain=str(act_domain),
        )
        self._batch_slots = int(batch_size)

    def _apply(self, fn):
        result = super()._apply(fn)
        for layer in self.modules():
            if not isinstance(layer, STFlayer):
                continue
            for fft_size, kernel in list(layer.patch_kernel_dict.items()):
                if isinstance(kernel, torch.Tensor):
                    moved = fn(kernel)
                    if kernel.requires_grad:
                        moved = moved.detach().requires_grad_(True)
                    layer.patch_kernel_dict[fft_size] = moved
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
        return result

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        batch = int(inputs.shape[0])
        if batch < 1 or batch > self._batch_slots:
            raise ValueError(f"STFNet requires 1 <= batch <= {self._batch_slots}, got {batch}")
        if self.training and batch != self._batch_slots:
            raise ValueError(f"STFNet training requires batch == {self._batch_slots}, got {batch}")
        x = inputs.float()
        if batch == self._batch_slots:
            return super().forward(x)
        pad = torch.zeros((self._batch_slots - batch, *x.shape[1:]), dtype=x.dtype, device=x.device)
        return super().forward(torch.cat((x, pad), dim=0))[:batch]


def build_stfnet_classifier(
    *,
    input_shape: Sequence[int] = (2560, 180),
    num_classes: int = 6,
    sensor_num: int = 3,
    feature_dim: int = 72,
    act_domain: str = "freq",
    batch_size: int = 32,
    gen_fft_n: Sequence[int] = (16, 32, 64, 128),
    gen_fft_n2: Sequence[int] = (12, 24, 48, 96),
) -> STFNetClassifier:
    return STFNetClassifier(
        input_shape=input_shape,
        num_classes=num_classes,
        sensor_num=sensor_num,
        feature_dim=feature_dim,
        act_domain=act_domain,
        batch_size=batch_size,
        gen_fft_n=gen_fft_n,
        gen_fft_n2=gen_fft_n2,
    )


stfnet_standard = partial(
    STFNet,
    FILTER_LEN=[3, 3, 3, 3],
    DILATION_LEN=[1, 2, 4, 8],
)

__all__ = [
    "STFNet",
    "STFNetClassifier",
    "STFlayer",
    "build_stfnet_classifier",
    "contracted_atten_merge",
    "register_source_state",
    "stfnet_standard",
]
