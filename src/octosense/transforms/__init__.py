"""Canonical root public surface for transforms."""

from __future__ import annotations

from importlib import import_module

_LAZY_EXPORTS = {
    "load": (".api", "load"),
    "AutoAlign": (".adapters.auto_align", "AutoAlign"),
    "PointStatsSequence": (".adapters.to_sequence", "PointStatsSequence"),
    "ToRangeDoppler": (".adapters.radar_projection", "ToRangeDoppler"),
    "compose": (".api", "compose"),
    "AxisNormalize": (".ops.axis", "AxisNormalize"),
    "FFT": (".ops.spectral", "FFT"),
    "STFT": (".ops.spectral", "STFT"),
    "AmplitudePhase": (".ops.complex", "AmplitudePhase"),
    "Magnitude": (".ops.complex", "Magnitude"),
    "RealImag": (".ops.complex", "RealImag"),
    "Rearrange": (".ops.einops", "Rearrange"),
    "PrefixPadOrCrop": (".ops.temporal", "PrefixPadOrCrop"),
    "CenterCropOrTailPad": (".ops.temporal", "CenterCropOrTailPad"),
    "ButterworthFilter": (".ops.temporal", "ButterworthFilter"),
    "ResampleTime": (".ops.temporal", "ResampleTime"),
    "AssumeNominalRate": (".ops.temporal", "AssumeNominalRate"),
    "AxisResize": (".ops.resize", "AxisResize"),
    "Normalize": (".ops.normalize", "Normalize"),
    "SubcarrierL1Normalize": (".modalities.wifi.sanitize", "SubcarrierL1Normalize"),
    "AdjacentRxConjugate": (".modalities.wifi.sanitize", "AdjacentRxConjugate"),
    "PointCloudClamp": (".modalities.radar.octonet", "PointCloudClamp"),
    "ToImage": (".adapters.to_image", "ToImage"),
}


def __getattr__(name: str) -> object:
    module_name, attr_name = _LAZY_EXPORTS.get(name, (None, None))
    if module_name is not None:
        module = import_module(module_name, __name__)
        value = getattr(module, attr_name) if attr_name is not None else module
        globals()[name] = value
        return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(_LAZY_EXPORTS))


__all__ = list(_LAZY_EXPORTS)
