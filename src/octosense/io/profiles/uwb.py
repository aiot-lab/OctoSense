"""UWB profile defaults."""

from __future__ import annotations

from octosense.io.readers._sidecars import load_reader_definition_bundle

_CONFIG = load_reader_definition_bundle("uwb", "qorvo_cir").device_config
SIGNAL_DEFAULTS = _CONFIG["signal_defaults"]
DEFAULT_UWB_CENTER_FREQ_HZ = float(SIGNAL_DEFAULTS["center_freq_hz"])
DEFAULT_UWB_BANDWIDTH_HZ = float(SIGNAL_DEFAULTS["bandwidth_hz"])
DEFAULT_UWB_PULSE_RATE_HZ = float(SIGNAL_DEFAULTS["pulse_rate_hz"])

__all__ = [
    "DEFAULT_UWB_BANDWIDTH_HZ",
    "DEFAULT_UWB_CENTER_FREQ_HZ",
    "DEFAULT_UWB_PULSE_RATE_HZ",
]
