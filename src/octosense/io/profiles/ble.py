"""BLE channel profiles."""

from __future__ import annotations

from octosense.io.readers._sidecars import load_reader_definition_bundle

_CONFIG = load_reader_definition_bundle("ble", "rssi_csv").device_config
_CHANNEL_PLAN = _CONFIG["channel_plan_mhz"]

BLE_CHANNEL_FREQ_MHZ: dict[int, float] = {
    **{int(channel): float(freq) for channel, freq in _CHANNEL_PLAN["advertising"].items()},
    **{
        channel: float(
            _CHANNEL_PLAN["data"]["base_mhz"] + channel * _CHANNEL_PLAN["data"]["step_mhz"]
        )
        for channel in range(int(_CHANNEL_PLAN["data"]["channels"]))
    },
}

__all__ = ["BLE_CHANNEL_FREQ_MHZ"]
