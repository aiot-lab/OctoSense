"""Ingest and format decoding modules for the OPERAnet builtin dataset."""

from .common import (
    ACTIVITY_LABELS,
    DATASET_ID,
    UWB_SYSTEMS,
    WIFI_DEVICE_NAME,
    WIFI_SYSTEMS,
    task_activity_labels,
)
from .uwb import OfficialUWBDataset, source_files
from .wifi import (
    OperanetWifiDataset,
    column_layout,
    decode_operanet_wifi_frame,
    ensure_official_wifi_prepared,
    read_annotations,
    read_operanet_wifi_mat_window,
    recording_row_count,
    require_wifi_decoder,
    split_header,
    validate_operanet_wifi_mat,
)

__all__ = [
    "ACTIVITY_LABELS",
    "DATASET_ID",
    "OfficialUWBDataset",
    "OperanetWifiDataset",
    "UWB_SYSTEMS",
    "WIFI_DEVICE_NAME",
    "WIFI_SYSTEMS",
    "column_layout",
    "decode_operanet_wifi_frame",
    "ensure_official_wifi_prepared",
    "read_annotations",
    "read_operanet_wifi_mat_window",
    "recording_row_count",
    "require_wifi_decoder",
    "source_files",
    "split_header",
    "task_activity_labels",
    "validate_operanet_wifi_mat",
]
