"""Widar3's published digital filter operates on packet order, not wall-clock time.

RF-CRATE Open_Datasets/widar3/save_preprocessed_csi.py::preprocess_CSI
uses butter(6, 60 / 500, 'low') twice without consulting capture timestamps.
Keep this reproduction convention explicit instead of asserting a measured 1 kHz
uniform clock. A physical 60 Hz filter would require a different, resampled protocol.
"""

import numpy as np
import torch
from scipy.signal import butter, filtfilt

from octosense.core.contracts import AxisContract
from octosense.core.errors import MetadataError
from octosense.io.tensor import RadioTensor
from octosense.transforms.core.base import BaseTransform


class Widar3PacketOrderLowpass(BaseTransform):
    """Apply the source's two sixth-order lowpasses at 0.06 cycles per packet."""

    @property
    def input_contract(self):
        return AxisContract(required_axes=["time"])

    @property
    def output_contract(self):
        return AxisContract(required_axes=["time"])

    def forward(self, x):
        values = x.as_tensor()
        axis = x.get_axis_index("time")
        coord = x.metadata.get_coord("time")
        if coord is not None:
            timestamps = np.asarray(coord.values, dtype=np.float64)
            if (
                coord.dims != ("time",)
                or coord.unit != "s"
                or timestamps.shape != (values.shape[axis],)
                or not np.isfinite(timestamps).all()
                or np.any(np.diff(timestamps) < 0)
                or len(timestamps) < 2
                or timestamps[-1] <= timestamps[0]
            ):
                raise MetadataError(
                    "Widar3 packet filter requires valid chronological seconds coordinates"
                )
        b, a = butter(6, 0.12, "low")
        dtype = np.complex128 if values.is_complex() else np.float64
        filtered = np.asarray(values.detach().cpu().numpy(), dtype=dtype)
        for _ in range(2):
            filtered = filtfilt(b, a, filtered, axis=axis)
        output = torch.as_tensor(
            np.ascontiguousarray(filtered), dtype=values.dtype, device=values.device
        )
        metadata = x.metadata.copy()
        metadata.add_transform(
            "Widar3PacketOrderLowpass",
            {
                "cutoff_cycles_per_packet": 0.06,
                "order": 6,
                "passes": 2,
                "source_nominal_rate_hz": 1000.0,
                "physical_time_resampling": False,
                "source": "RF-CRATE/Open_Datasets/widar3/save_preprocessed_csi.py::preprocess_CSI",
            },
            consumed_axes=["time"],
            produced_axes=["time"],
            derivation="RF-CRATE packet-order filter; acquisition timestamps retained.",
        )
        return RadioTensor(output, x.axis_schema, metadata)
