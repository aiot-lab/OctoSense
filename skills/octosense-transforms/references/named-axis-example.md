# Named-axis processing

Keep `RadioTensor` until the model boundary. Choose parameters and channel order
from the application protocol. Match each sample's measured rate by ID; never
invent a rate or interpret irregular sampling as calibrated Doppler.

```python
import octosense as octo
from octosense.io.tensor import RadioTensor
from octosense.io.semantics.schema import AxisSchema
from octosense.io.semantics.metadata import SignalMetadata
from octosense.transforms.ops.axis import AxisNormalize
from octosense.transforms.ops.spectral import STFT
from octosense.transforms.ops.complex import Magnitude
from octosense.transforms.ops.resize import AxisResize
from octosense.transforms.adapters.to_image import ToImage

signal = RadioTensor(data, AxisSchema(tuple(axis_names)),
                     metadata=SignalMetadata(sample_rate=measured_rate_hz))
stft = STFT(**stft_options)
predicted_axes = stft.expected_output_schema(signal).axes
features = octo.transforms.compose([
    AxisNormalize(normalize_axis, method="l2", epsilon=epsilon),
    stft, Magnitude(),
    AxisResize(target_sizes=target_sizes, mode=resize_mode,
               align_corners=align_corners),
])(signal)
actual_axes = features.axis_schema.axes
axis_sizes = dict(zip(actual_axes, features.shape))
freq_position = features.get_axis_index("freq")
# For custom value-only arithmetic, inspect axes/shape before extracting values.
values = features.as_tensor()
# Apply application-specific arithmetic here, preserving axes and shape.
features = RadioTensor(values, features.axis_schema, metadata=features.metadata)
image = ToImage(channel_axes=channel_axes, height_axis="freq",
                width_axis="frame")(features)
# Compare image.axis_schema.axes and image.shape with the model contract here.
tensor = image.as_tensor()
```

- `AxisNormalize` divides by `max(L2_norm, epsilon)`.
- `STFT(axis_name="time", n_fft=256, hop_length=None, win_length=None,
  window=None, center=True, pad_mode="reflect", normalized=False, onesided=None)`
  defaults to periodic Hann. `onesided=None` is two-sided for complex input.
  It removes the input axis and appends `freq,frame`; inspect actual axes rather
  than guessing rank. Schema prediction gives names/order, not sizes.
- `AxisResize` takes keyword-only `target_sizes`, a mapping of 1–3 named axes;
  default mode is linear/bilinear/trilinear, `align_corners=False`; axis order stays.
- `ToImage` merges channels in declared order. Unmerged axes precede
  `channel,freq,frame`. For reorder-only use `permute_axes(*desired_axes)` with
  every axis once. Call operators normally, not `.forward`.
- `as_tensor()` removes semantic checks; inspect actual axes and shape before
  every extraction, including intermediate custom reductions. A later image-axis
  check does not validate an earlier extraction. Reuse the returned schema and
  metadata when wrapping value-only results; a shape/axis change needs a new contract.
  It does not detach or move to CPU. See [model bridges](model-bridges.md).
