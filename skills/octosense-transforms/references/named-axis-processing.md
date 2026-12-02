# Named-axis API

```python
import octosense as octo
T = octo.transforms
signal = octo.io.RadioTensor.from_tensor(data, axes=axis_names, sample_rate=measured_rate_hz)
pipeline = T.compose(ops)
image = pipeline(signal)
actual_axes = image.axis_schema.axes
axis_sizes = dict(zip(actual_axes, image.shape))
assert actual_axes == expected_image_axes
# Validate axis_sizes before extraction.
values = image.as_tensor()
```

Factory: Torch/NumPy, complex dtype preserved; sample_rate creates SignalMetadata.
Use declared axes; no pretranspose. Alternatively pass metadata, not both.
Public `T` operators:

- `AxisNormalize(axis_name, method="l2", epsilon=...)`.
- `STFT(axis_name=..., n_fft=..., hop_length=..., win_length=..., window=None,
  center=..., pad_mode=..., normalized=..., onesided=...)`: None = periodic Hann;
  explicit windows must be `torch.Tensor`, not strings such as `"hann"`.
  Removes input axis, retains others in order, appends `freq,frame`; complex defaults two-sided.
- `Magnitude()`; `AxisResize(target_sizes={axis: size}, mode=..., align_corners=False)`.
- `Normalize(method="zscore", correction=..., epsilon=..., epsilon_mode="add")`:
  `(x-mean)/(std+epsilon)` over non-batch axes; defaults correction=1, epsilon_mode="clamp"
  (max(std,epsilon)); preserves axes/metadata.
- `ToImage(channel_axes=..., height_axis="freq", width_axis="frame")` merges channels
  in specified order; remaining axes precede `channel,freq,frame`.

Keep Normalize/ToImage in compose; check returned axes/sizes before extraction.
`op.expected_output_schema(input).axes` predicts names, not sizes. Call operators, not `.forward`.
[Detailed example and defaults](named-axis-example.md).
