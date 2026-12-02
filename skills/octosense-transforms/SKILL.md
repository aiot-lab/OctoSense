---
name: octosense-transforms
description: "Required usage contract for named transforms, composition and tensor export."
---
# Transforms contract

Given a RadioTensor from IO and caller-selected parameters:

```python
import octosense as octo
T = octo.transforms
pipeline = T.compose([
    T.AxisNormalize(normalize_axis, method="l2", epsilon=l2_epsilon),
    T.STFT(axis_name=time_axis, n_fft=n_fft, hop_length=hop_length,
           win_length=win_length, window=None, center=center, pad_mode=pad_mode,
           normalized=normalized, onesided=onesided),
    T.Magnitude(),
    T.AxisResize(target_sizes=target_sizes, mode=resize_mode, align_corners=align_corners),
    T.Normalize(method="zscore", correction=correction, epsilon=zscore_epsilon, epsilon_mode="add"),
    T.ToImage(channel_axes=channel_axes, height_axis="freq", width_axis="frame"),
])
image = pipeline(signal)
actual_axes = image.axis_schema.axes
axis_sizes = dict(zip(actual_axes, image.shape))
assert actual_axes == expected_image_axes
assert tuple(image.shape) == expected_image_shape
values = image.as_tensor()
```

compose calls the real operators in order. STFT window: torch.Tensor or None
(periodic Hann), never a string. It removes the selected axis, retains the others
in order, then appends freq,frame; complex onesided=None is two-sided.
AxisNormalize L2 divides by max(norm,epsilon). AxisResize uses keyword target_sizes.
Normalize reduces non-batch axes: add uses std+epsilon; defaults correction=1 and
clamp (max(std,epsilon)). ToImage merges channel_axes in specified order; remaining
axes precede channel,freq,frame. Validate returned axes/sizes before extraction;
`op.expected_output_schema(signal).axes` predicts names, not sizes. Custom arithmetic
must preserve returned schema/metadata when rewrapping. Call operators, not .forward.

Optional details: [named axes](references/named-axis-processing.md),
[worked example](references/named-axis-example.md), [model bridges](references/model-bridges.md),
[composition/authoring](references/composition-and-authoring.md).

Coordinate propagation follows each coordinate's dims, not its name. Selection
slices all dependent coordinates; axis renaming updates dims. Merged, reduced or
redefined dimensions invalidate dependent coordinates unless the operator has an
explicit mapping; reasons appear in metadata.extra["coordinate_invalidations"].
TrackMeta(False) disables new history records, not structural coordinate updates.
