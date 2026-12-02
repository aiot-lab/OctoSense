# Named axes to model inputs

Use for image layouts or model-contract layouts. Inputs must carry their actual axes and metadata.

```python
import octosense as octo
from octosense.transforms.ops.axis import AxisNormalize
from octosense.transforms.ops.complex import Magnitude
from octosense.transforms.ops.spectral import STFT
```

For an image model, import the adapter from its owning module:

```python
from octosense.transforms.adapters.to_image import ToImage

image_transforms = octo.transforms.compose([
    AxisNormalize(axis_name="subc", method="l2"),
    STFT(axis_name="time", n_fft=256, hop_length=128, onesided=False),
    Magnitude(),
    ToImage(channel_axes=("subc", "tx", "rx"), height_axis="freq", width_axis="frame"),
])
```

This example expects `time/subc/tx/rx` and measured `sample_rate`. `ToImage` resolves positions from the current schema and merges channels in declared `subc,tx,rx` order. Single-sample output axes are `("channel", "freq", "frame")`; extra input axes such as batch remain as leading axes. Do not precede it with integer-based permute/reshape. Select channel and spatial axes explicitly for other inputs.

For a model contract, import the canonical bridge from transforms. This contract describes a single sample with `feature,time`; input is real-valued `time,subc,tx,rx`, such as magnitude. The execution layer manages batching, so batch is not listed in contract `axes`.

```python
from octosense.transforms.adapters.auto_align import AutoAlign

bridge = octo.transforms.compose([
    AutoAlign(
        model_or_contract={
            "axes": ("feature", "time"),
            "dtype_kind": "real",
            "fixed_sizes": {},
            "layout": "BFT",
        },
        axis_map={"feature": ("subc", "tx", "rx"), "time": "time"},
    )
])
```
