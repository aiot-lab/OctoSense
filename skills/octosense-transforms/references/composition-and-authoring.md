# Transform composition and custom semantics

Read for Wi-Fi sanitization, sequence examples, or authoring a new transform.

## Principles

Write transforms around named axes and metadata, declaring input constraints and output updates. Preserve `RadioTensor` semantics instead of hardcoding integer permutations. Add `AutoAlign(model, axis_map=...)` to the ordered transforms passed to a loader or inference call.

## Entry points

```python
import octosense as octo

transforms = octo.transforms.compose([...])
```

Canonical operator paths:

- `octosense.transforms.ops.axis.AxisNormalize(...)`
- `octosense.transforms.ops.spectral.STFT(...)`
- `octosense.transforms.ops.complex.Magnitude(...)`
- `octosense.transforms.ops.normalize.Normalize(...)`
- `octosense.transforms.modalities.wifi.sanitize.PilotSubcarrierInterpolate(...)`
- `octosense.transforms.adapters.to_sequence.ToSequence(...)`
- `octosense.transforms.adapters.auto_align.AutoAlign(...)`

## Composition example

```python
import octosense as octo
from octosense.transforms.ops.axis import AxisNormalize
from octosense.transforms.ops.complex import Magnitude
from octosense.transforms.ops.normalize import Normalize
from octosense.transforms.ops.spectral import STFT
from octosense.transforms.modalities.wifi.sanitize import PilotSubcarrierInterpolate
from octosense.transforms.adapters.to_sequence import ToSequence

transforms = octo.transforms.compose([
    AxisNormalize(axis_name="subc", method="l2"),
    PilotSubcarrierInterpolate(),
    STFT(axis_name="time", n_fft=256, hop_length=128, onesided=False),
    Magnitude(),
    Normalize(method="zscore", per_sample=True),
    ToSequence(flatten_axes=("subc", "tx", "rx", "freq"), time_axis="frame", value="real"),
])
```

## Authoring requirements

Use explicit names such as `time`, `subc`, `tx`, and `rx`. Declare layout changes in the transform or model bridge; keep model-specific adaptation separate from general processing.

- Semantic-preserving operators, such as normalization, filtering, and magnitude extraction, change values without replacing the semantic boundary.
- Representation bridges such as `ToImage`, `ToSequence`, and `AutoAlign` map RF samples into model input layouts.
- Model-adaptation bridges belong to transforms. Pipelines consume them during execution rather than owning a second shape API.

## Common mistakes

- Assuming dimension zero is always time.
- Searching implementation for axis order instead of querying `expected_output_schema` or `result.axis_schema.axes`.
- Calling `as_tensor()` early and bypassing `permute_axes`, `ToImage`, or `AutoAlign` with integer permutations.
- Placing dataset split/label rules in a transform.
- Changing model shapes without updating their contracts.
- Treating internal keyed-payload helpers as public APIs, or describing `AutoAlign` as pipeline-owned.

The design combines dictionary-based composition, transform semantic contracts, and declarative signal processing.
