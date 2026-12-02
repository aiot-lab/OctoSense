---
name: octosense-io
description: "Required usage contract for RadioTensor construction, axes and metadata."
---
# IO contract

```python
import octosense as octo
signal = octo.io.RadioTensor.from_tensor(data, axes=axis_names, sample_rate=measured_rate_hz)
```

Torch/NumPy accepted; complex dtype is preserved. Declare axes in actual storage
order, without pretranspose. sample_rate constructs SignalMetadata; alternatively
pass metadata, never both. Match measured acquisition metadata to its original
sample identity at runtime; never invent missing rates or infer uniform sampling.
RadioTensor carries axis_schema and metadata. Inspect returned axes before
as_tensor(); custom tensor arithmetic must preserve axes and metadata on rewrap.
Optional [reader APIs](references/reader-apis.md).

Coordinates use `metadata.set_coord(name, values, unit, dims=(...))`. Omitted
dims is the same-name 1-D construction shorthand. Explicit dims must be a tuple
containing a subset of parent axes; values rank and each dimension length must match. Use dims=() for
scalars. Integer indexing removes coordinate dimensions, retaining scalar values;
permutation keeps each coordinate's own dims order. `sel` remains positional.
Serialized coordinates must already contain valid tuple dims. Missing or malformed
dims raise an error; no automatic migration or dependency inference occurs on restore.
