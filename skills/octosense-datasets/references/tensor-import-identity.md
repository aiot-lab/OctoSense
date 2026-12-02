# Tensor import and external identity

`octo.datasets.from_tensor` accepts a `torch.Tensor`, a `RadioTensor`, or a
sequence of `RadioTensor` samples. Convert NumPy with `torch.from_numpy` to
preserve the dtype. Supply integer or string targets. Set `dataset_id` and `variant` to identify
the collection. Use `axis_names`, `metadata`, or `modalities` to describe
the input as needed.

```python
import torch
import octosense as octo

# decoded_array: (sample, time, antenna); conversion preserves complex dtype.
view = octo.datasets.from_tensor(
    torch.from_numpy(decoded_array), target_values,
    axis_names=("sample", "time", "antenna"),
    dataset_id="decoded_wifi", variant="local", seed=seed,
)
```

The root view preserves input order. Named partitions select subsets of the
backing dataset. `test_ratio=None` omits the test partition. For an
untransformed classification view,
`view[p] = view.dataset[view.indices[p]]`: map external IDs by backing index,
not view position. Keep the returned signal and target together when exporting;
read the target from the view rather than looking it up again in the input labels.

```python
import octosense as octo


def import_with_external_ids(data, targets, sample_ids, *, axis_names, seed):
    if len(data) != len(targets) or len(data) != len(sample_ids):
        raise ValueError("Input rows, targets and IDs must have equal length")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("External sample IDs must be unique")
    view = octo.datasets.from_tensor(
        data, targets, axis_names=axis_names,
        dataset_id="external_data", variant="local", seed=seed,
    )
    return view, tuple(sample_ids)


def export_view(view, ids_by_backing_index):
    rows = []
    for position, backing_index in enumerate(view.indices):
        signal, target = view[position]
        rows.append({"sample_id": ids_by_backing_index[backing_index],
                     "target": target, "tensor": signal.as_tensor()})
    return sorted(rows, key=lambda row: row["sample_id"])
```

Bind sidecar IDs to their referenced files before import; directory/sidecar order
is not identity. Sort whole records, not IDs alone. Preserve the view's encoding
for string labels. Rebuild external index maps if replacing/materializing the
backing dataset. `metadata_rows()[p]` follows view order; generated metadata IDs
are not original filenames. For metadata-only views or split audits, read
[metadata views](metadata-views.md).
