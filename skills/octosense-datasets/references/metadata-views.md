# Metadata views and split audits

`DatasetView(source, indices, metadata_rows=rows, label_mapping=...)` requires one
row per index: `rows[p]` describes `source[indices[p]]`. Preserve any supplied label
mapping. `source` needs `__len__` and `__getitem__`; metadata operations do not load
samples, so no RF tensor is needed.

### Packaged Parquet snapshots for builtin datasets

Every built-in dataset packages clean, URL-free per-sample attribute tables under
`src/octosense/datasets/builtin/<id>/metadata/*.parquet` (`sample_id`, `room_id`,
`subject_id`, `rx_id`, `label`, `label_name`, etc.), keeping all download/provenance
URLs and upstream file/defect receipts separated in `sources.yaml` and `<id>/sources/`.
When `path=None` and `OCTOSENSE_DATASETS_ROOT` is unset (`download=None`),
`octo.datasets.load(dataset_id)` builds `DatasetView` directly from `metadata/*.parquet`
(`SnapshotLazyDataset`) in milliseconds without scanning disk or downloading archives
upfront. `describe()`, `metadata_rows()`, `filter()`, `partition()`, `split()` (reading
top-level `builtin/<id>/splits/*.yaml` and split sidecars), and `metadata_overlap()`
all run offline—even for gated datasets such as `hupr` and `falldar`. Sample decoding
and archive acquisition (`acquire_sources`) happen lazily on `view[i]` or
`view.audit_modalities()`, or eagerly when `download="all"` is passed; see
[builtin loading](builtin-loading.md).

```python
# Metadata-only example
import octosense as octo

class MetadataSource:
    def __init__(self, count):
        self.count = count
    def __len__(self):
        return self.count
    def __getitem__(self, index):
        raise RuntimeError("Metadata-only source: sample loading is unavailable")

rows = [
    {"sample_id": "capture-a", "room": "west", "session_id": "morning"},
    {"sample_id": "capture-b", "room": "east", "session_id": "morning"},
    {"sample_id": "capture-c", "room": "west", "session_id": "evening"},
]
view = octo.datasets.DatasetView(
    MetadataSource(len(rows)), range(len(rows)), metadata_rows=rows,
)
train, test = view.partition(
    room="west", matched_split_name="train", remainder_split_name="test"
)
overlap = train.metadata_overlap(test, fields=("session_id",))
assert overlap == {"session_id": ["morning"]}
exported = [
    {**row, "split": part.split}
    for part in (train, test) for row in part.metadata_rows()
]
```

`partition(...)` returns `(matched, remainder)`. Their split names do not replace
source `row["split"]`; export each returned view's role as above. The task defines
the roles and which overlapping fields imply leakage.

`left.metadata_overlap(right, fields=...)` compares exactly those two views and
returns `{field: shared_values}` for shared **composite** keys; multiple fields
form one tuple, not independent checks. Neither operand becomes its complement. To audit
existing metadata groups, select each with `view.partition(split="...")[0]`.
For a builtin dataset view, apply a declared top-level split scheme (`splits/*.yaml`) with `view.split(...)` (e.g. `view.split()["test"]`); for a pre-split `from_tensor` view, use `view.get_split("test")`.
Audit coverage, unique IDs and required disjointness after constructing new groups.

### Sample availability and portable split manifests

Use the canonical `octo.datasets` exports for these operations:

- `audit_modalities(samples, modalities=..., inspectors=..., required_modalities=...)`
  audits an explicit sample-ID-to-modality-to-path mapping. States are `available`,
  `missing`, `invalid`, `not_inspected`, and `error`. Missing paths are distinct from
  paths not supplied. `inspect_npy` checks nonempty finite numeric arrays with pickle
  disabled; it does not verify calibration or physical meaning. Custom validators
  must use `InspectorSpec(check=..., contract_id=..., version=...)`.
- Preserve `AvailabilityReport.to_dict()` and use `eligible_sample_ids` to select
  actual experiment members. Coverage includes explicit all/inspected/validated
  denominators and exclusions. Adapter declarations do not replace this audit.
- `build_split_manifest({"train": train, "test": test}, dataset_id=...,
  data_version=..., protocol=...)` consumes views through `metadata_rows()` without
  loading payloads, or accepts plain records. Mapping keys define effective roles.
  The digest covers canonical JSON metadata and membership, not undeclared payload
  bytes. Use `save()` and `SplitManifest.load(..., expected_data_version=...)` to
  verify the saved document; each record must have a unique ID within its role.
- `audit_split_leakage(manifest, identity_fields=("sample_id", "subject_id"))`
  checks each requested identity independently. For complete sample byte hashes,
  declare `content_hash_field=...` and `content_hash_scope="sample_payload_bytes"`.
  Compute hashes explicitly with `file_sha256`.
- `WindowSpec(unit=..., min_gap=...)` checks half-open windows from a shared recording.
  To identify recordings by byte digest, also set `recording_field="recording_sha256"`
  and `recording_hash_scope="source_recording_bytes"`. A source recording digest is
  not a window's complete sample digest. Both coordinates and gap use the stated unit.
- Report `status`, `coverage`, `configuration`, and findings together. Missing evidence
  yields `incomplete`; insufficient comparison pairs yield `not_checked`.
  `checked_no_findings` covers only requested checks and supplied evidence.

### Explicit OctoSense storage backend

Use `octo.datasets.save(view, path, backend="octosense", data_version="...")` to
materialize an adapter-output view, then `octo.datasets.load(dataset_id, path=path,
backend="octosense", options={"device": "cpu"})` to reopen only that Zarr package.
`backend="source"` uses registered adapters. There is no backend fallback, inferred
compatibility migration, missing-chunk fill, or automatic overwrite. Arrays preserve
numeric dtype, named axes, multidimensional coordinates, and target structure.
Metadata-only queries do not read numeric chunks; sample access is eager within the
requested sample. The dataset-view development profile records unknown physical
meaning as `array.numeric`, `task_derived`; it does not reconstruct raw acquisition
streams or full v0.1 ragged selections. See `docs/design/octosense-zarr-backend-implementation.md`.
