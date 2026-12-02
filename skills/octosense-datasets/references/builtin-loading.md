# Builtin dataset loading

```python
import octosense as octo
```

## Snapshot-first `octo.datasets.load()`

```python
view = octo.datasets.load(
    "widar3",
    modalities=["wifi"],
    variant="full",
    representation="raw_csi",
    task="gesture6",
)
splits = view.split("cross_domain")
```

By default (`path=None`, `OCTOSENSE_DATASETS_ROOT` unset, `download=None`), `octo.datasets.load(dataset_id, ...)` constructs a `DatasetView` in milliseconds directly from packaged sample tables (`src/octosense/datasets/builtin/<id>/metadata/*.parquet` via `SnapshotLazyDataset`) without scanning disk or downloading archives upfront:

- **Offline metadata operations**: `view.describe()`, `view.describe_tree()`, `view.metadata_rows()`, `view.filter(...)`, `view.split(...)`, and `left.metadata_overlap(right, ...)` all run offline immediately, including for gated datasets (`hupr`, `falldar`).
- **Lazy vs eager source acquisition**: Physical files and verified cache downloads (`acquire_sources` into `${XDG_CACHE_HOME:-~/.cache}/octosense/datasets/<id>/release`) trigger lazily on `view[i]` or `view.audit_modalities()`, or eagerly upfront when `download="all"` is passed (`download="lazy"` streams individual files where supported, such as `octonet`).
- **Local directory override**: Pass `path="data/<id>"` (or set `OCTOSENSE_DATASETS_ROOT`) to bind directly to an extracted local release; gated datasets (`application_required` / `manual_only`) require `path=` before sample materialization (`view[i]`).

Widar3 declares variants `full` and `sample`, representations `raw_csi` and `bvp`, and tasks `gesture22` and `gesture6`. Call `view.split()` (default split) or `view.split("cross_domain")` after loading to partition the population view into named splits (`splits["train"]`, `splits["val"]`, `splits["test"]`). Inspect any dataset's declared variants, modalities, sensors, representations, and defaults with `octosense.datasets.catalog.get_dataset_card(dataset_id)`.

Discover supported datasets through `octosense.datasets.catalog.dataset_cards()`. Registered IDs include `widar3`, `signfi`, `falldar`, `csi_bench`, `hupr`, `mmfi`, `octonet`, `operanet`, `widargait`, `xrf55`, and `xrfv2`. Express distinctions such as OctoNet WiFi or XRF55 raw CSI through `modalities`, `sensor`, `variant`, or `representation`, not historical spellings of `dataset_id`.

Inspect the working set with `view.describe()` / `view.describe_tree()` and partition via `view.split(...)` (or `view.get_split("test")` for pre-split `from_tensor` views). For filtering, grouping, or auditing, read [metadata views](metadata-views.md).

WiFi Gait (`widargait`) exposes the eight CSI_Gait archives as raw CSI receiver recordings; zero-byte files stay in the view and raise an error when read. CSI-Bench (`csi_bench`) requires the HDF5 dataset `CSI_amps`; another dataset cannot substitute for it.

## Builtin dataset layout contract

Each built-in dataset under `src/octosense/datasets/builtin/<id>/` separates acquisition provenance from sample metadata and uses top-level `tasks/` and `splits/` (no `bindings/` wrapper directory):

```text
src/octosense/datasets/builtin/<id>/
├── card.yaml         # core contract, modalities, variants (by source_id), default; NO inline sources
├── sources.yaml      # schema_version: 1, dataset_id, sources (url, mirrors, checksums, filename)
├── sources/          # upstream manifests / defect receipts (source_issues.json, tutorial_manifest.json, ...)
├── metadata/         # URL-free sample tables (*.parquet) and vocabularies (*-label.yaml)
├── schema.yaml       # queryable field and signal schema
├── citation.bib      # BibTeX citation
├── tasks/            # top-level task sidecars (*.yaml)
└── splits/           # top-level split schemes (*.yaml) + frozen manifest tables (*.parquet)
```

Ordered class vocabularies live in `metadata/*-label.yaml` under `labels`; each list index is the target ID. Tasks reference filenames through `label_file` or variant-specific `label_files`. `get_dataset_binding_payload(..., variant=...)` resolves those references into `labels`. OctoNet tutorial metadata references `full-label.yaml` and declares selected `activities`, preserving global IDs. SignFi lab150 declares its official snapshot vocabulary and source-name template; local subsets retain the observed-source-ID encoding.

Declarative rule/ratio splits live in `splits/*.yaml` (using `strategy: rules` or `strategy: ratio`), and frozen upstream membership splits live as paired `splits/<scheme>.yaml` (`strategy: manifest`) plus `splits/<scheme>.parquet` (`(split, sample_id)` or `(task, split, sample_id)` — for example `csi_bench/splits/*.parquet`, `xrfv2/splits/official.parquet`, and `octonet/splits/tutorial.parquet`). Sample `metadata/*.parquet` tables never store split assignment columns. Upstream file manifests and defect receipts (`source_issues.json`, `tutorial_manifest.json`, `full_manifest.json.gz`, `official_labels.json`, `upstream_empty_frames.json`) live under `sources/`.

## Audit adapter-owned sample files

CSI-Bench views expose their sample paths and versioned `CSI_amps` inspector to `view.audit_modalities()`. On a snapshot-backed view, `audit_modalities()` resolves or acquires the local dataset root on demand and reads each selected file to check for a nonempty, finite numeric array. This is not a physical calibration or label-validity check.

```python
train = view.split()["train"]
report = train.audit_modalities()
coverage = report.to_dict()["coverage"]
```

Do not generalize this adapter contract to every registered dataset. Missing inspection evidence remains explicit, rather than implying availability. See `examples/docs/pain_points/audited_training.py` for a registered OctoNet training workflow with automatically persisted audit artifacts.
