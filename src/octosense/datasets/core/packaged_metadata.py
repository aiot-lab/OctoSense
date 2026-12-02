"""Packaged Parquet sample-metadata helpers and lazy DatasetView backing."""

from __future__ import annotations

import copy
import json
import os
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from functools import lru_cache
from importlib import import_module
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import pyarrow as pa  # type: ignore[import-untyped]
import pyarrow.parquet as pq  # type: ignore[import-untyped]
from torch.utils.data import Dataset

from octosense.core import DescribeNode, ensure_describe_node
from octosense.datasets.core.manifest import manifest_from_rows
from octosense.datasets.views.dataset_view import DatasetView, deferred_sample_describe_node
from octosense.io.tensor import RadioTensor

if TYPE_CHECKING:
    from octosense.datasets.core.schema import DatasetMetadata

_OPTIONAL_KEYS_METADATA = b"octosense_optional_keys"
_FORBIDDEN_URL_TOKENS = ("http://", "https://", "ftp://", "://")
FORBIDDEN_PARQUET_COLUMNS: frozenset[str] = frozenset(
    {
        # Verification, provenance, and upstream audit fields
        "label_source",
        "label_source_page",
        "label_source_sha256",
        "metadata_source",
        "metadata_line",
        "assembly_policy",
        "source_revision",
        "source_repository",
        "source_manifest_sha256",
        "sample_granularity",
        "source_status",
        "source_bytes",
        "source_declared_bytes",
        "source_declared_status",
        "source_payload_sha256",
        "source_payload_status",
        "source_array_shape",
        "source_mat_class",
        "source_shape_normalization",
        "source_observation_status",
        "source_observation_count",
        "source_file_statuses",
        "source_missing_count",
        "source_empty_count",
        "source_file_count",
        "upstream_source_status",
        "upstream_source_evidence",
        "upstream_empty_count",
        "upstream_empty_frame_paths",
        "upstream_local_match_count",
        "upstream_observation_status",
        "upstream_observation_evidence",
        "empty_frame_paths",
        "empty_frame_count",
        "inspection_scope",
        "source_annotation_extra_start",
        "source_annotation_extra_end",
        "source_annotation_field_count",
        # Split/partition assignment results belong in splits/, never sample metadata
        "split",
        "assigned_split",
        "partitions",
        "official_partition",
        "source_split",
        # Dataset/selection constants & sequential row indices
        "modality",
        "variant",
        "variant_key",
        "representation",
        "requested_representation",
        "task",
        "task_binding",
        "sensor",
        "radar_source",
        "sample_index",
    }
)


def find_forbidden_sample_parquet_columns(
    columns: Iterable[str],
    *,
    allow_source_partition: bool = False,
) -> list[str]:
    """Return forbidden provenance, constant, or split/partition sample columns."""
    forbidden: set[str] = set()
    for raw_col in columns:
        col = str(raw_col)
        lowered = col.lower()
        if col in FORBIDDEN_PARQUET_COLUMNS:
            forbidden.add(col)
        elif ("split" in lowered or "partition" in lowered) and not (
            allow_source_partition and col == "source_partition"
        ):
            forbidden.add(col)
    return sorted(forbidden)


def _compact_arrow_array(values: list[Any]) -> Any:
    """Choose narrow integer or dictionary-encoded Arrow types without losing precision."""
    non_null = [value for value in values if value is not None]
    if not non_null:
        return pa.array(values)
    if all(type(value) is bool for value in non_null):
        return pa.array(values, type=pa.bool_())
    if all(type(value) is int for value in non_null):
        lo = min(non_null)
        hi = max(non_null)
        if -128 <= lo and hi <= 127:
            return pa.array(values, type=pa.int8())
        if -32768 <= lo and hi <= 32767:
            return pa.array(values, type=pa.int16())
        if -2147483648 <= lo and hi <= 2147483647:
            return pa.array(values, type=pa.int32())
        return pa.array(values, type=pa.int64())
    if all(type(value) is str for value in non_null):
        unique_values = list(dict.fromkeys(non_null))
        if len(unique_values) <= max(64, len(values) // 8) and len(unique_values) < 32760:
            code_map = {item: idx for idx, item in enumerate(unique_values)}
            indices = [None if v is None else code_map[v] for v in values]
            idx_type = pa.int8() if len(unique_values) <= 127 else pa.int16()
            return pa.DictionaryArray.from_arrays(
                pa.array(indices, type=idx_type),
                pa.array(unique_values, type=pa.string()),
            )
        return pa.array(values, type=pa.string())
    return pa.array(values)


def assert_no_urls_in_metadata(value: object, *, context: str = "metadata") -> None:
    """Reject any URL token inside packaged sample metadata keys or values."""
    if isinstance(value, str):
        lowered = value.lower()
        for token in _FORBIDDEN_URL_TOKENS:
            if token in lowered:
                raise ValueError(
                    f"URL token {token!r} is forbidden in {context}; move download/provenance "
                    f"URLs into sources.yaml or sources/: {value!r}"
                )
        return
    if isinstance(value, Mapping):
        for key, item in value.items():
            assert_no_urls_in_metadata(str(key), context=f"{context}.key")
            assert_no_urls_in_metadata(item, context=f"{context}[{key!r}]")
        return
    if isinstance(value, Sequence) and not isinstance(value, (bytes, bytearray)):
        for index, item in enumerate(value):
            assert_no_urls_in_metadata(item, context=f"{context}[{index}]")


def write_packaged_parquet(
    parquet_path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write validated, URL-free sample metadata rows to a compressed Parquet file."""
    if not rows:
        raise ValueError(f"Refusing to write empty packaged metadata table: {parquet_path}")

    normalized_rows: list[dict[str, Any]] = []
    seen_sample_ids: set[str] = set()
    all_keys: list[str] = []
    seen_keys: set[str] = set()

    for idx, raw_row in enumerate(rows):
        row = dict(raw_row)
        assert_no_urls_in_metadata(row, context=f"{parquet_path.name}[{idx}]")
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip():
            raise ValueError(
                f"Packaged metadata row {idx} in {parquet_path} is missing a non-empty sample_id."
            )
        if sample_id in seen_sample_ids:
            raise ValueError(
                f"Packaged metadata in {parquet_path} contains duplicate sample_id {sample_id!r}."
            )
        seen_sample_ids.add(sample_id)
        for key in row:
            key_str = str(key)
            if key_str not in seen_keys:
                seen_keys.add(key_str)
                all_keys.append(key_str)
        normalized_rows.append(row)

    forbidden_present = find_forbidden_sample_parquet_columns(
        all_keys,
        allow_source_partition=(parquet_path.parent.parent.name == "xrf55"),
    )
    if forbidden_present:
        raise ValueError(
            f"Packaged metadata {parquet_path} contains forbidden provenance/constant/split "
            f"columns: {forbidden_present}"
        )

    all_null_cols = [
        key for key in all_keys if all(row.get(key) is None for row in normalized_rows)
    ]
    if all_null_cols:
        raise ValueError(
            f"Packaged metadata {parquet_path} contains all-null columns: {all_null_cols}"
        )

    optional_keys = sorted(
        key for key in all_keys if not all(key in row for row in normalized_rows)
    )
    table = pa.table(
        {key: _compact_arrow_array([row.get(key) for row in normalized_rows]) for key in all_keys}
    )
    existing_meta = dict(table.schema.metadata or {})
    existing_meta[_OPTIONAL_KEYS_METADATA] = json.dumps(optional_keys).encode("utf-8")
    table = table.replace_schema_metadata(existing_meta)

    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        parquet_path,
        compression="zstd",
        compression_level=9,
    )


@lru_cache(maxsize=64)
def _cached_parquet_rows(
    resolved_path: str,
    mtime_ns: int,
    size: int,
) -> tuple[tuple[dict[str, Any], ...], bool]:
    del mtime_ns, size
    table = pq.read_table(resolved_path)
    meta = table.schema.metadata or {}
    optional_raw = meta.get(_OPTIONAL_KEYS_METADATA)
    optional_keys: frozenset[str] = (
        frozenset(json.loads(optional_raw.decode("utf-8"))) if optional_raw else frozenset()
    )
    raw_rows = table.to_pylist()
    has_nested = False
    cleaned_rows: list[dict[str, Any]] = []
    for raw in raw_rows:
        if optional_keys:
            row = {
                k: v
                for k, v in raw.items()
                if not (v is None and k in optional_keys)
            }
        else:
            row = dict(raw)
        if not has_nested:
            for val in row.values():
                if isinstance(val, (list, dict)):
                    has_nested = True
                    break
        cleaned_rows.append(row)
    return tuple(cleaned_rows), has_nested


def read_packaged_parquet(parquet_path: Path) -> list[dict[str, Any]]:
    """Read packaged sample metadata rows from Parquet with mtime-aware caching."""
    resolved = parquet_path.resolve()
    stat = resolved.stat()
    rows, has_nested = _cached_parquet_rows(str(resolved), stat.st_mtime_ns, stat.st_size)
    if has_nested:
        return [copy.deepcopy(row) for row in rows]
    return [dict(row) for row in rows]


_SPLIT_PARQUET_REQUIRED_KEYS = frozenset({"split", "sample_id"})
_SPLIT_PARQUET_ALLOWED_KEYS = frozenset({"split", "sample_id", "task"})


def _normalize_split_parquet_rows(
    parquet_path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> tuple[list[dict[str, str]], list[str]]:
    if not rows:
        raise ValueError(f"Refusing to read/write empty split manifest table: {parquet_path}")

    has_task: bool | None = None
    normalized: list[dict[str, str]] = []
    seen_keys: dict[tuple[str | None, str], str] = {}

    for idx, raw_row in enumerate(rows):
        row = dict(raw_row)
        assert_no_urls_in_metadata(row, context=f"{parquet_path.name}[{idx}]")
        keys = set(row)
        unknown = keys - _SPLIT_PARQUET_ALLOWED_KEYS
        if unknown:
            raise ValueError(
                f"Split manifest {parquet_path} row {idx} contains unsupported column(s): "
                f"{sorted(unknown)}; expected subset of {sorted(_SPLIT_PARQUET_ALLOWED_KEYS)}."
            )
        missing = _SPLIT_PARQUET_REQUIRED_KEYS - keys
        if missing:
            raise ValueError(
                f"Split manifest {parquet_path} row {idx} is missing required column(s): "
                f"{sorted(missing)}."
            )
        row_has_task = "task" in row
        if has_task is None:
            has_task = row_has_task
        elif row_has_task != has_task:
            raise ValueError(
                f"Split manifest {parquet_path} row {idx} has inconsistent 'task' presence."
            )

        raw_split = row["split"]
        raw_sid = row["sample_id"]
        if not isinstance(raw_split, str) or not raw_split.strip():
            raise ValueError(
                f"Split manifest {parquet_path} row {idx} requires a non-empty string 'split'."
            )
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise ValueError(
                f"Split manifest {parquet_path} row {idx} requires a non-empty string 'sample_id'."
            )
        split_name = raw_split.strip()
        sample_id = raw_sid.strip()

        task_name: str | None = None
        if has_task:
            raw_task = row["task"]
            if not isinstance(raw_task, str) or not raw_task.strip():
                raise ValueError(
                    f"Split manifest {parquet_path} row {idx} requires a non-empty string 'task'."
                )
            task_name = raw_task.strip()

        dedup_key = (task_name, sample_id)
        if dedup_key in seen_keys:
            previous_split = seen_keys[dedup_key]
            scope = f"task {task_name!r} " if task_name is not None else ""
            if previous_split == split_name:
                raise ValueError(
                    f"Split manifest {parquet_path} ({scope}split {split_name!r}) contains "
                    f"duplicate sample_id {sample_id!r}."
                )
            raise ValueError(
                f"Split manifest {parquet_path} ({scope}) overlaps between "
                f"{previous_split!r} and {split_name!r} on sample_id {sample_id!r}."
            )
        seen_keys[dedup_key] = split_name
        entry: dict[str, str] = {"split": split_name, "sample_id": sample_id}
        if task_name is not None:
            entry["task"] = task_name
        normalized.append(entry)

    ordered_columns = ["task", "split", "sample_id"] if has_task else ["split", "sample_id"]
    return normalized, ordered_columns


def write_packaged_split_parquet(
    parquet_path: Path,
    rows: Sequence[Mapping[str, Any]],
) -> None:
    """Write validated, URL-free split membership rows to a compressed Parquet file."""
    normalized, ordered_columns = _normalize_split_parquet_rows(parquet_path, rows)
    table = pa.Table.from_pydict(
        {col: [row[col] for row in normalized] for col in ordered_columns}
    )
    parquet_path.parent.mkdir(parents=True, exist_ok=True)
    pq.write_table(
        table,
        parquet_path,
        compression="zstd",
        compression_level=9,
    )


@lru_cache(maxsize=64)
def _cached_split_parquet_rows(
    resolved_path: str,
    mtime_ns: int,
    size: int,
) -> tuple[dict[str, str], ...]:
    del mtime_ns, size
    path = Path(resolved_path)
    table = pq.read_table(resolved_path)
    raw_rows = table.to_pylist()
    normalized, _ = _normalize_split_parquet_rows(path, raw_rows)
    return tuple(normalized)


def read_packaged_split_parquet(parquet_path: Path) -> list[dict[str, str]]:
    """Read validated split membership rows from Parquet with mtime-aware caching."""
    resolved = parquet_path.resolve()
    stat = resolved.stat()
    rows = _cached_split_parquet_rows(str(resolved), stat.st_mtime_ns, stat.st_size)
    return [dict(row) for row in rows]


def default_release_cache_root(dataset_id: str) -> Path:
    """Resolve the canonical XDG dataset release cache root."""
    cache_base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache").expanduser()
    return (cache_base / "octosense" / "datasets" / dataset_id / "release").resolve()


_GATED_LAYOUT_HINTS: dict[str, str] = {
    "falldar": (
        "Extract its original DAT recordings into /path/to/FallDar/dat, "
        "preserving the dated directories."
    ),
    "hupr": (
        "The root must contain radar/single_N/{hori,vert}/adc_data.bin "
        "(or radar_maps/single_N.pkl when representation='radar_map') "
        "and annotations/hrnet_annot_{train,val,test}.json."
    ),
}


def require_gated_local_source(
    dataset_id: str,
    root: str | Path | None,
    *,
    representation: str | None = None,
) -> Path:
    """Validate an authorized local dataset root or raise actionable acquisition guidance."""
    from octosense.datasets.catalog import get_dataset_card

    card = get_dataset_card(dataset_id)
    url = card.access.application_url or card.access.release_url
    effective_rep = str(representation or card.default.representation)
    if dataset_id == "hupr" and effective_rep == "radar_map":
        layout_hint = (
            "The root must contain radar_maps/single_N.pkl "
            "and annotations/hrnet_annot_{train,val,test}.json."
        )
    else:
        layout_hint = _GATED_LAYOUT_HINTS.get(dataset_id, "")
    hint_suffix = f" {layout_hint}" if layout_hint else ""
    message = (
        f"{card.display_name} requires publisher-authorized local data. "
        f"Obtain access via {url}, extract the release locally, then call "
        f'datasets.load("{dataset_id}", path="/path/to/{card.display_name}", '
        f"modalities=[{card.default.modality!r}], variant={card.default.variant!r}, "
        f"representation={effective_rep!r}, task={card.default.task!r})."
        f"{hint_suffix}"
    )
    if root is None:
        raise FileNotFoundError(message)
    resolved = Path(root)
    if not resolved.is_dir() or not any(resolved.iterdir()):
        raise FileNotFoundError(message)
    return resolved


def acquire_public_or_require_local_root(
    dataset_id: str,
    *,
    variant: str,
    modalities: Sequence[str],
    representation: str | None = None,
    sensor: str | None = None,
    source_root: Path | None = None,
) -> Path:
    """Acquire verified public sources on demand, or raise gated-access guidance."""
    from octosense.datasets.card import resolve_sources
    from octosense.datasets.catalog import get_dataset_card

    card = get_dataset_card(dataset_id)
    if card.access.kind != "public_download":
        require_gated_local_source(dataset_id, None, representation=representation)

    ordered_sources = []
    seen_source_ids: set[str] = set()
    for mod_name in modalities:
        mod_spec = card.modalities[mod_name]
        mod_sensor = sensor if mod_spec.sensors else None
        if representation is not None and representation in mod_spec.representations:
            mod_rep = representation
        elif len(mod_spec.representations) == 1:
            mod_rep = next(iter(mod_spec.representations))
        else:
            mod_rep = card.default.representation
        for source_file in resolve_sources(
            card,
            variant=variant,
            modality=mod_name,
            representation=mod_rep,
            sensor=mod_sensor,
        ):
            if source_file.source_id not in seen_source_ids:
                seen_source_ids.add(source_file.source_id)
                ordered_sources.append(source_file)

    target_root = (
        Path(source_root).expanduser().resolve()
        if source_root is not None
        else default_release_cache_root(dataset_id)
    )
    download_mod = import_module(f"octosense.datasets.builtin.{dataset_id}.download")
    return Path(download_mod.acquire_sources(tuple(ordered_sources), target_root)).resolve()


class SnapshotLazyDataset(Dataset[tuple[RadioTensor, Any]]):
    """Metadata-first Dataset backed by packaged Parquet rows and lazy sample materialization."""

    def __init__(
        self,
        rows: Sequence[Mapping[str, Any]],
        *,
        dataset_metadata: DatasetMetadata,
        acquire_root_fn: Callable[[], Path],
        materialize_dataset_fn: Callable[[Path], Any],
        label_mapping: Mapping[str, int] | None = None,
        target_schema: Mapping[str, object] | None = None,
        sample_describe_node: DescribeNode | dict[str, object] | None = None,
        extra_attrs: Mapping[str, Any] | None = None,
    ) -> None:
        self._rows: list[dict[str, Any]] = [copy.deepcopy(dict(r)) for r in rows]
        sample_slice = self._rows[: min(len(self._rows), 64)]
        self._has_nested = any(
            isinstance(v, (list, dict)) for r in sample_slice for v in r.values()
        )
        self._dataset_metadata = dataset_metadata
        self._acquire_root_fn = acquire_root_fn
        self._materialize_dataset_fn = materialize_dataset_fn
        self._label_mapping = dict(label_mapping) if label_mapping is not None else None
        self._target_schema = (
            copy.deepcopy(dict(target_schema)) if target_schema is not None else None
        )
        self._sample_describe_node = sample_describe_node
        self._lock = threading.RLock()
        self._resolved_root: Path | None = None
        self._live_dataset: Any | None = None
        self._sample_id_to_live_idx: dict[str, int] | None = None
        if extra_attrs:
            for key, value in extra_attrs.items():
                setattr(self, str(key), value)

    def __len__(self) -> int:
        return len(self._rows)

    @property
    def dataset_metadata(self) -> DatasetMetadata:
        return self._dataset_metadata

    def metadata_rows(self) -> list[dict[str, Any]]:
        if self._has_nested:
            return [copy.deepcopy(row) for row in self._rows]
        return [dict(row) for row in self._rows]

    def get_sample_id(self, index: int) -> str:
        idx = index + len(self._rows) if index < 0 else index
        if not 0 <= idx < len(self._rows):
            raise IndexError(f"Sample index {index} out of range for length {len(self._rows)}")
        return str(self._rows[idx]["sample_id"])

    def get_labels(self) -> list[int]:
        if not self._rows or any("label" not in row or row["label"] is None for row in self._rows):
            raise AttributeError(
                "SnapshotLazyDataset rows do not carry categorical integer 'label'"
            )
        return [int(row["label"]) for row in self._rows]

    def get_label_mapping(self) -> dict[str, int]:
        if self._label_mapping is None:
            raise AttributeError("SnapshotLazyDataset does not declare a categorical label_mapping")
        return dict(self._label_mapping)

    def get_target_schema(self) -> dict[str, object]:
        if self._target_schema is None:
            raise AttributeError("SnapshotLazyDataset does not declare a target_schema")
        return copy.deepcopy(self._target_schema)

    def sample_describe_tree(self) -> DescribeNode:
        if self._sample_describe_node is not None:
            node = ensure_describe_node(self._sample_describe_node)
            return node.with_name("sample") if node.name != "sample" else node
        return deferred_sample_describe_node(schema_source="packaged_parquet")

    def ensure_dataset_root(self) -> Path:
        """Acquire or validate the underlying dataset root on demand."""
        with self._lock:
            if self._resolved_root is None:
                self._resolved_root = Path(self._acquire_root_fn()).resolve()
            return self._resolved_root

    def _ensure_live_dataset(self) -> tuple[Any, dict[str, int]]:
        with self._lock:
            if self._live_dataset is None or self._sample_id_to_live_idx is None:
                root = self.ensure_dataset_root()
                live_ds = self._materialize_dataset_fn(root)
                id_map: dict[str, int] = {}
                rows_fn = getattr(live_ds, "metadata_rows", None)
                if callable(rows_fn):
                    for pos, row in enumerate(rows_fn()):
                        sid = row.get("sample_id")
                        if sid is not None:
                            id_map[str(sid)] = pos
                else:
                    sid_fn = getattr(live_ds, "get_sample_id", None)
                    if callable(sid_fn):
                        for pos in range(len(live_ds)):
                            id_map[str(sid_fn(pos))] = pos
                self._live_dataset = live_ds
                self._sample_id_to_live_idx = id_map
            return self._live_dataset, self._sample_id_to_live_idx

    def _resolve_live_position(self, index: int) -> tuple[Any, int]:
        idx = index + len(self._rows) if index < 0 else index
        if not 0 <= idx < len(self._rows):
            raise IndexError(f"Sample index {index} out of range for length {len(self._rows)}")
        sample_id = str(self._rows[idx]["sample_id"])
        live_ds, id_map = self._ensure_live_dataset()
        live_idx = id_map.get(sample_id)
        if live_idx is None:
            raise FileNotFoundError(
                f"Sample {sample_id!r} was not found in local dataset root {self._resolved_root}."
            )
        return live_ds, live_idx

    def __getitem__(self, index: int) -> tuple[RadioTensor, Any]:
        idx = index + len(self._rows) if index < 0 else index
        live_ds, live_idx = self._resolve_live_position(idx)
        signal, target = cast(tuple[RadioTensor, Any], live_ds[live_idx])
        if (
            self._label_mapping is not None
            and isinstance(target, int)
            and not isinstance(target, bool)
        ):
            class_name: str | None = None
            live_mapping_fn = getattr(live_ds, "get_label_mapping", None)
            if callable(live_mapping_fn):
                live_mapping = live_mapping_fn()
                if isinstance(live_mapping, Mapping):
                    inv_live = {int(v): str(k) for k, v in live_mapping.items()}
                    class_name = inv_live.get(int(target))
            if class_name is None:
                extra = getattr(getattr(signal, "metadata", None), "extra", None)
                if isinstance(extra, Mapping):
                    raw_name = extra.get("label_name")
                    if isinstance(raw_name, str) and raw_name.strip():
                        class_name = raw_name.strip()
            if class_name is None or class_name not in self._label_mapping:
                raise ValueError(
                    f"Unrecognized class label {class_name!r} for packaged vocabulary "
                    f"{sorted(self._label_mapping)!r}."
                )
            canonical_target = int(self._label_mapping[class_name])
            expected_label = self._rows[idx].get("label")
            if (
                expected_label is not None
                and isinstance(expected_label, int)
                and not isinstance(expected_label, bool)
                and int(expected_label) != canonical_target
            ):
                raise ValueError(
                    f"Packaged label {int(expected_label)} disagrees with live sample label "
                    f"{class_name!r} ({canonical_target}) for sample_id="
                    f"{self._rows[idx].get('sample_id')!r}."
                )
            target = canonical_target
        return signal, target

    def modality_audit_paths(self, index: int) -> dict[str, str | Path | None]:
        live_ds, live_idx = self._resolve_live_position(index)
        provider = getattr(live_ds, "modality_audit_paths", None)
        if callable(provider):
            return dict(provider(live_idx))
        return {}

    def modality_audit_inspectors(self) -> dict[str, Any]:
        live_ds, _ = self._ensure_live_dataset()
        provider = getattr(live_ds, "modality_audit_inspectors", None)
        if callable(provider):
            return dict(provider())
        return {}

    def modality_audit_content_scopes(self) -> dict[str, str]:
        live_ds, _ = self._ensure_live_dataset()
        provider = getattr(live_ds, "modality_audit_content_scopes", None)
        if callable(provider):
            return dict(provider())
        return {}


def build_snapshot_view(
    *,
    dataset_id: str,
    variant: str,
    rows: Sequence[Mapping[str, Any]],
    dataset_metadata: DatasetMetadata,
    task_id: str,
    acquire_root_fn: Callable[[], Path],
    materialize_dataset_fn: Callable[[Path], Any],
    label_mapping: Mapping[str, int] | None = None,
    target_schema: Mapping[str, object] | None = None,
    sample_describe_node: DescribeNode | dict[str, object] | None = None,
    leakage_keys: Sequence[str] | None = None,
    extra_dataset_attrs: Mapping[str, Any] | None = None,
) -> DatasetView:
    """Construct an unsplit DatasetView directly from packaged Parquet rows."""
    lazy_dataset = SnapshotLazyDataset(
        rows,
        dataset_metadata=dataset_metadata,
        acquire_root_fn=acquire_root_fn,
        materialize_dataset_fn=materialize_dataset_fn,
        label_mapping=label_mapping,
        target_schema=target_schema,
        sample_describe_node=sample_describe_node,
        extra_attrs=extra_dataset_attrs,
    )
    metadata_rows = lazy_dataset.metadata_rows()
    manifest = manifest_from_rows(metadata_rows, dataset_id=dataset_id, variant=variant)
    view = DatasetView(
        lazy_dataset,
        list(range(len(lazy_dataset))),
        dataset_id=dataset_id,
        variant=variant,
        split="all",
        task_id=task_id,
        label_mapping=dict(label_mapping) if label_mapping is not None else None,
        target_schema=dict(target_schema) if target_schema is not None else None,
        dataset_metadata=dataset_metadata,
        metadata_rows=metadata_rows,
        _manifest=manifest,
        sample_describe_tree=lazy_dataset.sample_describe_tree(),
    )
    if leakage_keys is not None:
        view._leakage_keys = tuple(leakage_keys)
    return view


__all__ = [
    "FORBIDDEN_PARQUET_COLUMNS",
    "SnapshotLazyDataset",
    "acquire_public_or_require_local_root",
    "assert_no_urls_in_metadata",
    "build_snapshot_view",
    "default_release_cache_root",
    "find_forbidden_sample_parquet_columns",
    "read_packaged_parquet",
    "read_packaged_split_parquet",
    "require_gated_local_source",
    "write_packaged_parquet",
    "write_packaged_split_parquet",
]
