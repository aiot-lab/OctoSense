"""Persist source requests and exact view selection without signals or models."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from octosense.datasets.views.dataset_view import DatasetView

from octosense.datasets.base import DatasetLoadRequest
from octosense.specs.schemas.dataset_view import DatasetViewSpec
from octosense.specs.serde.yaml_io import dump_yaml, load_yaml


def _ids(view: DatasetView) -> list[str]:
    rows = view.metadata_rows()
    if len(rows) != len(view):
        raise ValueError("Dataset view spec requires complete metadata")
    ids = []
    for row in rows:
        value = row.get("sample_id")
        if not isinstance(value, str) or not value:
            raise ValueError("Dataset view spec requires nonempty string sample IDs")
        ids.append(value)
    return ids


def _identity(view: DatasetView, ids: list[str]) -> dict[str, object]:
    metadata = view.dataset_metadata
    revision = getattr(metadata, "source_revision", None)
    if revision is None:
        revision = (getattr(metadata, "extra", {}) or {}).get("source_revision")
    return {
        "count": len(ids),
        "ordered_ids_sha256": hashlib.sha256(
            json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest(),
        "task_id": view.task_id,
        "source_revision": revision,
    }


def _load(request: DatasetLoadRequest, path: str | Path | None = None) -> DatasetView:
    from octosense.datasets import load

    kwargs = request.to_dict()
    if path is not None:
        kwargs["path"] = str(path)
    return load(**kwargs)


def _source_positions(view: DatasetView) -> tuple[list[str], dict[str, int]]:
    ids = _ids(view)
    if len(set(ids)) != len(ids):
        raise ValueError("Dataset source contains ambiguous duplicate sample IDs")
    return ids, {sample_id: position for position, sample_id in enumerate(ids)}


def save_view_spec(view: DatasetView, destination: str | Path) -> Path:
    """Save a source-backed selection; rebuild source metadata, never sample payloads.

    Full source order uses only its count and digest. Subviews record ordered IDs,
    including repetitions. Reloading checks the complete source membership before
    selecting; this is an identity check, not a hash of underlying signal bytes.
    """
    request = view.load_request
    if request is None:
        raise ValueError(
            "save_spec requires datasets.load() source "
            "provenance; in-memory views are not reconstructible"
        )
    original = _load(request)
    ids, positions = _source_positions(original)
    selected = _ids(view)
    for sample_id in selected:
        if sample_id not in positions:
            raise ValueError(f"Selected sample ID {sample_id!r} is missing from the source")
    if view.task_id != original.task_id:
        raise ValueError("Selected view task differs from its loader source")
    if _identity(view, selected)["source_revision"] != _identity(original, ids)["source_revision"]:
        raise ValueError("Selected view source revision differs from its loader source")
    # A repeated select may reference one row repeatedly, not two distinct records
    # sharing an ID. Such ambiguous views cannot be reconstructed faithfully.
    seen: dict[str, int] = {}
    for position, sample_id in enumerate(selected):
        identity = view.indices[position]
        if sample_id in seen and seen[sample_id] != identity:
            raise ValueError(f"Selected view has ambiguous duplicate sample ID {sample_id!r}")
        seen[sample_id] = identity
    selection: dict[str, object] = (
        {"mode": "all"} if selected == ids else {"mode": "sample_ids", "sample_ids": selected}
    )
    if selected == ids and view.dataset_metadata != original.dataset_metadata:
        # Selecting all positions can legitimately narrow population summaries.
        # Keep full native sources unchanged and reproduce this projection only
        # when the saved full selection actually had the derived metadata.
        selection["summarize_subset"] = True
    # A view can explicitly bind a vocabulary that includes unobserved classes.
    # Structured targets can have no categorical vocabulary at all.
    mapping = view._label_mapping
    override = mapping if mapping != original._label_mapping else None
    spec = DatasetViewSpec(
        request.to_dict(), _identity(original, ids), selection, view.split_name, override
    )
    json.dumps(spec.to_dict(), allow_nan=False)
    text = dump_yaml(spec)
    target = Path(destination).expanduser()
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=target.parent, prefix=f".{target.name}.", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(text)
        temporary.replace(target)
    finally:
        if temporary is not None:
            temporary.unlink(missing_ok=True)
    return target


def load_spec(spec_path: str | Path, *, path: str | Path | None = None) -> DatasetView:
    """Rebuild a dataset-only YAML selection, optionally relocating its data root.

    No model, training split or sample decoding is required. Source membership
    drift, missing IDs and ambiguous source IDs fail before any signal read.
    """
    spec = load_yaml(Path(spec_path))
    if not isinstance(spec, DatasetViewSpec):
        raise ValueError("datasets.load_spec requires a dataset view spec, not a pipeline spec")
    request = DatasetLoadRequest.from_dict(spec.request)
    selection = spec.selection
    mode = selection.get("mode")
    explicit_ids: list[str] = []
    if mode == "all":
        if (
            set(selection) - {"mode", "summarize_subset"}
            or type(selection.get("summarize_subset", False)) is not bool
        ):
            raise ValueError("Unexpected full-view selection fields")
    elif mode == "sample_ids":
        raw_ids = selection.get("sample_ids")
        if set(selection) != {"mode", "sample_ids"} or not isinstance(raw_ids, list):
            raise ValueError("Explicit selection requires a sample_ids list")
        for value in raw_ids:
            if not isinstance(value, str) or not value:
                raise ValueError("Explicit selection requires nonempty string sample IDs")
            explicit_ids.append(value)
    else:
        raise ValueError("Unknown dataset view selection mode")
    source = _load(request, path)
    ids, positions = _source_positions(source)
    expected = {key: value for key, value in spec.source.items() if value is not None}
    actual = {key: value for key, value in _identity(source, ids).items() if value is not None}
    if expected != actual:
        raise ValueError(
            "Dataset source identity or ordered membership differs from the saved spec"
        )
    selected = ids if mode == "all" else explicit_ids
    try:
        ordered_positions = [positions[sample_id] for sample_id in selected]
    except KeyError as exc:
        raise ValueError(f"Saved selection references missing sample ID {exc.args[0]!r}") from exc
    restored = (
        source
        if mode == "all" and not selection.get("summarize_subset")
        else source.select(ordered_positions)
    )
    if spec.label_mapping is not None:
        restored = restored.with_label_mapping(spec.label_mapping)
    restored.split_name = spec.split
    return restored
