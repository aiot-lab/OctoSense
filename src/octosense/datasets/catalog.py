"""Builtin-first dataset catalog metadata."""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import cache
from pathlib import Path
from typing import Any, Literal, cast

import yaml

from octosense.datasets.card import (
    DatasetAccessInfo,
    DatasetCard,
    DatasetDownloadPolicy,
    DatasetLicenseInfo,
    DatasetPaperInfo,
    DatasetStoragePolicy,
    DefaultSelection,
    ModalitySpec,
    RepresentationSpec,
    SourceFile,
    VariantSpec,
    parse_card,
)
from octosense.datasets.support_manifest import (
    DEFAULT_CAPABILITY_ADAPTER_OWNER,
    DatasetCapabilityManifest,
)

DatasetBindingKind = Literal["task", "split_scheme"]


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    payload = yaml.safe_load(path.read_text(encoding="utf-8"))
    if payload is None:
        return {}
    if not isinstance(payload, dict):
        raise TypeError(f"Expected mapping payload in {path}, got {type(payload)!r}")
    return {str(key): value for key, value in payload.items()}


def _optional_file(path: Path) -> Path | None:
    return path.resolve() if path.is_file() else None


def _binding_map(directory: Path) -> dict[str, Path]:
    if not directory.is_dir():
        return {}
    return {
        path.stem: path.resolve() for path in sorted(directory.glob("*.yaml")) if path.is_file()
    }


def _read_declared_dataset_id(card_path: Path | None, *, fallback: str) -> str:
    if card_path is None:
        raise ValueError(f"Builtin dataset directory '{fallback}' is missing required card.yaml.")
    payload = _load_yaml_mapping(card_path)
    declared = payload.get("dataset_id")
    if declared in {None, ""}:
        raise ValueError(
            f"Builtin dataset directory '{fallback}' must declare non-empty dataset_id in "
            f"{card_path}."
        )
    dataset_id = str(declared)
    if dataset_id != fallback:
        raise ValueError(
            f"Builtin dataset directory '{fallback}' must declare matching dataset_id in "
            f"{card_path}; received {dataset_id!r}."
        )
    return dataset_id


@dataclass(frozen=True)
class _BuiltinBindingSet:
    """Structured paths for builtin dataset task and split sidecars."""

    task_bindings: dict[str, Path] = field(default_factory=dict)
    splits: dict[str, Path] = field(default_factory=dict)


@dataclass(frozen=True)
class _BuiltinDatasetLayout:
    """Catalog-private builtin dataset definition layout."""

    dataset_id: str
    root: Path
    card_path: Path | None = None
    sources_path: Path | None = None
    schema_path: Path | None = None
    citation_path: Path | None = None
    bindings: _BuiltinBindingSet = field(default_factory=_BuiltinBindingSet)


def _load_builtin_layout(layout_root: Path) -> _BuiltinDatasetLayout:
    root = layout_root.resolve()
    card_path = _optional_file(root / "card.yaml")
    return _BuiltinDatasetLayout(
        dataset_id=_read_declared_dataset_id(card_path, fallback=root.name),
        root=root,
        card_path=card_path,
        sources_path=_optional_file(root / "sources.yaml"),
        schema_path=_optional_file(root / "schema.yaml"),
        citation_path=_optional_file(root / "citation.bib"),
        bindings=_BuiltinBindingSet(
            task_bindings=_binding_map(root / "tasks"),
            splits=_binding_map(root / "splits"),
        ),
    )


@cache
def _load_builtin_layout_for_dataset(
    builtin_root: Path,
    dataset_id: str,
) -> _BuiltinDatasetLayout | None:
    root = builtin_root.resolve()
    candidate = (root / dataset_id).resolve()
    if candidate.parent != root or not candidate.is_dir():
        return None
    return _load_builtin_layout(candidate)


def _builtin_root() -> Path:
    return Path(__file__).resolve().parent / "builtin"


def list_dataset_ids() -> tuple[str, ...]:
    """Return all registered built-in dataset identifiers in sorted order."""
    root = _builtin_root().resolve()
    if not root.exists():
        return ()
    return tuple(
        sorted(
            candidate.name
            for candidate in root.iterdir()
            if candidate.is_dir() and not candidate.name.startswith("_")
        )
    )


@dataclass(frozen=True)
class DatasetSchema:
    """Queryable dataset schema parsed from the builtin catalog."""

    dataset_id: str
    schema_version: int
    summary: str = ""
    variant: str | None = None
    fields: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "dataset_id": self.dataset_id,
            "schema_version": self.schema_version,
            "summary": self.summary,
            "variant": self.variant,
            "fields": dict(self.fields),
        }


def _binding_paths(
    dataset_id: str,
    *,
    binding_kind: DatasetBindingKind,
) -> dict[str, Path]:
    layout = _load_builtin_layout_for_dataset(_builtin_root(), dataset_id)
    if layout is None:
        raise ValueError(
            f"Dataset '{dataset_id}' is missing builtin catalog metadata under datasets/builtin."
        )
    if binding_kind == "task":
        return dict(layout.bindings.task_bindings)
    if binding_kind == "split_scheme":
        return dict(layout.bindings.splits)
    raise ValueError(f"Unsupported dataset binding kind '{binding_kind}'.")


def get_dataset_label_metadata(dataset_id: str, filename: str) -> dict[str, Any]:
    """Read a named vocabulary or subset declaration from the dataset's metadata directory."""
    layout = _load_builtin_layout_for_dataset(_builtin_root(), dataset_id)
    if layout is None:
        raise KeyError(f"Unknown dataset_id {dataset_id!r}")
    if not isinstance(filename, str) or not filename.endswith("-label.yaml"):
        raise ValueError(f"{dataset_id} label_file must be a *-label.yaml filename: {filename!r}")
    directory = layout.root / "metadata"
    path = (directory / filename).resolve()
    if filename != Path(filename).name or path.parent != directory:
        raise ValueError(f"{dataset_id} label_file must be inside metadata/: {filename!r}")
    data = _load_yaml_mapping(path)
    if ("labels" in data) == ("label_file" in data):
        raise ValueError(f"{path} must declare either labels or a parent label_file.")
    labels = data.get("labels")
    if "labels" in data and (
        not isinstance(labels, list)
        or not labels
        or not all(isinstance(name, str) and name.strip() for name in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError(f"{path} must declare unique, non-empty string labels.")
    return data


def _declared_labels(dataset_id: str, filename: str) -> list[str]:
    metadata = get_dataset_label_metadata(dataset_id, filename)
    # A subset uses its parent vocabulary's indices, including gaps in the subset.
    if "label_file" in metadata:
        metadata = get_dataset_label_metadata(dataset_id, metadata["label_file"])
        if "labels" not in metadata:
            raise ValueError(f"{dataset_id}/{filename} must reference a file containing labels.")
    return cast(list[str], metadata["labels"])


def _binding_payload(
    dataset_id: str,
    *,
    binding_kind: DatasetBindingKind,
    binding_id: str,
    variant: str | None,
) -> dict[str, Any]:
    bindings = _binding_paths(dataset_id, binding_kind=binding_kind)
    path = bindings.get(binding_id)
    if path is not None:
        payload = _load_yaml_mapping(path)
        if binding_kind == "task":
            if variant is not None and variant not in get_dataset_card(dataset_id).variants:
                raise ValueError(f"Unknown variant {variant!r} for dataset {dataset_id!r}.")
            filename = payload.get("label_file")
            if variant is not None and "label_files" in payload:
                by_variant = payload["label_files"]
                if not isinstance(by_variant, dict):
                    raise ValueError(f"{path} label_files must map variants to filenames.")
                filename = by_variant.get(variant, filename)
                if filename is None:
                    raise ValueError(f"{path} is missing a label_file for variant {variant!r}.")
            if filename is not None:
                payload["labels"] = _declared_labels(dataset_id, filename)
        return {"binding_id": str(binding_id), **payload}

    available = ", ".join(sorted(bindings)) or "<none>"
    raise KeyError(
        f"Unknown {binding_kind} '{binding_id}' for dataset "
        f"'{dataset_id}'. Available: {available}"
    )


def _copy_catalog_value[CatalogValue](value: CatalogValue) -> CatalogValue:
    if isinstance(value, dict):
        copied_mapping = {str(key): _copy_catalog_value(item) for key, item in value.items()}
        return cast(CatalogValue, copied_mapping)
    if isinstance(value, list):
        copied_list = [_copy_catalog_value(item) for item in value]
        return cast(CatalogValue, copied_list)
    return value


def _resolve_schema_label_files(fields: dict[str, Any], dataset_id: str) -> None:
    """Expand vocabulary references in place, preserving the public schema field shapes."""
    for key, value in fields.items():
        if not isinstance(value, dict):
            continue
        if "label_file" not in value:
            _resolve_schema_label_files(value, dataset_id)
            continue
        labels = _declared_labels(dataset_id, value["label_file"])
        match value.get("format", "labels"):
            case "labels":
                fields[key] = labels
            case "id_to_name":
                # Catalog schemas expose string mapping keys, including numeric source IDs.
                start = value.get("start_index", 0)
                fields[key] = {str(i): name for i, name in enumerate(labels, start)}
            case "name_to_id":
                fields[key] = {name: i for i, name in enumerate(labels)}
            case unknown:
                raise ValueError(f"Unknown label format {unknown!r} for {dataset_id}.{key}.")


def _load_dataset_schema(
    dataset_id: str,
    *,
    layout: _BuiltinDatasetLayout | None,
) -> DatasetSchema:
    if layout is None:
        raise ValueError(
            f"Dataset '{dataset_id}' is missing builtin catalog metadata under datasets/builtin."
        )
    schema_path = layout.schema_path
    if schema_path is None:
        raise ValueError(f"Dataset '{dataset_id}' is missing builtin schema.yaml.")
    payload = _load_yaml_mapping(schema_path)
    if "fields" not in payload:
        raise ValueError(
            f"Dataset schema {schema_path} must declare top-level mapping field 'fields'."
        )
    fields_payload = payload["fields"]
    if not isinstance(fields_payload, dict):
        raise ValueError(f"Expected mapping field 'fields' in {schema_path}")
    if not fields_payload:
        raise ValueError(
            f"Dataset schema {schema_path} must declare at least one structured field."
        )
    fields = _copy_catalog_value(fields_payload)
    _resolve_schema_label_files(fields, dataset_id)
    declared_dataset_id = payload.get("dataset_id")
    if declared_dataset_id not in {None, ""} and str(declared_dataset_id) != dataset_id:
        raise ValueError(
            f"Dataset schema in {schema_path} declares dataset_id={declared_dataset_id!r}, "
            f"expected {dataset_id!r}."
        )
    schema_version = payload.get("schema_version")
    if schema_version in {None, ""}:
        raise ValueError(
            f"Dataset schema {schema_path} must declare top-level integer 'schema_version'."
        )
    if not isinstance(schema_version, (str, int, float)):
        raise ValueError(
            f"Dataset schema {schema_path} must declare integer 'schema_version', "
            f"got {schema_version!r}."
        )
    try:
        normalized_schema_version = int(schema_version)
    except (TypeError, ValueError) as exc:
        raise ValueError(
            f"Dataset schema {schema_path} must declare integer 'schema_version', "
            f"got {schema_version!r}."
        ) from exc
    variant = None if payload.get("variant") in {None, ""} else str(payload["variant"])
    summary_value = fields.get("summary", "")
    if summary_value in {None, ""}:
        summary = ""
    elif isinstance(summary_value, str):
        summary = summary_value
    else:
        raise ValueError(
            f"Dataset schema {schema_path} must declare string 'fields.summary', got "
            f"{type(summary_value)!r}."
        )
    return DatasetSchema(
        dataset_id=dataset_id,
        schema_version=normalized_schema_version,
        summary=summary,
        variant=variant,
        fields=fields,
    )


def _load_dataset_card(
    dataset_id: str,
    *,
    layout: _BuiltinDatasetLayout | None,
) -> DatasetCard:
    if layout is None:
        raise ValueError(
            f"Dataset '{dataset_id}' is missing builtin catalog metadata under datasets/builtin."
        )
    card_path = layout.card_path
    if card_path is None:
        raise ValueError(f"Dataset '{dataset_id}' is missing builtin card.yaml.")
    card_payload = _load_yaml_mapping(card_path)
    bibtex_path = layout.citation_path
    if bibtex_path is None:
        raise ValueError(f"Dataset '{dataset_id}' is missing builtin citation.bib.")
    if card_payload.get("schema_version") != 1:
        raise ValueError(
            f"Dataset '{dataset_id}' card.yaml must declare schema_version: 1 "
            f"(got {card_payload.get('schema_version')!r})."
        )
    if layout.sources_path is None:
        raise ValueError(f"Dataset '{dataset_id}' is missing builtin sources.yaml.")
    sources_payload = _load_yaml_mapping(layout.sources_path)
    card = parse_card(
        card_payload,
        citation_bibtex=bibtex_path.read_text(encoding="utf-8").strip(),
        sources_payload=sources_payload,
    )
    if card.dataset_id != dataset_id:
        raise ValueError(
            f"card dataset_id {card.dataset_id!r} does not match directory {dataset_id!r}"
        )
    if card.default.task not in layout.bindings.task_bindings:
        raise ValueError(
            f"card default.task {card.default.task!r} is missing from "
            f"tasks/ for dataset {dataset_id!r}"
        )
    return card


def _build_capability_manifests(
    dataset_id: str,
    *,
    card: DatasetCard,
    task_binding_payloads: dict[str, dict[str, Any]],
    build_owner: str,
) -> tuple[DatasetCapabilityManifest, ...]:
    declared_modalities = tuple(card.modalities)
    manifests: list[DatasetCapabilityManifest] = []
    for variant_name, variant_obj in sorted(card.variants.items()):
        reps_by_modality: dict[str, set[str]] = {}
        for stream_key in variant_obj.sources:
            parts = stream_key.split("/")
            mod_name = parts[0]
            rep_name = parts[-1]
            reps_by_modality.setdefault(mod_name, set()).add(rep_name)
        for mod_name in sorted(reps_by_modality):
            missing = tuple(m for m in declared_modalities if m != mod_name)
            for task_id, task_payload in sorted(task_binding_payloads.items()):
                allowed_variants = task_payload.get("variants")
                if allowed_variants and variant_name not in {str(v) for v in allowed_variants}:
                    continue
                allowed_modalities = task_payload.get("modalities")
                if allowed_modalities and mod_name not in {str(m) for m in allowed_modalities}:
                    continue
                allowed_reps = task_payload.get("representations")
                if allowed_reps and not (
                    reps_by_modality[mod_name] & {str(r) for r in allowed_reps}
                ):
                    continue
                manifests.append(
                    DatasetCapabilityManifest(
                        dataset_id=dataset_id,
                        declared_modalities=declared_modalities,
                        materialized_modalities=(mod_name,),
                        variant=variant_name,
                        task=task_id,
                        adapter_owner=DEFAULT_CAPABILITY_ADAPTER_OWNER,
                        build_owner=build_owner,
                        view_mode="one_view_one_modality",
                        fusion_capability="none",
                        declaration_evidence_level="sidecar_declared",
                        registration_state="unknown",
                        materialization_state="sidecar_declared",
                        fusion_evidence_state="sidecar_declared",
                        verification_state="unknown",
                        comparability_state="unknown",
                        evidence=("card:card.yaml", f"task:{task_id}"),
                        sample_limited=None,
                        implementation_extra=(),
                        missing_modality=missing,
                    )
                )
    return tuple(manifests)


def _load_dataset_capability_manifests(
    dataset_id: str,
    *,
    layout: _BuiltinDatasetLayout | None,
) -> tuple[DatasetCapabilityManifest, ...]:
    if layout is None:
        raise ValueError(
            f"Dataset '{dataset_id}' is missing builtin catalog metadata under datasets/builtin."
        )
    if layout.card_path is None:
        raise ValueError(f"Dataset '{dataset_id}' is missing builtin card.yaml.")

    card_payload = _load_yaml_mapping(layout.card_path)
    task_binding_payloads = {
        binding_id: _load_yaml_mapping(path)
        for binding_id, path in sorted(layout.bindings.task_bindings.items())
    }
    build_owner = f"octosense.datasets.builtin.{dataset_id}.build"
    if card_payload.get("schema_version") != 1:
        raise ValueError(
            f"Dataset '{dataset_id}' card.yaml must declare schema_version: 1 "
            f"(got {card_payload.get('schema_version')!r})."
        )
    sources_payload = (
        _load_yaml_mapping(layout.sources_path) if layout.sources_path is not None else None
    )
    return _build_capability_manifests(
        dataset_id,
        card=parse_card(card_payload, sources_payload=sources_payload),
        task_binding_payloads=task_binding_payloads,
        build_owner=build_owner,
    )


@cache
def _dataset_cards() -> dict[str, DatasetCard]:
    root = _builtin_root()
    return {
        dataset_id: _load_dataset_card(
            dataset_id, layout=_load_builtin_layout_for_dataset(root, dataset_id)
        )
        for dataset_id in list_dataset_ids()
    }


@cache
def _dataset_schemas() -> dict[str, DatasetSchema]:
    root = _builtin_root()
    return {
        dataset_id: _load_dataset_schema(
            dataset_id, layout=_load_builtin_layout_for_dataset(root, dataset_id)
        )
        for dataset_id in list_dataset_ids()
    }


def dataset_cards() -> dict[str, DatasetCard]:
    """Return a copy of the index of all built-in catalog cards."""
    return dict(_dataset_cards())


def dataset_schemas() -> dict[str, DatasetSchema]:
    """Return a copy of the index of all built-in sample schemas."""
    return dict(_dataset_schemas())


@cache
def _dataset_capabilities_for(dataset_id: str) -> tuple[DatasetCapabilityManifest, ...]:
    layout = _load_builtin_layout_for_dataset(_builtin_root(), dataset_id)
    return _load_dataset_capability_manifests(
        dataset_id,
        layout=layout,
    )


def reset_catalog_caches() -> None:
    """Refresh process-local builtin catalog caches after sidecar edits."""
    from octosense.datasets.core.metadata_contract import get_metadata_field_contract

    _load_builtin_layout_for_dataset.cache_clear()
    _dataset_capabilities_for.cache_clear()
    _dataset_cards.cache_clear()
    _dataset_schemas.cache_clear()
    get_metadata_field_contract.cache_clear()
    _dataset_cards()
    _dataset_schemas()


def get_dataset_card(dataset_id: str) -> DatasetCard:
    """Return the cached catalog card for ``dataset_id``; raise ``KeyError`` if unknown.

    Args:
        dataset_id (str): Registered dataset identifier.
    """
    cards = _dataset_cards()
    try:
        return cards[dataset_id]
    except KeyError as exc:
        available = ", ".join(sorted(cards))
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Available: {available}") from exc


def get_dataset_schema(dataset_id: str) -> DatasetSchema:
    """Return the cached sample schema for ``dataset_id``; raise ``KeyError`` if unknown.

    Args:
        dataset_id (str): Registered dataset identifier.
    """
    schemas = _dataset_schemas()
    try:
        return schemas[dataset_id]
    except KeyError as exc:
        available = ", ".join(sorted(schemas))
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Available: {available}") from exc


def describe_dataset_capabilities(dataset_id: str) -> tuple[DatasetCapabilityManifest, ...]:
    """Return the declared support matrix for one registered dataset.

    Args:
        dataset_id (str): Registered dataset identifier.
    """
    try:
        return _dataset_capabilities_for(dataset_id)
    except ValueError as exc:
        available = ", ".join(list_dataset_ids())
        raise KeyError(f"Unknown dataset_id '{dataset_id}'. Available: {available}") from exc


def list_dataset_capabilities() -> dict[str, tuple[DatasetCapabilityManifest, ...]]:
    """Return capability dictionaries for all registered dataset identifiers."""
    return {
        dataset_id: describe_dataset_capabilities(dataset_id)
        for dataset_id in list_dataset_ids()
    }


def list_dataset_binding_ids(
    dataset_id: str,
    *,
    binding_kind: DatasetBindingKind,
) -> tuple[str, ...]:
    """List declared sidecar ids for one builtin dataset binding family."""

    return tuple(sorted(_binding_paths(dataset_id, binding_kind=binding_kind)))


def get_dataset_binding_payload(
    dataset_id: str,
    *,
    binding_kind: DatasetBindingKind,
    binding_id: str,
    variant: str | None = None,
) -> dict[str, Any]:
    """Read a binding and resolve its shared or variant-specific packaged vocabulary."""

    candidate = str(binding_id).strip()
    if not candidate:
        raise ValueError("Dataset binding payload lookup requires a non-empty binding_id.")
    return _copy_catalog_value(
        _binding_payload(
            dataset_id,
            binding_kind=binding_kind,
            binding_id=candidate,
            variant=variant,
        )
    )


def resolve_dataset_task(
    dataset_id: str,
    task: str | None,
    *,
    variant: str | None = None,
) -> tuple[str, dict[str, Any]]:
    """Resolve a dataset task name or an unambiguous canonical task ID."""
    binding_ids = list_dataset_binding_ids(dataset_id, binding_kind="task")
    if task is not None and not isinstance(task, str):
        raise TypeError(f"Dataset task must be a string or None, got {type(task).__name__}.")
    candidate = get_dataset_card(dataset_id).default.task if task is None else task.strip()
    if candidate in binding_ids:
        return candidate, get_dataset_binding_payload(
            dataset_id, binding_kind="task", binding_id=candidate, variant=variant
        )

    matches: list[tuple[str, dict[str, Any]]] = []
    for binding_id in binding_ids:
        payload = get_dataset_binding_payload(
            dataset_id, binding_kind="task", binding_id=binding_id, variant=variant
        )
        if payload["task_id"] == candidate:
            matches.append((binding_id, payload))
    if len(matches) == 1:
        return matches[0]
    if matches:
        names = [binding_id for binding_id, _ in matches]
        raise ValueError(
            f"Task {task!r} matches multiple tasks for dataset {dataset_id!r}. "
            f"Choose one of {names!r}."
        )
    raise ValueError(
        f"Unsupported task {task!r} for dataset {dataset_id!r}. "
        f"Supported tasks: {list(binding_ids)!r}."
    )


__all__ = [
    "DatasetAccessInfo",
    "DatasetCapabilityManifest",
    "DatasetCard",
    "DatasetDownloadPolicy",
    "DatasetLicenseInfo",
    "DatasetPaperInfo",
    "DatasetSchema",
    "DatasetStoragePolicy",
    "DefaultSelection",
    "ModalitySpec",
    "RepresentationSpec",
    "SourceFile",
    "VariantSpec",
    "dataset_cards",
    "dataset_schemas",
    "describe_dataset_capabilities",
    "get_dataset_binding_payload",
    "get_dataset_card",
    "get_dataset_label_metadata",
    "get_dataset_schema",
    "list_dataset_binding_ids",
    "list_dataset_capabilities",
    "list_dataset_ids",
    "reset_catalog_caches",
    "resolve_dataset_task",
]
