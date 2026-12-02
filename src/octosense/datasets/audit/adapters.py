"""Resolve adapter-owned file evidence without decoding dataset samples."""

from __future__ import annotations

from bisect import bisect_right
from collections.abc import Sequence, Sized
from pathlib import Path

from torch.utils.data import ConcatDataset, Subset

from octosense.datasets.audit.availability import (
    AvailabilityReport,
    InspectorSpec,
    audit_modalities,
)

type _RowCache = dict[int, Sequence[dict[str, object]]]
type _AuditPaths = dict[str, dict[str, str | Path | None]]


def _leaf(dataset: object, index: int) -> tuple[object, int]:
    from octosense.datasets.views.dataset_view import DatasetView

    if isinstance(dataset, (DatasetView, Subset)):
        return _leaf(dataset.dataset, int(dataset.indices[index]))
    if isinstance(dataset, ConcatDataset):
        index = index + len(dataset) if index < 0 else index
        if not 0 <= index < len(dataset):
            raise IndexError("ConcatDataset audit index out of range")
        child = bisect_right(dataset.cumulative_sizes, index)
        offset = dataset.cumulative_sizes[child - 1] if child else 0
        return _leaf(dataset.datasets[child], index - offset)
    wrapped = getattr(dataset, "dataset", None)
    if wrapped is not None and wrapped is not dataset:
        if not getattr(dataset, "_octosense_audit_identity_mapping", False):
            raise ValueError("Unsupported dataset wrapper: no positional identity contract")
        return _leaf(wrapped, index)
    return dataset, index


def _row(dataset: object, index: int, cache: _RowCache) -> dict[str, object]:
    provider = getattr(dataset, "metadata_rows", None)
    if callable(provider):
        if id(dataset) not in cache:
            cache[id(dataset)] = provider()
        return cache[id(dataset)][index]
    if isinstance(dataset, Subset):
        return _row(dataset.dataset, int(dataset.indices[index]), cache)
    if isinstance(dataset, ConcatDataset):
        index = index + len(dataset) if index < 0 else index
        if not 0 <= index < len(dataset):
            raise IndexError("ConcatDataset audit index out of range")
        child = bisect_right(dataset.cumulative_sizes, index)
        offset = dataset.cumulative_sizes[child - 1] if child else 0
        return _row(dataset.datasets[child], index - offset, cache)
    wrapped = getattr(dataset, "dataset", None)
    if wrapped is not None and wrapped is not dataset:
        if not getattr(dataset, "_octosense_audit_identity_mapping", False):
            raise ValueError("Unsupported dataset wrapper: no positional identity contract")
        return _row(wrapped, index, cache)
    raise ValueError("Dataset audit requires explicit sample metadata identities")


def _verify_identity(source: object, position: int, identity: str, cache: _RowCache) -> None:
    provider = getattr(source, "metadata_rows", None)
    if callable(provider):
        actual = _row(source, position, cache).get("sample_id")
    else:
        getter = getattr(source, "get_sample_id", None)
        if not callable(getter):
            return
        actual = getter(position)
    if actual != identity:
        raise ValueError("Selected sample identity does not match its adapter backing position")


def resolve_dataset_audit_inputs(
    dataset: Sized, *, indices: Sequence[int] | None = None, modalities: Sequence[str] | None = None
) -> tuple[_AuditPaths, dict[str, InspectorSpec]]:
    """Resolve selected identities, paths, and versioned adapter inspectors.

    Args:
        dataset: Dataset view or supported positional wrapper.
        indices: Positions in this dataset, or all positions when omitted.
        modalities: Explicit modalities, or those declared by adapter inspectors.

    Returns:
        tuple: Sample path mapping and inspector mapping accepted by audit_modalities.

    Raises:
        ValueError: Identities are missing or repeated, modalities cannot be
            determined, or concatenated adapters declare conflicting contracts.
    """
    positions = list(range(len(dataset))) if indices is None else list(indices)
    cache: _RowCache = {}
    samples: _AuditPaths = {}
    inspectors: dict[str, InspectorSpec] = {}
    if not positions:
        pending: list[object] = [dataset]
        while pending:
            source = pending.pop()
            provider = getattr(source, "modality_audit_inspectors", None)
            if callable(provider):
                inspectors.update(provider())
            elif isinstance(source, ConcatDataset):
                pending.extend(source.datasets)
            else:
                wrapped = getattr(source, "dataset", None)
                if wrapped is not None and wrapped is not source:
                    from octosense.datasets.views.dataset_view import DatasetView

                    if not isinstance(source, (DatasetView, Subset)) and not getattr(
                        source, "_octosense_audit_identity_mapping", False
                    ):
                        raise ValueError(
                            "Unsupported dataset wrapper: no positional identity contract"
                        )
                    pending.append(wrapped)
    for index in positions:
        if not isinstance(index, int) or not 0 <= index < len(dataset):
            raise ValueError("Audit positions must be valid nonnegative integers")
        row = _row(dataset, index, cache)
        sample_id = row.get("sample_id")
        if not isinstance(sample_id, str) or not sample_id.strip() or sample_id in samples:
            raise ValueError("Dataset audit requires unique nonempty sample_id values")
        source, position = _leaf(dataset, index)
        _verify_identity(source, position, sample_id, cache)
        provider = getattr(source, "modality_audit_paths", None)
        samples[sample_id] = dict(provider(position)) if callable(provider) else {}
        contracts = getattr(source, "modality_audit_inspectors", None)
        for name, inspector in (contracts() if callable(contracts) else {}).items():
            if not isinstance(inspector, InspectorSpec):
                raise TypeError("Adapter inspectors must be InspectorSpec objects")
            previous = inspectors.get(name)
            if previous is not None and previous != inspector:
                raise ValueError(f"Conflicting adapter inspection contracts for {name}")
            inspectors[name] = inspector
    names = tuple(modalities) if modalities is not None else tuple(inspectors)
    if not names:
        metadata = getattr(dataset, "dataset_metadata", None)
        names = tuple(getattr(metadata, "modalities", ()) or ())
    if not names:
        raise ValueError("Declare modalities when the adapter provides no audit contract")
    samples = {
        identity: {name: paths.get(name) for name in names} for identity, paths in samples.items()
    }
    return samples, {name: inspector for name, inspector in inspectors.items() if name in names}


def audit_dataset_modalities(
    dataset: Sized,
    *,
    indices: Sequence[int] | None = None,
    modalities: Sequence[str] | None = None,
    required_modalities: Sequence[str] | None = None,
) -> AvailabilityReport:
    """Audit adapter-provided paths for a selected dataset population.

    Args:
        dataset: Dataset view or positional wrapper to inspect.
        indices: Selected positions, or all positions by default.
        modalities: Modalities to inspect; defaults to adapter declarations.
        required_modalities: Nonempty subset required for sample eligibility.

    Returns:
        AvailabilityReport: File verdicts and exclusions without dataset decoding.

    Raises:
        ValueError: Sample identities or modality declarations are ambiguous.
    """
    samples, inspectors = resolve_dataset_audit_inputs(
        dataset, indices=indices, modalities=modalities
    )
    names = tuple(modalities) if modalities is not None else tuple(inspectors)
    if not names and samples:
        names = tuple(next(iter(samples.values())))
    if not names:
        names = tuple(getattr(getattr(dataset, "dataset_metadata", None), "modalities", ()) or ())
    return audit_modalities(
        samples, modalities=names, inspectors=inspectors, required_modalities=required_modalities
    )


def resolve_dataset_content_scopes(
    dataset: Sized, *, indices: Sequence[int] | None = None
) -> dict[str, dict[str, str]]:
    """Return adapter-declared content scopes per selected sample and modality."""
    result = {}
    cache: _RowCache = {}
    positions = range(len(dataset)) if indices is None else indices
    for index in positions:
        identity = _row(dataset, index, cache).get("sample_id")
        if not isinstance(identity, str) or not identity.strip() or identity in result:
            raise ValueError("Content scopes require unique explicit sample identities")
        leaf, position = _leaf(dataset, index)
        _verify_identity(leaf, position, identity, cache)
        provider = getattr(leaf, "modality_audit_content_scopes", None)
        result[identity] = dict(provider()) if callable(provider) else {}
    return result
