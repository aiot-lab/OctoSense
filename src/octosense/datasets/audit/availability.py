"""Audit explicitly supplied sample files against modality validator contracts.

Availability means that a validator accepted a file. It does not establish
calibration, synchronization, catalog completeness, or publication coverage.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

AvailabilityState = Literal["available", "missing", "invalid", "not_inspected", "error"]
_STATES = ("available", "missing", "invalid", "not_inspected", "error")


@dataclass(frozen=True)
class InspectionResult:
    """A validator verdict with a nonempty human-readable reason.

    Args:
        state: One of available, missing, invalid, not_inspected, or error.
        reason: What was checked or why a verdict could not be established.
    """

    state: AvailabilityState
    reason: str

    def __post_init__(self) -> None:
        if self.state not in _STATES:
            raise ValueError(f"Unknown availability state: {self.state!r}")
        if not isinstance(self.reason, str) or not self.reason.strip():
            raise ValueError("Inspection reason must be a nonempty string")


@dataclass(frozen=True)
class InspectorSpec:
    """Bind a validator to an explicit, versioned contract identity.

    Args:
        check: Function accepting a Path and returning an InspectionResult.
        contract_id: Nonempty stable identifier for the validation contract.
        version: Nonempty version label, changed when validation semantics change.

    These labels are caller declarations, not source hashes or implementation
    verification. Preserve the implementation separately when reproducing audits.

    Raises:
        TypeError: The check is not callable.
        ValueError: A contract identity or version is blank or not a string.
    """

    check: Callable[[Path], InspectionResult]
    contract_id: str
    version: str

    def __post_init__(self) -> None:
        if not callable(self.check):
            raise TypeError("Inspector check must be callable")
        for value in (self.contract_id, self.version):
            if not isinstance(value, str) or not value.strip():
                raise ValueError("Inspector contract_id and version must be nonempty strings")


@dataclass(frozen=True)
class _InspectorIdentity:
    """Detached identity snapshot without retaining executable callbacks."""

    modality: str
    contract_id: str | None
    version: str | None


@dataclass(frozen=True)
class AvailabilityRecord:
    """One sample/modality verdict; path is a snapshot of the supplied path."""

    sample_id: str
    modality: str
    path: str | None
    state: AvailabilityState
    reason: str


@dataclass(frozen=True)
class ModalityCoverage:
    """Counts for one modality with explicit population and inspection scopes.

    ``validated`` counts completed available/invalid validator verdicts only.
    ``inspected`` includes missing files and failed inspection attempts.
    Missing files, incomplete inspections, and runtime failures remain separate.
    """

    modality: str
    all: int
    inspected: int
    validated: int
    available: int
    missing: int
    invalid: int
    not_inspected: int
    error: int

    def to_dict(self) -> dict[str, object]:
        """Return independent JSON-safe counts and ratios; zero denominators yield None."""
        return {
            "modality": self.modality,
            "denominators": {
                "all": self.all,
                "inspected": self.inspected,
                "validated": self.validated,
                "available": self.available,
            },
            "counts": {state: getattr(self, state) for state in _STATES},
            "available_fraction_all": self.available / self.all if self.all else None,
            "available_fraction_validated": (
                self.available / self.validated if self.validated else None
            ),
        }


@dataclass(frozen=True)
class ExcludedSample:
    """An excluded identity and the required modality verdicts preventing eligibility."""

    sample_id: str
    blockers: tuple[AvailabilityRecord, ...]


@dataclass(frozen=True)
class AvailabilityReport:
    """Immutable audit snapshot, ordered by sample identity and modality name.

    Eligibility requires every requested required modality to be available.
    An empty population has no eligible identities and no defined coverage ratio.
    """

    modalities: tuple[str, ...]
    required_modalities: tuple[str, ...]
    records: tuple[AvailabilityRecord, ...]
    coverage: tuple[ModalityCoverage, ...]
    eligible_sample_ids: tuple[str, ...]
    excluded_samples: tuple[ExcludedSample, ...]
    inspectors: tuple[_InspectorIdentity, ...]

    def to_dict(self) -> dict[str, object]:
        """Return a fresh JSON-safe snapshot without borrowed mutable containers."""

        def record_dict(record: AvailabilityRecord) -> dict[str, object]:
            return {
                "sample_id": record.sample_id,
                "modality": record.modality,
                "path": record.path,
                "state": record.state,
                "reason": record.reason,
            }

        return {
            "modalities": list(self.modalities),
            "required_modalities": list(self.required_modalities),
            "inspectors": {
                item.modality: (
                    {"contract_id": item.contract_id, "version": item.version}
                    if item.contract_id is not None
                    else None
                )
                for item in self.inspectors
            },
            "records": [record_dict(record) for record in self.records],
            "coverage": {item.modality: item.to_dict() for item in self.coverage},
            "eligible_sample_ids": list(self.eligible_sample_ids),
            "excluded_samples": [
                {
                    "sample_id": item.sample_id,
                    "blockers": [record_dict(record) for record in item.blockers],
                }
                for item in self.excluded_samples
            ],
        }


def inspect_npy(path: Path) -> InspectionResult:
    """Inspect a nonempty finite numeric NumPy array without loading pickle payloads.

    Args:
        path: Explicit path to a single ``.npy`` file. Complex arrays are accepted.

    Returns:
        InspectionResult: Available when the array meets the numeric contract;
        invalid for malformed files, empty arrays, nonnumeric values, or NaN/Inf;
        missing for absent files and error for other filesystem failures.
        This contract does not test physical units or sensor calibration.

    Examples:
        >>> import tempfile
        >>> from pathlib import Path
        >>> import numpy as np
        >>> from octosense.datasets.audit import inspect_npy
        >>> with tempfile.TemporaryDirectory() as directory:
        ...     path = Path(directory) / "sample.npy"
        ...     np.save(path, np.ones((4, 3), dtype=np.float32))
        ...     print(inspect_npy(path).state)
        available
    """
    path = Path(path)
    try:
        # Open first so permission and missing-file errors are not called invalid.
        with path.open("rb") as stream:
            if path.suffix.lower() != ".npy":
                return InspectionResult("invalid", "Expected a .npy file")
            array = np.load(stream, allow_pickle=False)
            if not isinstance(array, np.ndarray):
                if hasattr(array, "close"):
                    array.close()
                return InspectionResult("invalid", "Expected a single NumPy array")
            if array.size == 0:
                return InspectionResult("invalid", "Array is empty")
            if array.dtype.kind not in "iufc":
                return InspectionResult("invalid", "Array must have a numeric dtype")
            if not np.isfinite(array).all():
                return InspectionResult("invalid", "Array contains nonfinite values")
    except FileNotFoundError:
        return InspectionResult("missing", "File does not exist")
    except (OSError, MemoryError) as exc:
        return InspectionResult("error", f"Inspection failed: {type(exc).__name__}: {exc}")
    except (ValueError, EOFError, TypeError) as exc:
        return InspectionResult("invalid", f"Invalid NumPy array: {type(exc).__name__}: {exc}")
    return InspectionResult("available", "Nonempty finite numeric NumPy array")


def _names(values: Sequence[str], label: str) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)) or not isinstance(values, Sequence):
        raise TypeError(f"{label} must be a sequence of names")
    names = tuple(values)
    if not names or any(not isinstance(name, str) or not name.strip() for name in names):
        raise ValueError(f"{label} must contain nonempty string names")
    if len(set(names)) != len(names):
        raise ValueError(f"{label} must not contain duplicate names")
    return tuple(sorted(names))


def audit_modalities(
    samples: Mapping[str, Mapping[str, Path | str | None]],
    *,
    modalities: Sequence[str],
    inspectors: Mapping[str, InspectorSpec | Callable[[Path], InspectionResult]] | None = None,
    required_modalities: Sequence[str] | None = None,
) -> AvailabilityReport:
    """Audit explicit sample paths and identify samples satisfying required modalities.

    Args:
        samples: Mapping of nonempty sample IDs to modality/path mappings.
            Omitted paths and None mean not inspected, not missing.
        modalities: Unique nonempty modality names to audit.
        inspectors: Optional versioned validators keyed by audited modality.
            Use inspect_npy directly for the built-in contract
            ``octosense.npy.finite_numeric`` version ``1``, or an InspectorSpec
            for custom checks. Other bare callables are rejected. Existing files
            without validators remain not inspected. Validators receive Paths;
            unexpected validator exceptions are recorded as errors. Reports retain
            contract labels, which are declarations rather than source hashes.
        required_modalities: Nonempty subset required for eligibility. Defaults
            to all audited modalities. Additional sample modality keys are allowed
            but are not audited or included in the returned population counts.

    Returns:
        AvailabilityReport: Sorted immutable verdicts, coverage denominators,
        eligible identities, and excluded identities with blocking reasons.
        No paths are discovered, downloaded, or materialized through datasets.

    Raises:
        TypeError: An input mapping, name sequence, path, or validator is invalid.
        ValueError: Names are empty/duplicated or required/validator names are
            outside the audited modalities.

    Examples:
        >>> from octosense.datasets.audit import audit_modalities, inspect_npy
        >>> report = audit_modalities(
        ...     {"sample-1": {"csi": None}}, modalities=["csi"],
        ...     inspectors={"csi": inspect_npy},
        ... )
        >>> report.eligible_sample_ids
        ()
    """
    names = _names(modalities, "modalities")
    required = (
        names if required_modalities is None else _names(required_modalities, "required_modalities")
    )
    if not set(required).issubset(names):
        raise ValueError("required_modalities must be a subset of modalities")
    if not isinstance(samples, Mapping):
        raise TypeError("samples must be a mapping")
    if inspectors is not None and not isinstance(inspectors, Mapping):
        raise TypeError("inspectors must be a mapping")
    declared_inspectors = dict(inspectors) if inspectors is not None else {}
    validators: dict[str, InspectorSpec] = {}
    if not set(declared_inspectors).issubset(names):
        raise ValueError("Inspector names must be audited modalities")
    for modality, declared in declared_inspectors.items():
        if declared is inspect_npy:
            validators[modality] = InspectorSpec(inspect_npy, "octosense.npy.finite_numeric", "1")
        elif isinstance(declared, InspectorSpec):
            validators[modality] = declared
        else:
            raise TypeError("Custom inspectors require InspectorSpec with contract_id and version")
    identities = tuple(
        _InspectorIdentity(
            name,
            validators[name].contract_id if name in validators else None,
            validators[name].version if name in validators else None,
        )
        for name in names
    )
    sample_ids = tuple(samples)
    if any(not isinstance(name, str) or not name.strip() for name in sample_ids):
        raise ValueError("Sample IDs must be nonempty strings")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Sample IDs must be unique")
    # Validate and snapshot all input paths before invoking any validators.
    snapshots = []
    for sample_id in sorted(sample_ids):
        paths = samples[sample_id]
        if not isinstance(paths, Mapping):
            raise TypeError("Each sample must map modality names to paths")
        if any(not isinstance(key, str) or not key.strip() for key in paths):
            raise ValueError("Sample modality names must be nonempty strings")
        for modality in names:
            value = paths.get(modality)
            if value is not None and not isinstance(value, (Path, str)):
                raise TypeError("Sample paths must be Path, str, or None")
            if isinstance(value, str) and not value.strip():
                raise ValueError("Sample paths must not be empty strings")
            snapshots.append((sample_id, modality, Path(value) if value is not None else None))
    records = []
    for sample_id, modality, path in snapshots:
        if path is None:
            verdict = InspectionResult("not_inspected", "No path supplied")
        else:
            try:
                path.stat()
            except FileNotFoundError:
                verdict = InspectionResult("missing", "File does not exist")
            except OSError as exc:
                verdict = InspectionResult(
                    "error", f"File access failed: {type(exc).__name__}: {exc}"
                )
            else:
                validator = validators.get(modality)
                if validator is None:
                    verdict = InspectionResult("not_inspected", "No validator supplied")
                else:
                    try:
                        verdict = validator.check(path)
                        if not isinstance(verdict, InspectionResult):
                            raise TypeError("Validator must return InspectionResult")
                    except Exception as exc:
                        verdict = InspectionResult(
                            "error", f"Inspection failed: {type(exc).__name__}: {exc}"
                        )
        records.append(
            AvailabilityRecord(
                sample_id,
                modality,
                str(path) if path is not None else None,
                verdict.state,
                verdict.reason,
            )
        )
    counts_by_modality = {name: dict.fromkeys(_STATES, 0) for name in names}
    blockers_by_sample: dict[str, list[AvailabilityRecord]] = {name: [] for name in sample_ids}
    required_set = set(required)
    for record in records:
        counts_by_modality[record.modality][record.state] += 1
        if record.modality in required_set and record.state != "available":
            blockers_by_sample[record.sample_id].append(record)
    coverage = []
    for modality in names:
        counts = counts_by_modality[modality]
        coverage.append(
            ModalityCoverage(
                modality=modality,
                all=len(sample_ids),
                inspected=len(sample_ids) - counts["not_inspected"],
                validated=counts["available"] + counts["invalid"],
                **counts,
            )
        )
    eligible, excluded = [], []
    for sample_id in sorted(sample_ids):
        blockers = tuple(blockers_by_sample[sample_id])
        if blockers:
            excluded.append(ExcludedSample(sample_id, blockers))
        else:
            eligible.append(sample_id)
    return AvailabilityReport(
        names,
        required,
        tuple(records),
        tuple(coverage),
        tuple(eligible),
        tuple(excluded),
        identities,
    )
