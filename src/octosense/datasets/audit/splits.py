"""Portable split identities and metadata-only cross-split leakage audits."""

from __future__ import annotations

import hashlib
import heapq
import json
import math
import re
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass
from itertools import combinations
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from octosense.datasets.views.dataset_view import DatasetView

_SCHEMA_VERSION = 1


def _json_value(value: object, location: str = "payload") -> None:
    """Reject coercions, nonfinite numbers, and objects outside the JSON model."""
    if value is None or type(value) in (str, bool, int):
        return
    if type(value) is float:
        if math.isfinite(value):
            return
        raise ValueError(f"{location} contains a nonfinite number")
    if isinstance(value, dict):
        for key, item in value.items():
            if not isinstance(key, str):
                raise TypeError(f"{location} must have string keys")
            _json_value(item, f"{location}.{key}")
        return
    if isinstance(value, list):
        for index, item in enumerate(value):
            _json_value(item, f"{location}[{index}]")
        return
    raise TypeError(f"{location} contains a non-JSON value: {type(value).__name__}")


def _canonical(value: object) -> str:
    _json_value(value)
    return json.dumps(
        value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False
    )


def _nonempty(value: object, name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{name} must be a nonempty string")
    return value


def _payload(payload: Mapping[str, Any]) -> dict[str, Any]:
    required = {"schema_version", "dataset_id", "data_version", "protocol", "splits"}
    if set(payload) != required:
        raise ValueError(f"Manifest fields must be exactly {sorted(required)}")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != _SCHEMA_VERSION:
        raise ValueError(
            f"Unsupported split manifest schema_version: {payload['schema_version']!r}"
        )
    _nonempty(payload["dataset_id"], "dataset_id")
    _nonempty(payload["data_version"], "data_version")
    if not isinstance(payload["protocol"], dict):
        raise TypeError("protocol must be a JSON object")
    splits = payload["splits"]
    if not isinstance(splits, dict) or not splits:
        raise ValueError("splits must be a nonempty object")
    normalized: dict[str, list[dict[str, Any]]] = {}
    for role, rows in splits.items():
        _nonempty(role, "split role")
        if not isinstance(rows, list):
            raise TypeError(f"Split {role!r} must contain a list of records")
        seen = set()
        for row in rows:
            if not isinstance(row, dict):
                raise TypeError(f"Split {role!r} records must be JSON objects")
            sample_id = _nonempty(row.get("sample_id"), f"{role}.sample_id")
            if sample_id in seen:
                raise ValueError(f"Duplicate sample_id {sample_id!r} within split {role!r}")
            seen.add(sample_id)
        normalized[role] = sorted(rows, key=lambda row: row["sample_id"])
    result = dict(payload, splits=normalized)
    # Round-trip also detaches every nested user value from the stored manifest.
    return dict(json.loads(_canonical(result)))


class SplitManifest:
    """Store exact split records, declared protocol, and a canonical SHA-256 digest.

    Build manifests with :func:`build_split_manifest`. The digest covers the
    schema, data revision, protocol, split roles, and every stored record field.
    It is not proof that declared metadata matches raw measurements.

    Args:
        payload (Mapping[str, Any]): Schema-versioned JSON contents without the
            digest field. Use :meth:`from_dict` to verify a serialized document.

    Raises:
        ValueError: The schema, identifiers, or numeric values are invalid.
        TypeError: Contents cannot be represented faithfully as JSON.
    """

    def __init__(self, payload: Mapping[str, Any]) -> None:
        """Validate and snapshot manifest contents as canonical JSON.

        The payload excludes the digest field. Use :meth:`from_dict` when
        restoring a serialized document whose digest must also be checked.
        Later changes to the input mapping do not affect this manifest.
        """
        self._canonical_json = _canonical(_payload(payload))

    @property
    def digest(self) -> str:
        """SHA-256 of canonical manifest contents, excluding the digest itself."""
        return hashlib.sha256(self._canonical_json.encode("utf-8")).hexdigest()

    @property
    def dataset_id(self) -> str:
        """Dataset identity declared by the experiment."""
        return _nonempty(json.loads(self._canonical_json)["dataset_id"], "dataset_id")

    @property
    def data_version(self) -> str:
        """Data revision declared by the experiment."""
        return _nonempty(json.loads(self._canonical_json)["data_version"], "data_version")

    def to_dict(self) -> dict[str, Any]:
        """Return a detached JSON document including its verified-content digest.

        Returns:
            dict[str, Any]: Schema, dataset identity, revision, protocol, split
            records, and SHA-256 digest. Changing this copy does not change the manifest.
        """
        return dict(json.loads(self._canonical_json), digest=self.digest)

    def save(self, path: str | Path) -> None:
        """Write canonical UTF-8 JSON to a file, replacing existing contents.

        Args:
            path (str or Path): Destination file. Its parent directory must exist.

        Raises:
            OSError: The destination cannot be written.
        """
        Path(path).write_text(_canonical(self.to_dict()) + "\n", encoding="utf-8")

    @classmethod
    def from_dict(
        cls, document: Mapping[str, Any], *, expected_data_version: str | None = None
    ) -> SplitManifest:
        """Verify a serialized manifest and reconstruct its canonical contents.

        Args:
            document (Mapping[str, Any]): Complete document including ``digest``.
                Unknown envelope fields are rejected; record fields are preserved.
            expected_data_version (str, optional): Required exact data revision.
                ``None`` accepts the revision declared by the document.

        Returns:
            SplitManifest: Detached, verified manifest.

        Raises:
            ValueError: Schema, identifiers, digest, or expected revision differ,
                or a numeric value is nonfinite.
            TypeError: A value is outside the JSON data model.
        """
        payload = dict(document)
        digest = payload.pop("digest", None)
        manifest = cls(payload)
        if not isinstance(digest, str) or digest != manifest.digest:
            raise ValueError("Split manifest digest mismatch")
        if expected_data_version is not None and manifest.data_version != expected_data_version:
            raise ValueError("Split manifest data_version does not match expected_data_version")
        return manifest

    @classmethod
    def load(cls, path: str | Path, *, expected_data_version: str | None = None) -> SplitManifest:
        """Read and verify a manifest from UTF-8 JSON.

        Args:
            path (str or Path): Manifest file written by
                :meth:`~octosense.datasets.SplitManifest.save`.
            expected_data_version (str, optional): Required exact data revision.
                ``None`` accepts the declared revision after digest verification.

        Returns:
            SplitManifest: Canonical contents with a verified digest.

        Raises:
            OSError: The file cannot be read.
            ValueError: JSON, schema, digest, revision, or identifiers are invalid.
                Duplicate object keys and nonfinite numbers are rejected.
            TypeError: The document does not satisfy the JSON object contract.
        """

        def unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
            result: dict[str, Any] = {}
            for key, value in pairs:
                if key in result:
                    raise ValueError(f"Duplicate JSON key: {key!r}")
                result[key] = value
            return result

        document = json.loads(
            Path(path).read_text(encoding="utf-8"), object_pairs_hook=unique_object
        )
        if not isinstance(document, dict):
            raise ValueError("Split manifest document must be an object")
        return cls.from_dict(document, expected_data_version=expected_data_version)


def build_split_manifest(
    splits: Mapping[str, DatasetView | Sequence[Mapping[str, Any]]],
    *,
    dataset_id: str,
    data_version: str,
    protocol: Mapping[str, Any],
    fields: Sequence[str] | None = None,
) -> SplitManifest:
    """Capture exact split membership using metadata only.

    Args:
        splits: Effective split roles mapped to views or metadata records. View
            ``metadata_rows()`` is used without decoding any sample payload.
        dataset_id: Stable dataset identity.
        data_version: Explicit revision of the input data.
        protocol: JSON declarations such as generalization target and preprocessing.
        fields: Record fields to retain. ``None`` retains every field. ``sample_id``
            is always retained; absent optional fields remain absent for auditing.

    Returns:
        SplitManifest: Order-independent manifest with unique IDs within each split.
            Repeated IDs across splits are retained as auditable evidence.

    Raises:
        ValueError: Roles or IDs are empty, IDs repeat within a split, or numeric
            metadata is nonfinite.
        TypeError: Metadata or protocol contains values outside the JSON model.

    Example:
        >>> from octosense.datasets.audit import build_split_manifest
        >>> manifest = build_split_manifest(
        ...     {"train": [{"sample_id": "a"}], "test": [{"sample_id": "b"}]},
        ...     dataset_id="example", data_version="v1", protocol={"task": "classification"},
        ... )
        >>> len(manifest.digest)
        64
    """
    selected = None
    if fields is not None:
        if isinstance(fields, str):
            raise TypeError("fields must be a sequence of field names, not a string")
        selected = {_nonempty(field, "field") for field in fields} | {"sample_id"}
    records = {}
    for role, source in splits.items():
        provider = getattr(source, "metadata_rows", None)
        if callable(provider):
            rows = provider()
        elif isinstance(source, Sequence):
            rows = source
        else:
            raise TypeError("Split manifest requires a view or a sequence of metadata rows")
        records[role] = [
            dict(row)
            if selected is None
            else {key: value for key, value in row.items() if key in selected}
            for row in rows
        ]
    return SplitManifest(
        {
            "schema_version": _SCHEMA_VERSION,
            "dataset_id": dataset_id,
            "data_version": data_version,
            "protocol": dict(protocol),
            "splits": records,
        }
    )


def file_sha256(path: str | Path) -> str:
    """Stream any file's bytes to SHA-256; filenames are not hashed.

    This function does not establish whether the file is a complete sample or a
    source recording. Declare that scope separately when using an audit API.

    Args:
        path (str or Path): File to read in bounded binary chunks.

    Returns:
        str: Lowercase 64-character SHA-256 hexadecimal digest of the file bytes.

    Raises:
        OSError: The file cannot be opened or read.
    """
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


@dataclass(frozen=True, kw_only=True)
class WindowSpec:
    """Declare half-open interval coordinates and the minimum allowed gap.

    Args:
        unit: Common coordinate unit, for example ``samples`` or ``seconds``.
        recording_field: Field identifying the common source recording.
        start_field: Inclusive interval start.
        stop_field: Exclusive interval stop.
        unit_field: Optional per-record unit evidence. Missing values are incomplete;
            values differing from ``unit`` are rejected. If omitted, ``unit`` is
            the caller's explicit declaration for all interval coordinates.
        min_gap: Minimum separation in ``unit``. Touching intervals pass at zero.
        recording_hash_scope (str, optional): Set to ``source_recording_bytes``
            when ``recording_field`` holds whole-recording SHA-256 digests. Such
            values must be lowercase 64-character hexadecimal strings. ``None``
            treats the recording field as an ordinary scalar identity.

    Raises:
        ValueError: A field name or unit is empty, the gap is negative or nonfinite,
            or a hash scope other than ``source_recording_bytes`` is supplied.
    """

    unit: str
    recording_field: str = "recording_id"
    start_field: str = "window_start"
    stop_field: str = "window_stop"
    unit_field: str | None = None
    min_gap: float = 0.0
    recording_hash_scope: str | None = None

    def __post_init__(self) -> None:
        for name in ("unit", "recording_field", "start_field", "stop_field"):
            _nonempty(getattr(self, name), name)
        if self.recording_hash_scope not in (None, "source_recording_bytes"):
            raise ValueError("recording_hash_scope must be 'source_recording_bytes' or None")
        if self.unit_field is not None:
            _nonempty(self.unit_field, "unit_field")
        if (
            type(self.min_gap) not in (int, float)
            or not math.isfinite(self.min_gap)
            or self.min_gap < 0
        ):
            raise ValueError("min_gap must be a finite nonnegative number")


@dataclass(frozen=True)
class SplitAuditReport:
    """Report findings and evidence coverage for requested checks only.

    ``incomplete`` takes priority over ``issues_found`` when evidence is missing.
    ``checked_no_findings`` applies only to the explicitly requested checks.
    Coverage ``comparisons`` counts eligible cross-split pairs, including those
    ruled out by indexes without pairwise iteration. Configuration records the
    requested checks and interval convention even when no findings are emitted.

    Args:
        manifest_digest (str): SHA-256 identifying the manifest audited.
        findings (tuple[dict, ...]): Cross-split findings with sample IDs and evidence.
        coverage (dict): Checked and missing record counts for each requested check.
        configuration (dict): Check fields, hash scope, and interval convention.
    """

    manifest_digest: str
    findings: tuple[dict[str, Any], ...]
    coverage: dict[str, dict[str, Any]]
    configuration: dict[str, Any]

    @property
    def status(self) -> str:
        """Summarize coverage without treating unexamined evidence as clean."""
        if not self.coverage or all(
            row["status"] == "not_checked" for row in self.coverage.values()
        ):
            return "not_checked"
        if any(row["status"] != "complete" for row in self.coverage.values()):
            return "incomplete"
        return "issues_found" if self.findings else "checked_no_findings"

    def to_dict(self) -> dict[str, Any]:
        """Return a detached snapshot of the audit result.

        Returns:
            dict[str, Any]: Manifest digest, status, findings, coverage, and complete
            audit configuration, including checks that produced no findings.
        """
        return dict(
            json.loads(
                _canonical(
                    {
                        "manifest_digest": self.manifest_digest,
                        "status": self.status,
                        "findings": list(self.findings),
                        "coverage": self.coverage,
                        "configuration": self.configuration,
                    }
                )
            )
        )


def _present(value: object) -> bool:
    return value is not None and not (isinstance(value, str) and not value.strip())


def _identity_present(value: object, location: str) -> bool:
    if not _present(value):
        return False
    if type(value) not in (str, int, bool, float):
        raise ValueError(f"{location} must be a nonempty scalar JSON identity, not a container")
    if type(value) is float and not math.isfinite(value):
        raise ValueError(f"{location} must be finite")
    return True


type _AuditKey = tuple[str, str]


def _matching_pairs(
    evidence: Mapping[_AuditKey, object], roles: Collection[str], *, window: WindowSpec | None
) -> Iterator[tuple[_AuditKey, _AuditKey]]:
    """Index equal identities and sweep active intervals within each recording."""
    grouped: dict[str, dict[str, list[_AuditKey]]] = {}
    bounds: dict[_AuditKey, tuple[int | float, int | float]] = {}
    for key, value in evidence.items():
        if window is not None:
            if not isinstance(value, tuple) or len(value) != 3:
                raise ValueError("Window evidence must contain its recording, start, and stop")
            value, start, stop = value
            if not isinstance(start, (int, float)) or not isinstance(stop, (int, float)):
                raise ValueError("Window evidence requires numeric endpoints")
            bounds[key] = (start, stop)
        grouped.setdefault(_canonical(value), {}).setdefault(key[0], []).append(key)
    for group in grouped.values():
        for left_role, right_role in combinations(roles, 2):
            left = group.get(left_role, [])
            right = group.get(right_role, [])
            if not left or not right:
                continue
            if window is None:
                for left_key in left:
                    for right_key in right:
                        yield left_key, right_key
                continue
            events = sorted(left + right, key=lambda key: (bounds[key][0], key))
            active: dict[str, dict[_AuditKey, None]] = {left_role: {}, right_role: {}}
            expiry: dict[str, list[tuple[int | float, _AuditKey]]] = {left_role: [], right_role: []}
            for key in events:
                start, stop = bounds[key]
                role = key[0]
                other = right_role if role == left_role else left_role
                for side in (left_role, right_role):
                    while expiry[side] and expiry[side][0][0] <= start:
                        _, expired_key = heapq.heappop(expiry[side])
                        active[side].pop(expired_key)
                for other_key in active[other]:
                    yield (key, other_key) if role == left_role else (other_key, key)
                active[role][key] = None
                heapq.heappush(expiry[role], (stop + window.min_gap, key))


def audit_split_leakage(
    manifest: SplitManifest,
    *,
    identity_fields: Sequence[str] = ("sample_id",),
    content_hash_field: str | None = None,
    content_hash_scope: str | None = None,
    window: WindowSpec | None = None,
) -> SplitAuditReport:
    """Audit cross-split identities, sample payload hashes, and source windows.

    Only metadata is inspected. Identity fields are checked independently, not as
    a composite key. Missing evidence produces incomplete coverage; it does not
    establish that a split is clean. Metadata declarations are not independently
    verified against raw measurements.

    Args:
        manifest (SplitManifest): Exact split populations and metadata to inspect.
        identity_fields (Sequence[str]): Independent scalar identity columns.
            Defaults to ``("sample_id",)``. Empty or absent values are incomplete;
            containers are rejected instead of being coerced into identities.
        content_hash_field (str, optional): Field holding SHA-256 of one complete
            sample payload per record. Digests must be lowercase hexadecimal.
        content_hash_scope (str, optional): Must be ``sample_payload_bytes`` when
            a content hash field is selected. Shared recording bytes are not a
            sample payload; use ``window`` for windows from the same recording.
        window (WindowSpec, optional): Half-open interval fields, unit, minimum
            gap, and recording identity. Declare ``recording_hash_scope`` as
            ``source_recording_bytes`` when the recording identity is a SHA-256.

    Returns:
        SplitAuditReport: Findings, coverage, and the exact audit configuration.
            Status is ``incomplete`` when requested evidence is missing, even if
            other checks produce findings. No requested checks yields ``not_checked``.

    Raises:
        ValueError: Identity fields repeat, identities are containers, hash scope
            or representation is invalid, units conflict, or interval endpoints
            are nonnumeric, nonfinite, or not strictly increasing.
        TypeError: ``identity_fields`` is a string instead of a sequence.

    Example:
        >>> from octosense.datasets.audit import audit_split_leakage, build_split_manifest
        >>> manifest = build_split_manifest(
        ...     {"train": [{"sample_id": "a"}], "test": [{"sample_id": "a"}]},
        ...     dataset_id="example", data_version="v1", protocol={},
        ... )
        >>> audit_split_leakage(manifest).status
        'issues_found'
    """
    if isinstance(identity_fields, str):
        raise TypeError("identity_fields must be a sequence, not a string")
    identities = tuple(_nonempty(field, "identity field") for field in identity_fields)
    if len(set(identities)) != len(identities):
        raise ValueError("identity_fields must be unique")
    if content_hash_field is not None:
        _nonempty(content_hash_field, "content_hash_field")
        if content_hash_scope != "sample_payload_bytes":
            raise ValueError(
                "content_hash_scope must explicitly equal 'sample_payload_bytes'. "
                "For source_recording_bytes, use WindowSpec(recording_field='recording_sha256', "
                "recording_hash_scope='source_recording_bytes') "
                "to audit windows sharing a source recording."
            )
    elif content_hash_scope is not None:
        raise ValueError("content_hash_scope requires content_hash_field")
    splits = manifest.to_dict()["splits"]
    entries = [(role, row) for role, rows in splits.items() for row in rows]
    checks: dict[str, dict[tuple[str, str], Any]] = {}
    for field in identities:
        checks[f"identity:{field}"] = {
            (role, row["sample_id"]): row[field]
            for role, row in entries
            if _identity_present(row.get(field), f"{role}/{row['sample_id']}.{field}")
        }
    if content_hash_field is not None:
        hashes = {}
        for role, row in entries:
            value = row.get(content_hash_field)
            if not _present(value):
                continue
            if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                raise ValueError(
                    f"Invalid SHA-256 {content_hash_field!r} for {role}/{row['sample_id']}"
                )
            hashes[(role, row["sample_id"])] = value
        checks[f"content_hash:{content_hash_field}"] = hashes
    if window is not None:
        intervals = {}
        for role, row in entries:
            values = (
                row.get(window.recording_field),
                row.get(window.start_field),
                row.get(window.stop_field),
            )
            recording_present = _identity_present(
                values[0], f"{role}/{row['sample_id']}.{window.recording_field}"
            )
            if recording_present and window.recording_hash_scope is not None:
                value = values[0]
                if not isinstance(value, str) or re.fullmatch(r"[0-9a-f]{64}", value) is None:
                    raise ValueError(
                        f"Invalid source recording SHA-256 {window.recording_field!r} "
                        f"for {role}/{row['sample_id']}"
                    )
            if window.unit_field is not None:
                row_unit = row.get(window.unit_field)
                if _present(row_unit) and row_unit != window.unit:
                    raise ValueError(
                        f"Incompatible window unit for {role}/{row['sample_id']}: {row_unit!r}"
                    )
                if not _present(row_unit):
                    continue
            if not recording_present or not all(_present(value) for value in values[1:]):
                continue
            recording, start, stop = values
            if any(
                type(value) not in (int, float) or not math.isfinite(value)
                for value in (start, stop)
            ):
                raise ValueError(
                    f"Window endpoints must be finite numbers for {role}/{row['sample_id']}"
                )
            if start >= stop:
                raise ValueError(
                    f"Window start must be less than stop for {role}/{row['sample_id']}"
                )
            intervals[(role, row["sample_id"])] = (recording, start, stop)
        checks["window"] = intervals
    findings: list[dict[str, Any]] = []
    coverage = {}
    for check, evidence in checks.items():
        counts = {role: sum(key[0] == role for key in evidence) for role in splits}
        comparison_count = sum(
            counts[left] * counts[right] for left, right in combinations(splits, 2)
        )
        finding_count = 0
        for left_key, right_key in _matching_pairs(
            evidence, splits, window=window if check == "window" else None
        ):
            a, b = evidence[left_key], evidence[right_key]
            if check == "window":
                assert window is not None
                gap = max(a[1], b[1]) - min(a[2], b[2])
                kind = "window_overlap" if gap < 0 else "window_gap_violation"
                details = {
                    "recording_field": window.recording_field,
                    "recording_value": a[0],
                    "left_interval": list(a[1:]),
                    "right_interval": list(b[1:]),
                    "unit": window.unit,
                    "gap": gap,
                    "min_gap": window.min_gap,
                }
            else:
                kind = (
                    "content_hash_overlap"
                    if check.startswith("content_hash:")
                    else "identity_overlap"
                )
                details = {"field": check.split(":", 1)[1], "value": a}
                if kind == "content_hash_overlap":
                    details["scope"] = content_hash_scope
            finding_count += 1
            findings.append(
                {
                    "check": check,
                    "kind": kind,
                    "left_split": left_key[0],
                    "right_split": right_key[0],
                    "left_sample_id": left_key[1],
                    "right_sample_id": right_key[1],
                    "evidence": details,
                }
            )
        missing = len(entries) - len(evidence)
        status = "incomplete" if missing else "complete"
        if comparison_count == 0 and not missing:
            status = "not_checked"
        coverage[check] = {
            "status": status,
            "total_records": len(entries),
            "checked_records": len(evidence),
            "incomplete_records": missing,
            "comparisons": comparison_count,
            "findings": finding_count,
        }
    configuration = {
        "identity_fields": list(identities),
        "content_hash_field": content_hash_field,
        "content_hash_scope": content_hash_scope,
        "window": None if window is None else dict(asdict(window), half_open=True),
    }
    return SplitAuditReport(manifest.digest, tuple(findings), coverage, configuration)


__all__ = [
    "SplitManifest",
    "WindowSpec",
    "SplitAuditReport",
    "build_split_manifest",
    "audit_split_leakage",
    "file_sha256",
]
