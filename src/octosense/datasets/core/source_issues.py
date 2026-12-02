"""Private metadata for source defects with independently recorded provenance."""

from __future__ import annotations

import json
from collections.abc import Iterable, Sequence
from functools import cache
from pathlib import Path

_EXCLUDED_ISSUE_KEYS = frozenset({"paths", "source_url", "url", "attribution_url"})


def _strip_urls(value: object) -> object:
    if isinstance(value, dict):
        return {
            str(k): _strip_urls(v)
            for k, v in value.items()
            if str(k) not in _EXCLUDED_ISSUE_KEYS
            and not (isinstance(v, str) and ("://" in v))
        }
    if isinstance(value, list):
        return [
            _strip_urls(item)
            for item in value
            if not (isinstance(item, str) and ("://" in item))
        ]
    return value


@cache
def _issue_entries(resource: Path) -> dict[str, dict[str, object]]:
    payload = json.loads(resource.read_text(encoding="utf-8"))
    return {alias: entry for entry in payload["entries"] for alias in entry["paths"]}


class SourceIssueIndex:
    """Inspect only known source issues, caching small stat results per dataset load.

    Ordinary files are not opened or stat'ed here. Callers may supply sizes
    already obtained during directory discovery. Publisher declarations remain
    separate from observations of the current local copy.
    """

    def __init__(self, resource: Path):
        self.entries = _issue_entries(resource)
        self.observed: dict[str, int] = {}

    def metadata(
        self,
        sources: Iterable[tuple[str, Path]],
        *,
        sizes: Sequence[int | None] | None = None,
        declared_sizes: Sequence[int | None] | None = None,
    ) -> dict[str, object]:
        """Summarize ordered (source identity, local path) pairs without decoding."""
        ordered_sources = list(sources)
        values, statuses, evidence = [], [], []
        for index, (identity, path) in enumerate(ordered_sources):
            issue = self.entries.get(str(identity))
            size = sizes[index] if sizes is not None else None
            status = "uninspected"
            if size is None and issue is not None:
                key = str(path)
                if key not in self.observed:
                    try:
                        self.observed[key] = Path(path).stat().st_size
                    except FileNotFoundError:
                        self.observed[key] = -1
                size = self.observed[key]
            if size is not None:
                status = "missing" if size < 0 else "empty" if size == 0 else "present"
            values.append(None if size is None or size < 0 else size)
            statuses.append(status)
            if issue is not None:
                sanitized_issue = _strip_urls(issue)
                issue_fields = (
                    sanitized_issue if isinstance(sanitized_issue, dict) else {}
                )
                evidence.append(
                    {
                        **issue_fields,
                        "source_identity": str(identity),
                        "local_status": status,
                        "local_matches_recorded_empty": size == 0 if size is not None else None,
                    }
                )
        count = len(ordered_sources)
        empty = statuses.count("empty")
        missing = statuses.count("missing")
        state = (
            "empty"
            if count and empty == count
            else "partially_empty"
            if empty
            else "missing"
            if count and missing == count
            else "partially_missing"
            if missing
            else "present"
            if count and all(s == "present" for s in statuses)
            else "uninspected"
        )
        result: dict[str, object] = {
            "source_status": state,
            "source_bytes": sum(v for v in values if v is not None)
            if values and None not in values
            else None,
            "upstream_source_status": (
                "empty"
                if count and len(evidence) == count
                else "partially_empty"
                if evidence
                else "not_recorded"
            ),
        }
        if evidence:
            result.update(upstream_source_evidence=evidence, upstream_empty_count=len(evidence))
        if count > 1:
            result.update(
                source_file_count=count,
                source_empty_count=empty,
                source_missing_count=missing,
                source_file_statuses=statuses,
            )
        if declared_sizes is not None:
            result["source_declared_bytes"] = list(declared_sizes)
            empty_declared = sum(size == 0 for size in declared_sizes)
            result["source_declared_status"] = (
                "empty"
                if count and empty_declared == count
                else "partially_empty"
                if empty_declared
                else "nonempty"
            )
        return result
