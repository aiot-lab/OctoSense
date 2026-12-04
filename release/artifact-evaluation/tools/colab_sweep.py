"""Persist every Wi-Fi combination and reuse only matching complete records."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from uuid import uuid4

from colab_storage import atomic_json


class SweepRecords:
    def __init__(self, directory: Path):
        self.directory = Path(directory)
        self.run_id = uuid4().hex
        self.path = self.directory / "runs" / self.run_id / "matrix_summary.json"
        self.records: list[dict] = []
        self._archives: dict[Path, tuple[tuple[int, int], str]] = {}

    def archive_sha256(self, path: Path) -> str:
        path = Path(path)
        stat = path.stat()
        identity = stat.st_size, stat.st_mtime_ns
        cached = self._archives.get(path)
        if cached is None or cached[0] != identity:
            with path.open("rb") as stream:
                digest = hashlib.file_digest(stream, "sha256").hexdigest()
            self._archives[path] = identity, digest
        return self._archives[path][1]

    def _key(self, identity: dict) -> str:
        return hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()

    def completed(self, identity: dict) -> dict | None:
        path = self.directory / "completed" / f"{self._key(identity)}.json"
        try:
            saved = json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        record = saved.get("record")
        if saved.get("identity") != identity or not isinstance(record, dict):
            return None
        digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
        if saved.get("sha256") != digest or record.get("status") != "completed":
            return None
        if not isinstance(record.get("accuracy"), dict) or not record.get("metrics"):
            return None
        return dict(record, execution_mode="reused", reused_from=record["run_id"])

    def save(self, record: dict, identity: dict | None = None) -> dict:
        record = dict(record, run_id=self.run_id)
        if identity is not None and record.get("status") == "completed":
            digest = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()
            atomic_json(self.directory / "completed" / f"{self._key(identity)}.json",
                        {"identity": identity, "record": record, "sha256": digest})
        self.records.append(record)
        atomic_json(self.path, self.records)
        atomic_json(self.directory / "matrix_summary.json", self.records)
        return record
