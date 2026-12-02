"""Write and authenticate the files of a component training run."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from uuid import uuid4

import torch

from octosense.specs.schemas.run_manifest import RunManifest


def sha256_file(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def write_training_run(
    output_dir: Path,
    result: dict[str, Any],
    state: dict[str, Any],
    device: str,
    checkpoint: str,
) -> Path:
    """Write a complete artifact bundle before publishing its directory."""
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    paths = {"result": "result.json", "checkpoint": "checkpoint.pt"}
    with TemporaryDirectory(prefix=".octosense-training-", dir=output_dir.parent) as temporary:
        staging = Path(temporary)
        (staging / paths["result"]).write_text(
            json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
        )
        torch.save(state, staging / paths["checkpoint"])
        manifest = RunManifest(
            run_id=uuid4().hex,
            device=device,
            checkpoint=checkpoint,
            artifact_paths=paths,
            artifact_hashes={name: sha256_file(staging / path) for name, path in paths.items()},
        )
        (staging / "run_manifest.json").write_text(
            json.dumps(manifest.to_dict(), indent=2) + "\n", encoding="utf-8"
        )
        os.replace(staging, output_dir)
    return output_dir / "run_manifest.json"
