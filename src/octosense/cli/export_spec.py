"""Export a canonical benchmark configuration without running training."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

import yaml

from octosense.specs.compiler.freezer import freeze_spec
from octosense.specs.schemas.benchmark import BenchmarkSpec
from octosense.specs.serde.json_io import load_json
from octosense.specs.serde.yaml_io import load_yaml


def export_spec(path: str | Path) -> str:
    """Read a BenchmarkSpec file and return its frozen, canonical JSON."""
    source = Path(path)
    document = load_json(source) if source.suffix.lower() == ".json" else load_yaml(source)
    if not isinstance(document, BenchmarkSpec):
        raise TypeError("export_spec only accepts BenchmarkSpec documents")
    return freeze_spec(document).canonical_payload


def main(argv: Sequence[str] | None = None) -> int:
    """Print the canonical JSON to stdout."""
    parser = argparse.ArgumentParser(description="Export a canonical benchmark spec")
    parser.add_argument("--spec", required=True, help="Path to a YAML or JSON BenchmarkSpec")
    args = parser.parse_args(argv)
    try:
        payload = export_spec(args.spec)
    except (KeyError, OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
