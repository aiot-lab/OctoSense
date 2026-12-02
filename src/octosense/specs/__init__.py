"""Canonical v2 benchmark specs, schemas, and serialization helpers."""

from octosense.specs.schemas.benchmark import BenchmarkSpec
from octosense.specs.schemas.dataset import DatasetSpec
from octosense.specs.schemas.dataset_view import DatasetViewSpec
from octosense.specs.schemas.model import ModelSpec
from octosense.specs.schemas.run_manifest import RunManifest
from octosense.specs.schemas.runtime import RuntimeSpec, TrainingSpec
from octosense.specs.schemas.transform import TransformSpec, TransformStepSpec
from octosense.specs.serde.json_io import dump_json, load_json
from octosense.specs.serde.yaml_io import dump_yaml, load_yaml

__all__ = [
    "BenchmarkSpec",
    "DatasetSpec",
    "DatasetViewSpec",
    "ModelSpec",
    "RunManifest",
    "RuntimeSpec",
    "TrainingSpec",
    "TransformSpec",
    "TransformStepSpec",
    "dump_json",
    "dump_yaml",
    "load_json",
    "load_yaml",
]
