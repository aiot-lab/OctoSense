# `octosense.specs`

Canonical v2 specification schemas, semantic validation, and YAML/JSON serialization for OctoSense.

## Public surface

- Core schemas: `BenchmarkSpec`, `DatasetSpec`, `TaskSpec`, `TransformSpec`, `TransformStepSpec`, `ModelSpec`, `RuntimeSpec`, `TrainingSpec`, `DatasetViewSpec`, `RunManifest`
- Serialization helpers: `load_yaml`, `dump_yaml`, `load_json`, `dump_json`
- Compilation and validation under `octosense.specs.compiler`

## Layout

- `schemas/` — canonical v2 dataclass schemas (`benchmark.py`, `dataset.py`, `dataset_view.py`, `model.py`, `run_manifest.py`, `runtime.py`, `task.py`, `transform.py`)
- `serde/` — canonical YAML and JSON load/dump helpers
- `compiler/` — semantic validation, freezing, and canonicalization

## Notes

- `octosense.specs` is the single serialization owner for declarative benchmark specifications (`api_version: octosense.benchmarks/v2`, `kind: BenchmarkSpec`).
- Runtime execution and pipeline assembly belong to `octosense.pipelines`.
