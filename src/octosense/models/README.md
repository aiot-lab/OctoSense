# `octosense.models`

Registered model loading, deferred handles, and input/output contracts for OctoSense.

## Public surface

- `octosense.models.load(model_id, ...)` — instantiate a registered model or return a deferred `ModelHandle` when input dimensions depend on sample semantics
- `octosense.models.ModelHandle` — deferred model configuration carrier with `get_input_contract()`
- `octosense.models.registry.list_models()` — inspect registered canonical model IDs
- `octosense.models.boundary` — `get_model_input_contract(...)` and `validate_model_output(...)`

## Layout

- `api.py` — root `load(...)` and `ModelHandle`
- `registry.py` — canonical model registry and factory entrypoints
- `boundary.py` — `ModelInputContract` / `ModelOutputContract` boundary validation
- `families/` — registered image-like, sequence, and reference model families
- `weights/` — weight loading and manifest resolution

## Notes

- Models consume plain `torch.Tensor` on the hot path; semantic alignment happens at the transform/model boundary via `AutoAlign` or explicit adapters.
- For bilingual owner documentation, see `docs/owners/models/README.en.md` and `docs/owners/models/README.zh.md`.
