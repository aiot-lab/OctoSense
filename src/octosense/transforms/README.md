# `octosense.transforms`

Contract-driven, metadata-aware signal processing transforms and model-input adapters for OctoSense.

## Public surface

- Composition and preset loading: `octosense.transforms.compose(...)`, `octosense.transforms.load(...)`
- Public operator exports via `_LAZY_EXPORTS` (`AutoAlign`, `AxisNormalize`, `STFT`, `AmplitudePhase`, `Magnitude`, `RealImag`, `Rearrange`, `PrefixPadOrCrop`, `CenterCropOrTailPad`, `ButterworthFilter`, `ResampleTime`, `AssumeNominalRate`, `AxisResize`, `Normalize`, `SubcarrierL1Normalize`, `AdjacentRxConjugate`, `ToImage`)
- Specialized modality operators under their owner modules (for example `octosense.transforms.modalities.radar.fft` and `octosense.transforms.modalities.wifi.sanitize`)

## Layout

- `core/` — `BaseTransform`, `Sequential`, and operator registry
- `ops/` — generic axis, complex, einops, normalization, resize, spectral, and temporal operators
- `adapters/` — model-boundary representation bridges (`AutoAlign`, `ToImage`, `ToSequence`, `ToPointSet`)
- `modalities/` — modality-specific operators (WiFi, radar, UWB, BLE, acoustic)
- `presets/` — declarative YAML transform presets
- `backends/` — generic accelerated kernels

## Notes

- Spec serialization stays in `octosense.specs`; execution orchestration stays in `octosense.pipelines`.
- For bilingual owner documentation, see `docs/owners/transforms/README.en.md` and `docs/owners/transforms/README.zh.md`.
