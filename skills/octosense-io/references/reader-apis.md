---
name: octosense-io
description: "Read raw WiFi, mmWave, UWB, BLE, or acoustic data into OctoSense RadioTensor samples with axes and acquisition metadata."
---

# OctoSense IO

This skill describes the current repository's reader APIs.

## Responsibilities

Readers decode raw signals and recover acquisition context. Datasets manage sample collections, labels, splits, and dataset cards. Reader output should be a `RadioTensor` with `AxisSchema` and metadata, preserving physical semantics across hardware and file formats.

## Entry points

Use `octosense.io.readers.load("<modality>/<device_family>")`, for example `octosense.io.readers.load("wifi/iwl5300")`.

For single-sample inference, read the sample with the appropriate reader, build or restore a model, then pass both to `octo.pipelines.infer(sample, model=model, transform=transform)`.

Public reader classes include:

- WiFi: `octosense.io.readers.wifi.IWL5300Reader`, `AtherosReader`, `ESP32Reader`, `NexmonReader`, and `IWLMVMReader`.
- mmWave: `octosense.io.readers.mmwave.TI_DCA1000Reader`.
- UWB: `octosense.io.readers.uwb.QorvoCIRReader`.
- Acoustic: `octosense.io.readers.acoustic.WAVReader`.

## Read a sample

```python
from pathlib import Path
import octosense as octo

reader = octo.io.readers.load("wifi/iwl5300", channel=36)
sample = reader.read(Path("sample.dat"))
print(sample.axis_schema.axes)
print(sample.metadata.reader_id)
```

The corresponding public reader class can also be used explicitly:

```python
from pathlib import Path
import octosense as octo

reader = octo.io.readers.wifi.IWL5300Reader(channel=36)
sample = reader.read(Path("sample.dat"))
print(sample.axis_schema.axes)
print(sample.metadata.reader_id)
```

## Reader ingestion bridge

For new hardware, first produce a `RadioTensor`, then pass it to `octo.datasets.from_tensor(...)` for training or evaluation:

```python
import octosense as octo

sample = my_reader.read(source)
dataset = octo.datasets.from_tensor(
    sample,
    labels,
    dataset_id="custom_lab_wifi",
    variant="reader_ingested_real",
)
```

Custom readers should return `RadioTensor` with shared axis names. WiFi CSI commonly uses `("time", "subc", "tx", "rx")`. Preserve reader identity and acquisition context in metadata, including applicable `reader_id`, `capture_device`, `center_freq`, and `sample_rate` fields.

Downstream transforms, models, and benchmarks consume the shared schema rather than device-specific internal fields. Use the limited `reader.read(...) -> RadioTensor -> octo.datasets.from_tensor(...)` bridge for integration; a matching tensor shape alone does not establish RF semantics.
