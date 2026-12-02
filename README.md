<h1 align="center">OctoSense: Building a Unified Ecosystem for Open-Source Wireless Sensing</h1>

<p align="center">
  Weiying Hou · Xie Zhang · Chenshu Wu<br>
  The University of Hong Kong
</p>

<p align="center"><strong>Accepted at ACM/IEEE SenSys 2027</strong></p>

<p align="center">
  <a href="https://arxiv.org/abs/2610.12405">Paper (arXiv)</a> ·
  <a href="https://aiot-lab.github.io/OctoSense/">Project Page</a>
</p>

---

> A unified research infrastructure for interoperable, reusable, and reproducible wireless sensing.

OctoSense is an academic platform designed to dismantle the reproducibility wall in deep wireless sensing. Instead of treating each new dataset, preprocessing chain, and baseline as an isolated engineering effort, OctoSense organizes the full research workflow through a unified interface that connects dataset access, signal processing, model adaptation, and specification-driven benchmarking.

It is built for a simple goal: wireless sensing research should accumulate, not fragment.

## Contents

- [Why OctoSense](#why-octosense)
- [What We Built](#what-we-built)
- [How OctoSense Changes the Workflow](#how-octosense-changes-the-workflow)
- [Supported Hardware](#supported-hardware)
- [Supported Datasets](#supported-datasets)
- [Who OctoSense Is For](#who-octosense-is-for)
- [Quick Start](#quick-start)
- [Artifact Evaluation](#artifact-evaluation)
- [Agent Skills](#agent-skills)
- [Outlook](#outlook)
- [Citation](#citation)

![Conventional DWS workflow](png/Conventional_DWS_workflow.png)

## Why OctoSense

Wireless sensing has become a key modality for physical intelligence, but its research ecosystem is still highly fragmented. In practice, researchers repeatedly rebuild dataset loaders, reverse-engineer undocumented preprocessing steps, and reimplement baselines under incompatible assumptions. As a result, model development, result reproduction, and cross-paper benchmarking remain unnecessarily difficult.

OctoSense addresses this gap by turning the conventional workflow into a semantic-aware and reusable system boundary. The aim is not only to make one experiment easier to run, but to make future work easier to compare, extend, and trust.

## What We Built

OctoSense centers on three tightly connected components:

| Component | What it does | Why it matters |
| --- | --- | --- |
| Unified Data Abstraction | Attaches explicit physical semantics such as sampling rate, frequency, and antenna configuration to heterogeneous RF data at ingestion time. | Makes datasets readable, switchable, and reusable across models and tasks. |
| Standardized Signal Operators | Provides modular, semantic-aware signal processing and model-adaptation operators instead of one-off preprocessing scripts. | Turns hidden preprocessing assumptions into composable and inspectable workflow elements. |
| Rigorous Benchmarking Engine | Serializes datasets, transforms, models, and runtime settings into a specification-driven pipeline. | Makes the specification file the minimal reproducible unit for fair comparison and exact reruns. |

Together, these components make it easier to switch datasets, reuse signal operators, and rerun experiments without rebuilding the surrounding workflow each time.

## How OctoSense Changes the Workflow

OctoSense reorganizes the conventional wireless sensing lifecycle around a single, explicit pipeline:

- Dataset access becomes semantic-aware instead of parser-bound.
- Method development builds on reusable operators instead of local preprocessing scripts.
- Baseline benchmarking is driven by versionable specifications instead of scattered configuration fragments.

This makes experiments easier to understand, reuse, and compare.

## Supported Hardware

OctoSense currently provides the following representative IO entry surfaces.

| Modality | Hardware or source family | Public entry surface | IO package |
| --- | --- | --- | --- |
| WiFi CSI | Intel 5300 CSI Tool captures | `wifi/iwl5300` | `octosense.io.readers.wifi.iwl5300` |
| WiFi CSI | Intel MVM CSI captures | `wifi/iwlmvm` | `octosense.io.readers.wifi.iwlmvm` |
| WiFi CSI | Atheros CSI captures | `wifi/atheros` | `octosense.io.readers.wifi.atheros` |
| WiFi CSI | Broadcom Nexmon captures | `wifi/nexmon` | `octosense.io.readers.wifi.nexmon` |
| WiFi CSI | ESP32 CSI captures | `wifi/esp32` | `octosense.io.readers.wifi.esp32` |
| mmWave | TI DCA1000 raw ADC captures | `mmwave/ti_dca1000` | `octosense.io.readers.mmwave.ti_dca1000` |
| mmWave | HuPR radar-map layout | `mmwave/hupr_radar_map` | `octosense.io.readers.mmwave.hupr_radar_map` |

## Supported Datasets

The following datasets are available through the built-in dataset packages.

| Dataset | Dataset ID | Representative task | Dataset package |
| --- | --- | --- | --- |
| Widar3.0 | `widar3` | Gesture Recognition | `octosense.datasets.builtin.widar3` |
| WiFi Gait | `widargait` | Gait Identification | `octosense.datasets.builtin.widargait` |
| SignFi | `signfi` | Gesture Recognition | `octosense.datasets.builtin.signfi` |
| FallDar | `falldar` | Fall Detection | `octosense.datasets.builtin.falldar` |
| CSI-Bench | `csi_bench` | Fall Detection, Activity Recognition (7 tasks) | `octosense.datasets.builtin.csi_bench` |
| HuPR | `hupr` | Pose Estimation | `octosense.datasets.builtin.hupr` |
| MM-Fi | `mmfi` | Activity Recognition | `octosense.datasets.builtin.mmfi` |
| OPERAnet | `operanet` | Activity Recognition | `octosense.datasets.builtin.operanet` |
| XRF55 | `xrf55` | Activity Recognition | `octosense.datasets.builtin.xrf55` |
| XRF V2 | `xrfv2` | Activity Recognition | `octosense.datasets.builtin.xrfv2` |
| OctoNet | `octonet` | Activity Recognition, Pose Estimation | `octosense.datasets.builtin.octonet` |

## Who OctoSense Is For

OctoSense is designed for:

- researchers who want to reproduce or compare baselines without rebuilding every preprocessing detail from scratch;
- model developers who need a stable system boundary around their algorithmic work;
- dataset builders who want newly collected RF data to be reusable beyond a single paper;
- the broader community seeking a sustainable software foundation for wireless sensing research.

## Quick Start

You need Python 3.12 or later and `uv`. From the repository root, install the
locked environment and check the installed package and CLI.

```bash
uv sync --locked
uv run --locked python -c "import octosense; print(octosense.__version__)"
uv run --locked octosense --help
```

For local notebook use, install the optional dependencies with
`uv sync --locked --extra notebooks`.

The [package verification script](scripts/verify_uv_package.py) builds the wheel
and source distribution and checks the installed wheel in a temporary environment.

```bash
uv run --locked python scripts/verify_uv_package.py
```

Open the [OctoNet quickstart](https://octosense-doc.wyhou.me/en/start/quickstart.html) for an example that
loads the teaching split, prepares the model and DataLoaders, and calls
`octosense.pipelines.train`. A fresh `output_dir` stores the run manifest,
results and checkpoint. Use `octosense.benchmarks.verify_run` to verify and read
a saved run.

Export a benchmark specification as canonical JSON:

```bash
uv run --locked octosense export-spec --spec path/to/spec.yaml
```

## Artifact Evaluation

The artifact suite includes dataset notebooks, semantic checks, paired runs
with and without OctoSense, and the RF-CRATE reproduction on OPERAnet UWB2.

- [Run the Colab suite](release/artifact-evaluation/colab/00_run_all_free_t4.ipynb) to run the dataset and paper experiments.
- [Switch datasets and models](release/artifact-evaluation/colab/00_wifi_dataset_model_swap.ipynb) to try the Wi-Fi workflow.
- [Run the semantic checks](release/artifact-evaluation/colab/00_semantic_error_detection.ipynb) to see which input errors OctoSense catches before training.
- [Inspect the paired implementations](release/artifact-evaluation/pairs/) and the [comparison runner](release/artifact-evaluation/compare_pairs.py) for the with-and-without-OctoSense experiments.
- [Reproduce RF-CRATE on OPERAnet](release/artifact-evaluation/colab/07_operanet.ipynb) using the original and OctoSense input pipelines.

## Agent Skills

Repository-packaged **Agent Skills** live under [`skills/`](skills/) (starting from [`skills/octosense/SKILL.md`](skills/octosense/SKILL.md)) so coding agents can discover and follow OctoSense's canonical module contracts across IO (`octosense-io`), datasets (`octosense-datasets`), transforms (`octosense-transforms`), models (`octosense-models`), and benchmarking (`octosense-benchmark`).

## Outlook

OctoSense is open infrastructure for the wireless sensing community. The goal is to make future research easier to reuse, compare, and extend around a shared workflow.

If OctoSense is useful for your research, we welcome its use, evaluation, and extension by the community.

## Citation

Weiying Hou, Xie Zhang, and Chenshu Wu. 2027. **OctoSense: Building a Unified
Ecosystem for Open-Source Wireless Sensing.** In *ACM/IEEE International
Conference on Embedded Artificial Intelligence and Sensing Systems (SenSys ’27)*,
May 17–20, 2027, Boulder, CO, USA. ACM, New York, NY, USA, 12 pages.
[DOI: 10.1145/3862575.3862820](https://doi.org/10.1145/3862575.3862820)

```bibtex
@inproceedings{hou2027octosense,
  title     = {{OctoSense}: Building a Unified Ecosystem for Open-Source Wireless Sensing},
  author    = {Hou, Weiying and Zhang, Xie and Wu, Chenshu},
  booktitle = {ACM/IEEE International Conference on Embedded Artificial Intelligence and Sensing Systems (SenSys '27)},
  year      = {2027},
  month     = may,
  location  = {Boulder, CO, USA},
  publisher = {Association for Computing Machinery},
  address   = {New York, NY, USA},
  numpages  = {12},
  isbn      = {979-8-4007-3124-2},
  doi       = {10.1145/3862575.3862820}
}
```

## License

The OctoSense code is available under the [MIT License](LICENSE).
