# OctoSense notebooks

Open the notebooks in Google Colab. Use a CPU for DatasetView previews and semantic checks, or a T4 GPU for training. Add the shared `OctoSense` folder to **My Drive** as a shortcut named `OctoSense`, and allow Drive access when prompted.

Setup clones the [public OctoSense repository](https://github.com/aiot-lab/OctoSense) and installs the framework and its dependencies. The batch runner opens child notebooks from that same checkout, and the paired experiments use its protocol files and reference code. A Colab session needs network access, space to extract data under `/content`, and write access to `MyDrive/OctoSense-results`. Dataset extraction uses `tar` and `zstd`. The batch runner uses `nbclient`, `nbformat`, and `ipykernel`.

## Start here

| Goal | Notebook and action | Paper |
| --- | --- | --- |
| Run the dataset suite | Open [00_run_all_free_t4.ipynb](./00_run_all_free_t4.ipynb), choose the run scope and training budget, then choose **Runtime → Run all**. The default previews all ten datasets and runs the selected training experiments for three epochs. Choose **All samples** for full splits or **Paper protocol** for recorded epoch counts. | Section 4, Table 1; Section 5 |
| Switch datasets and models | In [00_wifi_dataset_model_swap.ipynb](./00_wifi_dataset_model_swap.ipynb), run Cell 1, select a dataset and model in Cell 2, then run Cells 2–5. Repeat Cells 2–5 after changing the selection. Full suite also runs a three-configuration example and shows its measured results in the batch report. | Section 3.3 |
| Inspect semantic checks | Run [00_semantic_error_detection.ipynb](./00_semantic_error_detection.ipynb) with its default mode and view the report in Cell 5. | Section 5, Fig. 10 |
| Run paired experiments | **Run Table 2 paired benchmarks** is enabled by default in batch and standalone runs. In a standalone dataset notebook with a comparison, run Cells 1–2, then run Cell 7. With OctoSense runs first, followed by Without OctoSense. | Section 5, Table 2 |
| Reproduce RF-CRATE | Run [07_operanet.ipynb](./07_operanet.ipynb). It uses UWB2 inputs prepared by OctoSense first, followed by the original preparation. Both routes use the released RF-CRATE trainer. The **Full suite** and **Paper protocol** scopes include this experiment. | Section 5, Published Work Reproduction |

## Batch settings

| Run scope | Experiments |
| --- | --- |
| **Dataset access** | Open the packaged DatasetView for each selected dataset and display up to ten randomly sampled metadata rows. This scope runs on CPU. |
| **Quick review** | Semantic checks and the OctoNet notebook, including its Table 2 comparison when enabled. |
| **Full suite** | All ten dataset notebooks with T4 sample budgets, semantic checks, both RF-CRATE UWB2 routes, the three-configuration Wi-Fi switching demonstration, and all 13 Table 2 comparisons when enabled. |
| **All samples** | Full splits with the selected epoch budget. |
| **Paper protocol** | The full experiment set with each experiment's recorded training configuration. |

The Wi-Fi switching demonstration uses the same short sample profile for its three configurations in every suite scope. It uses the selected epoch budget, or three epochs in Paper protocol.

The global training presets set the epoch budget for trainable experiments. Choose **quickstart** for 1, **fast** for 3 (default), **full** for 30, or **custom** and enter a positive number. **Paper protocol** uses the recorded epochs. `RUN_PAIRED_EXP` controls the Table 2 comparisons for the selected dataset notebooks. Unchecking it skips the Table 2 runs.

The top progress bar tracks the batch. The current dataset below it shows data preparation, the training epoch and batch when available, testing, and report saving. Each dataset has a metadata card; the training and test lines use the effective model and loader settings.

## Dataset notebooks

| Dataset | Notebook | Paper |
| --- | --- | --- |
| OctoNet | [01_octonet.ipynb](./01_octonet.ipynb) | Section 4, Table 1; Section 5, Table 2 in Cell 7 |
| Widar3.0 | [02_widar3.ipynb](./02_widar3.ipynb) | Section 4, Table 1; Section 5, Table 2 in Cell 7 |
| WidarGait (WiFi Gait) | [03_widargait.ipynb](./03_widargait.ipynb) | Section 4, Table 1; Section 5, Table 2 in Cell 7 |
| MM-Fi | [04_mmfi.ipynb](./04_mmfi.ipynb) | Section 4, Table 1; Section 5, Table 2 in Cell 7 |
| XRF55 | [05_xrf55.ipynb](./05_xrf55.ipynb) | Section 4, Table 1; Section 5, Table 2 in Cell 7 |
| HuPR | [06_hupr.ipynb](./06_hupr.ipynb) | Section 4, Table 1; Section 5, Table 2 in Cell 7 |
| OPERAnet | [07_operanet.ipynb](./07_operanet.ipynb) | Section 4, Table 1; Section 5, Published Work Reproduction |
| CSI-Bench | [08_csi_bench.ipynb](./08_csi_bench.ipynb) | Section 4, Table 1 |
| SignFi | [09_signfi.ipynb](./09_signfi.ipynb) | Section 4, Table 1 |
| FallDar | [10_falldar.ipynb](./10_falldar.ipynb) | Section 4, Table 1 |

Keep the default settings for an initial run. Dataset notebooks expose task or model choices where applicable, followed by advanced settings. In notebooks that include Cell 7, Cell 7 uses the selected sample profile and its own epoch control when opened independently.

## Data inputs

In the default T4 profile, Widar3.0, WidarGait, HuPR and XRF55 Table 2 prefer their respective `*_t4_default_v1.tar.zst` archives in the shared datasets folder. The original archives also work. **All samples** and **Paper protocol** use the full sources.

The default dataset path is `MyDrive/OctoSense/datasets`. Keep the published archive layout, including metadata and annotation files used to index the signals.

- The semantic checks use synthetic samples by default. Their optional real-data mode reads Widar3, HuPR, and WidarGait.
- Widar3 requires `metas.csv` and the CSI receiver captures used by the cross-domain split. OctoNet requires `cut_manual.csv` and the five mmWave nodes it indexes.
- For the MM-Fi pair, select Wi-Fi. optional CSI-Bench training uses its task metadata, label mapping, split files, and the HDF5 recordings they reference, including recordings under `Multitask/sub_Human_h5` for the shared tasks.
- HuPR uses `radar_maps/single_N.pkl` and the three `annotations/hrnet_annot_*.json` files for the notebook and its four pairs.
- XRF55 uses its packaged metadata for Table 1 and `WiFi/Scene_*/` DAT captures for optional standalone model training. Table 2 requires both Wi-Fi feature trees from the [authors' preprocessed release](https://github.com/airslab2020/XRF55-repo#dataset-download-links). The shared datasets include both published Wi-Fi volumes in `xrf55_scene1_wifi_features.tar.zst`; an extracted publisher layout is also accepted. The notebook also accepts a compatible legacy archive named `xrf55_preprocessed.tar.zst` or `xrf55.tar.zst`. The XRF55 batch checks source metadata before training and saves the Table 1 report independently. Cell 7 stages 1,650 selected arrays for the T4 profile or the full 66.39 GiB feature payload for all samples; when space is needed or batch cleanup is enabled, it releases only receipt-owned local raw captures after the Table 1 report is saved. Drive inputs and reports are retained.
- OPERAnet requires the UWB2 CSVs used by RF-CRATE. The notebook fetches the pinned RF-CRATE author code and prepares a separate Linux x86_64 Python 3.8 / PyTorch 2.1 CUDA environment for both training runs.
- Optional FallDar training requires publisher-authorized raw DAT files in `dat/`. Its capture ID labels ship with OctoSense.

## Find the generated outputs

By default, the batch writes to `MyDrive/OctoSense-results/<scope>/<budget>/`. That directory contains `batch_run_status.json`, `executed_notebooks/`, and the per-dataset results. Each dataset notebook prints the report location before batch cleanup. Paired reports and diagnostic logs are stored under the dataset's `paired_ae/` and `diagnostics/` directories.

The final batch cell displays Table 1, Fig. 10, Table 2, RF-CRATE and the Wi-Fi switching demonstration. It reads the reports indexed by the current batch and marks verified reused results. A private copy is saved under `batches/<batch_id>/results.html` with its machine-readable `results.json`.

RF-CRATE writes `operanet/rfcrate_uwb2/<run_id>/summary.json` under the results directory. The semantic-check notebook prints its report path in Cell 5.
