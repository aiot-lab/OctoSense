# OctoSense notebooks

Open the notebooks in Google Colab. Select a T4 GPU for dataset experiments, or CPU for the default semantic checks. Add the shared `OctoSense` folder to **My Drive** as a shortcut named `OctoSense`, and allow Drive access when prompted.

Setup clones the [public OctoSense repository](https://github.com/aiot-lab/OctoSense) and installs the framework and its dependencies. The batch runner opens child notebooks from that same checkout, and the paired experiments use its protocol files and reference code. A Colab session needs network access, space to extract data under `/content`, and write access to `MyDrive/OctoSense-results`. Dataset extraction uses `tar` and `zstd`. The batch runner uses `nbclient`, `nbformat`, and `ipykernel`.

## Start here

| Goal | Notebook and action | Paper |
| --- | --- | --- |
| Run the dataset suite | Open [00_run_all_free_t4.ipynb](./00_run_all_free_t4.ipynb) and choose **Runtime → Run all**. This includes semantic checks, paired experiments for their recorded training epochs, and both RF-CRATE UWB2 runs. | Section 4, Table 1; Section 5 |
| Switch datasets and models | In [00_wifi_dataset_model_swap.ipynb](./00_wifi_dataset_model_swap.ipynb), run Cell 1, select a dataset and model in Cell 2, then run Cells 2–5. Repeat Cells 2–5 after changing the selection. | Section 3.3 |
| Inspect semantic checks | Run [00_semantic_error_detection.ipynb](./00_semantic_error_detection.ipynb) with its default mode and view the report in Cell 5. | Section 5, Fig. 10 |
| Run paired experiments | Open a dataset notebook marked Table 2 below. Run Cells 1–2, then enable and run **Paired Benchmark Comparison** in Cell 7. With OctoSense runs first, followed by Without OctoSense. | Section 5, Table 2 |
| Reproduce RF-CRATE | Run [07_operanet.ipynb](./07_operanet.ipynb). It uses UWB2 inputs prepared by OctoSense first, followed by the original preparation. Both routes use the released RF-CRATE trainer. The batch entry already runs this experiment. | Section 5, Published Work Reproduction |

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

Keep the default settings for an initial run. Dataset notebooks expose task or model choices where applicable, followed by advanced settings. In notebooks that include Cell 7, its paired controls are independent of the main training mode.

## Data inputs

The default dataset path is `MyDrive/OctoSense/datasets`. Keep the published archive layout, including metadata and annotation files used to index the signals.

- The semantic checks use synthetic samples by default. Their optional real-data mode reads Widar3, HuPR, and WidarGait.
- Widar3 requires `metas.csv` and the CSI receiver captures used by the cross-domain split. OctoNet requires `cut_manual.csv` and the five mmWave nodes it indexes.
- For the MM-Fi pair, select Wi-Fi. CSI-Bench requires its task metadata, label mapping, split files, and the HDF5 recordings they reference, including recordings under `Multitask/sub_Human_h5` for the shared tasks.
- HuPR uses `radar_maps/single_N.pkl` and the three `annotations/hrnet_annot_*.json` files for the notebook and its four pairs.
- XRF55 uses `WiFi/Scene_*/` DAT captures in the main notebook. Its pair uses the published `Scene1/WiFi` and `Scene1-part2/WiFi` arrays, available to the notebook via `xrf55_preprocessed.tar.zst` or the matching extracted directory in the shared datasets folder.
- OPERAnet requires the UWB2 CSVs used by RF-CRATE. The notebook fetches the pinned RF-CRATE author code and prepares a separate Linux x86_64 Python 3.8 / PyTorch 2.1 CUDA environment for both training runs.
- FallDar requires publisher-authorized raw DAT files in `dat/`. Its capture ID labels ship with OctoSense.

## Find the generated outputs

The batch saves its status in `MyDrive/OctoSense-results/batch_run_status.json` and completed notebook copies in `executed_notebooks/`. Each dataset notebook prints its report location at the end of training. Paired reports are under the dataset's `paired_ae/` directory.

RF-CRATE writes its comparison to `MyDrive/OctoSense-results/operanet/rfcrate_uwb2/<run_id>/summary.json`. The semantic-check notebook prints its report path in Cell 5.
