# OctoSense artifact evaluation

**December 19 update.** We renamed `00_run_all_free_t4.ipynb` to [`Run_All.ipynb`](./Run_All.ipynb) and added support for local Linux Jupyter alongside Colab. Both entry points are now in `release/artifact-evaluation/colab/` and use [`sensys27-ae-v1`](https://github.com/aiot-lab/OctoSense/tree/sensys27-ae-v1).

**Run All** includes Table 2 and Fig. 9 by default. For just these two results, use [`Table_2_and_Figure_9.ipynb`](./Table_2_and_Figure_9.ipynb). Both notebooks train and count the same [26 current scripts](#hupr-and-lloc) and plot Fig. 9 from that training run.

## Download the data once

Use the complete snapshot of **11 full archives (324.24 GB)**. Follow **Artifact Appendix → Description → How to access → OctoSense on Google Drive**. Use all `.tar.zst` files in `datasets/` except the compact `*_t4_default_*` files.

- **Colab** — Add the shared folder to My Drive as a shortcut named `OctoSense`. The notebooks read `MyDrive/OctoSense/datasets/` and store extracted inputs under `MyDrive/octosense-inputs/`. HuPR training uses the precomputed radar maps in the snapshot.
- **Linux** — Download the 11 files together to `~/octosense-archives/` and keep their names. The notebooks use `~/octosense-inputs/` for extracted data. On first setup for HuPR training, the notebooks fetch the [original ADC captures and annotations](https://huggingface.co/datasets/nirajpkini/HuPR/tree/9524c3b09040f8bd9f307cef9aeb999075be7109) unless the extracted ADC dataset is already present. Allow about 194 GB of additional downloads and 230 GB of extra disk space for HuPR on first use.

Please delete your local and Drive copies of the evaluation data promptly after the review, including extracted and cached files.

## Choose one notebook

| Where you run | Run All (default) | Only Table 2 and Fig. 9 |
| --- | --- | --- |
| [Linux JupyterLab](#run-on-linux) (e.g., 48 GB GPU) | [Run_All.ipynb](./Run_All.ipynb) | [Table_2_and_Figure_9.ipynb](./Table_2_and_Figure_9.ipynb) |
| [Colab with a T4](#run-in-colab) | [Open Run_All.ipynb](https://colab.research.google.com/github/aiot-lab/OctoSense/blob/sensys27-ae-v1/release/artifact-evaluation/colab/Run_All.ipynb) | [Open Table_2_and_Figure_9.ipynb](https://colab.research.google.com/github/aiot-lab/OctoSense/blob/sensys27-ae-v1/release/artifact-evaluation/colab/Table_2_and_Figure_9.ipynb) |

For the full evaluation, keep **Evaluation with training** in Cell 1 of **Run All** and run all cells. This covers Tables 1 and 2, Figs. 9 and 10, RF-CRATE and Wi-Fi switching.

For CPU checks, select **Evaluation without training** in Cell 1. Both scopes in `Run_All.ipynb` check all 11 archives before evaluation.

| Scope | Hardware | Results |
| --- | --- | --- |
| **Evaluation with training** (default) | CUDA GPU | Cell 2 runs the same checks as the CPU option, RF-CRATE and Wi-Fi switching. Cell 3 trains all 13 Table 2 pairs. Cell 4 prints Table 2 and plots Fig. 9. |
| **Evaluation without training** | CPU | Cell 2 displays the ten Table 1 views, shows current and published LLOC for all 13 pairs and runs the 24 Fig. 10 checks. Cells 3 and 4 skip training and plotting. |

For **Table 2 and Fig. 9 only**, run all cells in `Table_2_and_Figure_9.ipynb` on a CUDA GPU. It needs no configuration. Skip it if you already ran the full evaluation.

## Run in Colab

Open the [Colab link for your chosen notebook](#choose-one-notebook) in a fresh runtime. Select **T4 GPU** for training or **CPU** for numerical checks. In `Run_All.ipynb`, check the scope in Cell 1. Choose **Runtime → Run all** and authorize Drive access. Use the PyTorch version provided by Colab. For training, allow space for extracted data in My Drive and about 76 GB of temporary disk space in the Colab runtime for HuPR.

## Run on Linux

Use Git, Python 3.12 and `venv`. Install `zstd` to extract the training archives. The commands below use CUDA 12.8. For CPU-only checks, replace `cu128` with `cpu`. RF-CRATE requires x86-64 Linux and network access on first setup for its separate Python 3.8, PyTorch 2.1.0 and CUDA 12.1 environment.

```sh
git clone --depth 1 --branch sensys27-ae-v1 https://github.com/aiot-lab/OctoSense.git
cd OctoSense
git rev-parse HEAD
python3.12 -m venv ../octosense-env
. ../octosense-env/bin/activate
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -e '.[notebooks]' jupyterlab
python -c "import torch, torchvision; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
export OCTOSENSE_CANDIDATE_ROOT="$PWD"
export PYTHONDONTWRITEBYTECODE=1
WORK=$(mktemp -d "$HOME/octosense-run.XXXXXXXX")
cp release/artifact-evaluation/colab/Run_All.ipynb "$WORK/"
cp release/artifact-evaluation/colab/Table_2_and_Figure_9.ipynb "$WORK/"
cd "$WORK"
python -m jupyter lab Run_All.ipynb
```

The last command opens `Run_All.ipynb`. For CPU checks, set `RUN_SCOPE = "Evaluation without training"` in Cell 1. For Table 2 and Fig. 9 alone, replace the last command with `python -m jupyter lab Table_2_and_Figure_9.ipynb`. In JupyterLab, choose **Run → Run All Cells**.

These commands create working copies so saving results leaves the checkout unchanged. With the environment and all six Table 2 datasets in place, the paired notebook runs offline on Linux.

HuPR setup reuses extracted ADC data in `~/octosense-inputs/hupr/`. Otherwise, it checks `~/octosense-archives/hupr/` for the original ZIP files under `radar/` and the annotation files under `annotations/`, then downloads any missing files.

Both notebooks honor `OCTOSENSE_DRIVE_DATASET_ROOT` (archives) and `OCTOSENSE_ORIGINAL_DATASET_ROOT` (parent of the six input directories) if set before launching Jupyter.

## Read the results

The page numbers refer to the camera-ready paper. In `table2.csv`, each implementation has its own row. Compare the two `full_score` values for each pair. In the displayed table, these appear side by side under **Final evaluation**.

| Paper location | Notebook output | What to check |
| --- | --- | --- |
| **Table 1**, p. 7, upper left · Datasets curated in OctoSense | Run All, Cell 2 | Expand the ten dataset views. Each shows ten sample metadata records for the selected modality and task. A view can cover part of the paper’s dataset total. |
| **Table 2**, p. 8, top · Overall performance with and without OctoSense | Run All, Cell 2 for LLOC. Either notebook, Cell 4 for `table2.md` and `table2.csv` | Read each pair as **without / with OctoSense**. Compare [Current LLOC and Published LLOC](#hupr-and-lloc) (`lloc` and `paper_lloc` in the CSV), first-batch time, mean epoch time and peak GPU memory. Expect similar **Final evaluation** scores within each row. |
| **Fig. 9**, p. 8, left · Training loss curves | Either notebook, Cell 4 · `wifi-gait-loss.png` and `.pdf` | On WiFi Gait, compare (a) STFNet and (b) RFNet separately. Within each panel, the two curves should be close and generally decrease over their common epochs. `training-loss.csv` contains the measured losses. |
| **Fig. 10**, p. 8, right · Example of operator-axis misuse | Run All, Cell 2 | S4 checks for a missing axis. All 24 synthetic errors should be detected before training. |
| **§5, Published Work Reproduction**, p. 7, right · RF-CRATE | Run All, Cell 2 · OPERAnet UWB2 | Check the completed epochs (up to 100 per path) and prediction agreement on 144 examples. The original run scored 96/144 on both paths with identical predictions. |
| **Supplementary demo** · Wi-Fi switching | Run All, Cell 2 | Check the three dataset and model combinations, each trained for three epochs. This demo has no numbered paper figure. |

Under `OctoSense-results/` in your Linux home or My Drive, use the path printed by the notebook.

| Run | Output |
| --- | --- |
| Evaluation with training | `run-all/recorded/batches/<batch-id>/results.html` after Cell 4. Training files are under `table2/<run-id>/` beside the report. |
| Evaluation without training | `without-training/batches/<batch-id>/results.html` after Cell 2 |
| Table 2 and Fig. 9 only | `original-table2/<run-id>/` after Cell 4 |

## Table 2 and Fig. 9

Both notebooks override the default `epochs` in the [protocol files](../pairs/_neutral/protocol/) with the same [training plan](../tools/table2_training.py). WiFi Gait/STFNet and WiFi Gait/RFNet train for up to 50 and 20 epochs per arm, respectively, with independent early stopping. Each of the other 11 pairs trains for three epochs per arm. Rerunning Cell 4 redraws the results without retraining.

- **Timing.** Mean epoch time and the **3-epoch score** use epochs 1–3. Peak memory covers the whole run. For Widar3/RFNet and WiFi Gait/RFNet, the batch size is 32 on a 48 GB GPU. On a T4 or any GPU with less than 20 GiB of memory, both notebooks automatically use 16 for these two pairs. Treat these reduced-batch runs as execution checks.
- **HuPR.** Each HuPR row identifies its input. Use the Linux raw ADC path to compare timings with Table 2.

### Hardware and runtime

- **Linux · raw HuPR ADC.** On an RTX 4090 and a Xeon Gold 5418Y (PyTorch 2.10.0, CUDA 12.8), the epoch times in Table 2 add up to about **10 h 34 min** for 13 pairs at three epochs per arm. The four HuPR pairs account for **7 h 12 min** of that total, including conversion from raw ADC to radar maps during training.
- **Colab T4 · precomputed HuPR maps.** Both notebooks use precomputed maps to save CPU time. Our two earlier **Full suite + fast** runs (PyTorch 2.14.1, CUDA 13.0) used sample subsets and took about **2 h 1 min** each.

We have not measured the total runtime of the current **Evaluation with training**, which uses full splits and longer WiFi Gait runs.

Two runs with the same seed on the shared RTX 4090 server gave identical evaluation scores. Mean training time per epoch varied by −13% to +16% without OctoSense and −12% to +12% with OctoSense.

## HuPR and LLOC

**Current LLOC** measures the 26 [training scripts](../pairs/) used by both notebooks. **Published LLOC** gives the camera-ready Table 2 values stored under `paper` in the [protocol files](../pairs/_neutral/protocol/).

For Widar3/STFNet, the earlier protocol listed **159 / 16**. The paper reports **112 / 15** and the current scripts measure **126 / 17**. For HuPR/UniTS, the earlier **146.06 s** per epoch without OctoSense used preloaded radar maps. Table 2 reports **2,626.12 / 2,403.91 s** per epoch with raw ADC.

We adapted all 26 scripts to the current dataset layout. Following the OctoSense redesign, we also migrated the 13 OctoSense scripts to the new training API. Both implementations in each pair use the same initial weights and data splits.

The [counter](../tools/count_lloc.py) counts workflow calls in the Python syntax tree. It excludes orchestration, shared evaluation code, model definitions and framework internals. For HuPR, it includes both input paths and counts [`_hupr_reference.py`](../pairs/_hupr_reference.py) once per baseline.

Run either command from the repository root.

**Compare the current and published LLOC for all 13 pairs**

```sh
python release/artifact-evaluation/tools/count_lloc.py --all
```

**Reproduce the published LLOC from the [archived Table 2 scripts](../reference/table2-original/)**

```sh
(cd release/artifact-evaluation/reference/table2-original &&
  python release/artifact-evaluation/tools/count_lloc.py --all)
```

Each entry is **without / with OctoSense**. Click a current count to inspect its script. Change is current minus published.

| Dataset / model | Current LLOC | Published LLOC | Change |
| --- | ---: | ---: | ---: |
| Widar3 / STFNet | [126](../pairs/widar3_stfnet/without_octosense.py) / [17](../pairs/widar3_stfnet/with_octosense.py) | 112 / 15 | +14 / +2 |
| Widar3 / RFNet | [126](../pairs/widar3_rfnet/without_octosense.py) / [17](../pairs/widar3_rfnet/with_octosense.py) | 112 / 15 | +14 / +2 |
| Widar3 / UniTS | [126](../pairs/widar3_units/without_octosense.py) / [17](../pairs/widar3_units/with_octosense.py) | 112 / 15 | +14 / +2 |
| WiFi Gait / STFNet | [110](../pairs/widargait_stfnet/without_octosense.py) / [18](../pairs/widargait_stfnet/with_octosense.py) | 97 / 15 | +13 / +3 |
| WiFi Gait / RFNet | [110](../pairs/widargait_rfnet/without_octosense.py) / [18](../pairs/widargait_rfnet/with_octosense.py) | 97 / 15 | +13 / +3 |
| WiFi Gait / UniTS | [110](../pairs/widargait_units/without_octosense.py) / [18](../pairs/widargait_units/with_octosense.py) | 97 / 15 | +13 / +3 |
| MM-Fi / ResNet18 | [69](../pairs/mmfi_wifi_resnet18/without_octosense.py) / [12](../pairs/mmfi_wifi_resnet18/with_octosense.py) | 63 / 10 | +6 / +2 |
| XRF55 / ResNet18 | [63](../pairs/xrf55_wifi_resnet18/without_octosense.py) / [12](../pairs/xrf55_wifi_resnet18/with_octosense.py) | 58 / 10 | +5 / +2 |
| OctoNet / ResNet18 | [98](../pairs/octonet_mmwave_resnet18/without_octosense.py) / [15](../pairs/octonet_mmwave_resnet18/with_octosense.py) | 93 / 13 | +5 / +2 |
| HuPR / ResNet18 | [146](../pairs/hupr_resnet18/without_octosense.py) / [22](../pairs/hupr_resnet18/with_octosense.py) | 109 / 12 | +37 / +10 |
| HuPR / STFNet | [147](../pairs/hupr_stfnet/without_octosense.py) / [22](../pairs/hupr_stfnet/with_octosense.py) | 106 / 13 | +41 / +9 |
| HuPR / RFNet | [145](../pairs/hupr_rfnet/without_octosense.py) / [22](../pairs/hupr_rfnet/with_octosense.py) | 108 / 12 | +37 / +10 |
| HuPR / UniTS | [145](../pairs/hupr_units/without_octosense.py) / [22](../pairs/hupr_units/with_octosense.py) | 108 / 13 | +37 / +9 |

## Prepare all inputs

| Dataset | Snapshot archive | Input |
| --- | --- | --- |
| OctoNet | `octonet.tar.zst` | mmWave point clouds for activity recognition |
| Widar3 | `widar3.tar.zst` | Wi-Fi CSI and gesture labels |
| WiFi Gait | `widargait.tar.zst` | Wi-Fi CSI and subject identities |
| MM-Fi | `mmfi.tar.zst` | Wi-Fi CSI amplitude and action labels |
| XRF55 | `xrf55.tar.zst`, `xrf55_scene1_wifi_features.tar.zst` | Raw Wi-Fi CSI in the first archive. Table 2 uses the precomputed Wi-Fi features from both parts of Scene 1 in the second archive. |
| HuPR | `hupr.tar.zst` | The archive contains pose annotations and precomputed radar maps for Colab. Linux training automatically downloads horizontal and vertical ADC captures and annotations separately. |
| OPERAnet | `operanet.tar.zst` | UWB channel impulse responses, including UWB2 for RF-CRATE |
| CSI-Bench | `csi_bench.tar.zst` | Wi-Fi CSI for human activity recognition |
| SignFi | `signfi.tar.zst` | Wi-Fi CSI for sign recognition |
| FallDar | `falldar.tar.zst` | Wi-Fi CSI for fall detection |

## Archiving

After the artifact passes evaluation, we plan to archive the evaluated code, including `release/artifact-evaluation/`, on Zenodo and provide a DOI. The archive will contain public links to third-party datasets and exclude their data files.
