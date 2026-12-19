"""Run a Table 2 selection once and display only measurements from this session."""

from __future__ import annotations

import csv
import math
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from pathlib import Path
from queue import SimpleQueue
from uuid import uuid4

from original_inputs import original_inputs
from run_original_table2 import AE, ARMS, PAIR_KEYS, protocol_for, run_pair

GAIT = {"widargait_stfnet": 50, "widargait_rfnet": 20}
DATASETS = {
    "widargait": "WiFi Gait",
    "widar3": "Widar3",
    "mmfi": "MM-Fi",
    "xrf55": "XRF55",
    "octonet": "OctoNet",
    "hupr": "HuPR",
}
MODELS = {"stfnet": "STFNet", "rfnet": "RFNet", "resnet18": "ResNet18", "units": "UniTS"}


def label(key):
    parts = key.split("_")
    return f"{DATASETS[parts[0]]} / {MODELS[parts[-1]]}"


def plan(selection, epochs=0):
    """Zero chooses the Table 2 window with optional extended WiFi Gait curves."""
    if selection == "all":
        pairs = list(PAIR_KEYS)
    elif selection == "widargait_both":
        pairs = list(GAIT)
    elif selection in PAIR_KEYS:
        pairs = [selection]
    else:
        raise ValueError(f"Unknown Table 2 selection: {selection}")
    if epochs < 0:
        raise ValueError("Use EPOCHS = 0 for automatic budgets or a positive upper limit.")
    return {key: epochs or (GAIT.get(key, 3) if len(pairs) > 1 else 3) for key in pairs}


def _batch_size(key, requested, low_memory):
    if not requested and low_memory and key in ("widar3_rfnet", "widargait_rfnet"):
        return 16
    return requested or protocol_for(key)["batch_size"]


def show_plan(budgets, batch_size, workers):
    """Print the actual settings for both entry points before training."""
    import torch
    from original_inputs import SPLITS

    if not torch.cuda.is_available():
        raise RuntimeError("Select a CUDA GPU and restart the notebook.")
    low_memory = torch.cuda.get_device_properties(0).total_memory < 20 * 1024**3
    print(f"GPU {torch.cuda.get_device_name()} · workers {workers}")
    for key, cap in budgets.items():
        ref = protocol_for(key)
        counts, _ = SPLITS[ref["dataset"]]
        batch = _batch_size(key, batch_size, low_memory)
        note = " (reduced batch, execution check only)" if batch != ref["batch_size"] else ""
        print(f"{label(key)} · seed {ref['seed']} · up to {cap} epochs per arm · "
              f"batch {batch}{note} · expected splits {counts}")
    return low_memory


def train_selection(
    *, budgets, data_root, results_dir, archive_dir, workers, batch_size, digest, low_memory=False,
    hupr_source="raw_adc", hupr_maps=None,
):
    if hupr_source not in {"raw_adc", "radar_map"}:
        raise ValueError(f"Unknown HuPR representation: {hupr_source}")
    groups = dict.fromkeys(key.split("_")[0] for key in budgets)
    use_maps = "hupr" in groups and hupr_source == "radar_map"
    if use_maps != (hupr_maps is not None):
        raise ValueError("HuPR input does not match the selected environment. Rerun setup.")
    if use_maps:
        from hupr_colab_inputs import archive_identity

        if (not (hupr_maps.path / "annotations").is_dir()
                or hupr_maps.source_identity != archive_identity(hupr_maps.archive)):
            raise ValueError("HuPR map inputs changed after setup. Rerun setup.")
    multiple = len(groups) > 1
    if multiple and not data_root:
        raise ValueError("For all 13 pairs, supply the parent of the six full dataset roots.")
    base = Path(data_root).expanduser().resolve() if data_root else None
    roots = {}
    for dataset in groups:
        if dataset == "hupr" and use_maps:
            continue
        path = (base / dataset) if multiple else base
        if multiple and dataset == "xrf55" and not path.exists():
            path = base / "xrf55-all"
        roots[dataset] = str(path) if path else ""
    jobs = int(os.environ.get("OCTOSENSE_ORIGINAL_JOBS", "1"))
    if not 1 <= jobs <= len(budgets):
        raise ValueError("Choose between one worker GPU and one GPU per selected pair.")
    devices = [None]
    if jobs > 1:
        devices = [x.strip() for x in os.getenv("CUDA_VISIBLE_DEVICES", "").split(",") if x.strip()]
        if len(devices) != jobs or len(set(devices)) != jobs:
            raise ValueError("Set CUDA_VISIBLE_DEVICES to one distinct GPU per job.")
    slots = SimpleQueue()
    for device in devices:
        slots.put(device)
    output = results_dir / uuid4().hex
    if output.resolve().is_relative_to(AE):
        raise ValueError("Choose a results directory outside release/artifact-evaluation.")
    output.mkdir(parents=True)
    print(f"New measurements in {output}", flush=True)
    completed = {}
    with ExitStack() as stack:
        # Validate every input before training. Extract a shared Drive archive only once.
        inputs = {
            ds: stack.enter_context(original_inputs(ds, path, archive_dir=archive_dir))
            for ds, path in roots.items()
        }
        if use_maps:
            inputs["hupr"] = hupr_maps.path

        def train(key):
            gpu = slots.get()
            try:
                print(f"{label(key)} · up to {budgets[key]} epochs per arm", flush=True)
                return run_pair(
                    pair=key,
                    data_root=inputs[key.split("_")[0]],
                    results_dir=output,
                    epochs=budgets[key],
                    workers=workers,
                    batch_size=_batch_size(key, batch_size, low_memory),
                    gpu=gpu,
                    hupr_map_archive=(
                        hupr_maps.archive if use_maps and key.startswith("hupr_") else None
                    ),
                )
            finally:
                slots.put(gpu)

        def accept(row):
            if row["candidate_sha256"] != digest:
                raise RuntimeError("The training source changed. Restart the kernel.")
            key = row["pair"]
            if key.startswith("hupr_") and row["input_representation"] != hupr_source:
                raise RuntimeError("HuPR result does not match the selected input representation.")
            completed[key] = row
            print(f"[{len(completed)}/{len(budgets)}] {label(key)} finished", flush=True)
            if len(budgets) > 2 and key in GAIT and GAIT.keys() <= completed.keys():
                plot_losses({k: completed[k] for k in GAIT}, output / "wifi-gait-loss")

        if jobs == 1:
            for key in budgets:
                accept(train(key))
        else:
            # A pair stays on the same device. Each arm runs in a fresh process.
            # Schedule longer jobs first using only the published Table 2 timing estimates.
            def cost(key):
                paper = protocol_for(key)["paper"]
                return budgets[key] * (paper["epoch_wo"] + paper["epoch_w"])

            queue = sorted(budgets, key=cost, reverse=True)
            pool = ThreadPoolExecutor(max_workers=jobs)
            try:
                for future in as_completed([pool.submit(train, k) for k in queue]):
                    accept(future.result())
            finally:
                pool.shutdown(wait=True, cancel_futures=True)
    return {key: completed[key] for key in budgets}, output


def plot_losses(results, target):
    """Use unmodified, sample-weighted training losses. Each arm has its own epoch axis."""
    from matplotlib import rc_context
    from matplotlib.figure import Figure
    from matplotlib.ticker import MaxNLocator

    n = len(results)
    cols = min(n, 2 if n < 5 else 3)
    rows = math.ceil(n / cols)
    with rc_context({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "font.size": 11}):
        fig = Figure(figsize=(5.55 * cols, 3.85 * rows + 0.6))
        axes = fig.subplots(rows, cols, squeeze=False).ravel()
        fig.subplots_adjust(
            left=0.76 / (5.55 * cols),
            right=0.974,
            bottom=0.6 / (3.85 * rows + 0.6),
            top=1 - 1.05 / (3.85 * rows + 0.6),
            wspace=0.28,
            hspace=0.6,
        )
        for i, (ax, (key, run)) in enumerate(zip(axes, results.items(), strict=False)):
            longest = 0
            for arm, color, marker, style, name in zip(
                ARMS,
                ("#144f80", "#cb4b16"),
                ("o", "s"),
                ("-", "--"),
                ("Without OctoSense", "With OctoSense"),
                strict=True,
            ):
                record = run["arms"][arm]
                losses = record["train_loss"]
                if not losses or len(losses) != len(record["epoch_times_sec"]):
                    raise ValueError(f"Incomplete training history for {key}/{arm}")
                longest = max(longest, len(losses))
                spaced = max(1, len(losses) // 8)
                ax.plot(
                    range(1, len(losses) + 1),
                    losses,
                    label=name,
                    color=color,
                    linestyle=style,
                    lw=2,
                    marker=marker,
                    ms=5.4 if marker == "o" else 3.8,
                    mfc="white",
                    mew=1.3,
                    markevery=(0 if marker == "o" else spaced // 2, spaced),
                )
            prefix = f"({chr(97 + i)})  " if n == 2 else ""
            ax.set_title(prefix + label(key), fontsize=12.5, loc="left", pad=10, weight="bold")
            ax.set_xlabel("Epoch")
            ax.set_ylabel("Training loss")
            ax.grid(axis="y", color="#d9e1e7", lw=0.8)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["bottom", "left"]].set_color("#748594")
            ax.margins(x=0.035, y=0.10)
            if longest <= 7:
                ax.set_xticks(range(1, longest + 1))
            else:
                ax.xaxis.set_major_locator(MaxNLocator(integer=True, nbins=6, prune="lower"))
                ticks = [int(x) for x in ax.get_xticks() if 1 < x < longest - max(1, longest / 15)]
                ax.set_xticks([1, *ticks, longest])
        for extra in axes[n:]:
            extra.remove()
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="upper center",
            ncols=2,
            frameon=False,
            handlelength=3,
            columnspacing=2.4,
            borderaxespad=0.65,
        )
        for ext in ("png", "pdf"):
            fig.savefig(target.with_suffix("." + ext), facecolor="white", dpi=190)


def _score(value, metric):
    if value is None:
        return "—"
    return f"{value:.2%}" if metric == "accuracy" else f"{value:.4f}"


def report(results, output):
    """Build a paired table, per-epoch CSV and loss chart without invoking a trainer."""
    from IPython.display import Image, Markdown, display

    if not results:
        raise RuntimeError("Run the Table 2 training cell first.")
    headers = [
        "Dataset / model", "Current LLOC", "Published LLOC",
        "First batch (s)", "Mean epoch (s)", "Peak (GiB)",
        "Epochs run", "Metric", "3-epoch score", "Final evaluation",
    ]
    rows = []
    table = [
        "### Table 2 · Overall performance with and without OctoSense (p. 8)",
        "Each pair lists **without / with OctoSense**. "
        "Mean epoch time and the 3-epoch score use epochs 1–3. "
        "Peak memory covers the whole run. Final evaluation uses the checkpoint "
        "selected over all completed epochs. Lower MPJPE is better. "
        "Current LLOC counts the training scripts in `pairs/`, including the HuPR baseline helper. "
        "Published LLOC comes from camera-ready Table 2.",
        "",
        "| " + " | ".join(headers) + " |",
        "|:--|--:|--:|--:|--:|--:|--:|:--|--:|--:|",
    ]
    flags = []
    with (
        (output / "training-loss.csv").open("w", newline="") as loss_file,
        (output / "table2.csv").open("w", newline="") as table_file,
    ):
        trace, stats = csv.writer(loss_file), csv.writer(table_file)
        trace.writerow(("pair", "arm", "epoch", "train_loss", "samples", "seconds"))
        stats.writerow(
            (
                "pair",
                "arm",
                "lloc",
                "paper_lloc",
                "first_batch_sec",
                "first_three_mean_epoch_sec",
                "full_peak_gib",
                "primary_metric",
                "split",
                "first_three_score",
                "full_score",
                "epochs_completed",
                "epochs_requested",
                "batch_size",
                "seed",
                "has_table2_window",
                "input_representation",
            )
        )
        for key, run in results.items():
            fields = []
            metrics = {
                (run["arms"][a]["primary_metric"], run["arms"][a]["primary_metric_split"])
                for a in ARMS
            }
            if len(metrics) != 1:
                raise ValueError(f"{key}: the two arms must use the same metric and split")
            metric, split = metrics.pop()
            metric_label = {
                ("accuracy", "test"): "Test accuracy",
                ("accuracy", "val"): "Validation accuracy",
                ("mpjpe", "test"): "Test MPJPE",
            }[metric, split]
            for arm in ARMS:
                row = run["arms"][arm]
                prefix = row.get("first_three", {})
                for epoch, (loss, seconds) in enumerate(
                    zip(row["train_loss"], row["epoch_times_sec"], strict=True), 1
                ):
                    trace.writerow((key, arm, epoch, loss, row["train_samples_per_epoch"], seconds))
                stats.writerow(
                    (
                        key,
                        arm,
                        run["lloc"][arm],
                        run["paper_lloc"][arm],
                        row["first_batch_sec"],
                        prefix.get("mean_epoch_sec"),
                        row["peak_memory_gb"],
                        row["primary_metric"],
                        row["primary_metric_split"],
                        prefix.get("primary_metric_value"),
                        row["primary_metric_value"],
                        row["epochs_completed"],
                        row["epochs"],
                        row["batch_size"],
                        row["seed"],
                        run["has_table2_window"],
                        run["input_representation"],
                    )
                )
                fields.append(
                    [
                        str(run["lloc"][arm]),
                        str(run["paper_lloc"][arm]),
                        f"{row['first_batch_sec']:.2f}",
                        f"{prefix['mean_epoch_sec']:.2f}" if prefix else "—",
                        f"{row['peak_memory_gb']:.2f}" if row["peak_memory_gb"] is not None else "—",
                        str(row["epochs_completed"]),
                        _score(prefix.get("primary_metric_value"), metric),
                        _score(row["primary_metric_value"], metric),
                    ]
                )
                print(
                    f"{key} · {arm} · train loss "
                    f"{row['train_loss'][0]:.5f} → {row['train_loss'][-1]:.5f} "
                    f"· {row['epochs_completed']} epochs · "
                    f"{row['train_samples_per_epoch']} samples/epoch"
                )
            paired = [" / ".join(items) for items in zip(*fields, strict=True)]
            row_label = label(key)
            if key.startswith("hupr_"):
                source = "radar maps" if run["input_representation"] == "radar_map" else "raw ADC"
                row_label += f" ({source})"
            rows.append([row_label, *paired[:-2], metric_label, *paired[-2:]])
            table.append("| " + " | ".join(rows[-1]) + " |")
            if not run["has_table2_window"] and run["input_representation"] != "radar_map":
                flags.append(label(key))
    if any(run["input_representation"] == "radar_map" for run in results.values()):
        table += [
            "",
            "HuPR uses precomputed radar maps in Colab. For the paper's raw ADC timing, "
            "run these comparisons on Linux.",
        ]
    if flags:
        table += [
            "",
            "Execution check only (split, batch or epoch budget differs) — " + ", ".join(flags),
        ]
    markdown = "\n".join(table) + "\n"
    (output / "table2.md").write_text(markdown, encoding="utf-8")
    display(Markdown(markdown))
    target = output / ("wifi-gait-loss" if set(results) == set(GAIT) else "training-loss")
    plot_losses(results, target)
    paths = [target]
    if len(results) > 2 and GAIT.keys() <= results.keys():
        gait_path = output / "wifi-gait-loss"
        # The early preview may have been moved while other rows trained.
        # Rebuild the display from the same in-memory results as the CSV.
        plot_losses({key: results[key] for key in GAIT}, gait_path)
        paths.insert(0, gait_path)
    for path in paths:
        if path.name == "wifi-gait-loss":
            display(Markdown("### Fig. 9 · WiFi Gait training loss (p. 8, left)\n"
                             "Compare the two curves over their common epochs in each panel."))
        display(
            Image(filename=str(path.with_suffix(".png")), width=1100 if len(results) > 1 else 570)
        )
    print(f"Tables, curves and per-arm measurements saved to {output}")
    return headers, rows, flags
