"""Estimate a shared batch size for comparisons in individual dataset notebooks.

Run_All and Table_2_and_Figure_9 use the RFNet rule in table2_training.py."""

import json
import math
from functools import lru_cache
from pathlib import Path

_PROTOCOLS = Path(__file__).resolve().parents[1] / "pairs" / "_neutral" / "protocol"
_GAIT_GIB_PER_SAMPLE = {
    "widargait_rfnet": 0.64,
    "widargait_units": 0.29,
    "widargait_stfnet": 0.11,
}
_HEADROOM_GIB = 2.0
_MIN_BATCH_SIZE = 2


@lru_cache(maxsize=None)
def _gib_per_sample(pair):
    if pair in _GAIT_GIB_PER_SAMPLE:
        return _GAIT_GIB_PER_SAMPLE[pair]
    protocol = json.loads((_PROTOCOLS / f"{pair}.json").read_text())
    peak = max(protocol["paper"]["mem_w"], protocol["paper"]["mem_wo"])
    return 1.15 * peak / protocol["batch_size"]


def required_free_gib(pair, batch_size):
    return _gib_per_sample(pair) * batch_size + _HEADROOM_GIB


def choose_paired_batch(pair, requested_batch, free_bytes, *, total_bytes=None, allow_reduction=True):
    if type(requested_batch) is not int or requested_batch < _MIN_BATCH_SIZE:
        raise ValueError("The paired batch size must be an integer of at least two")
    free_gib = free_bytes / 1024**3
    if not math.isfinite(free_gib) or free_gib < 0:
        raise ValueError("CUDA available memory must be finite and nonnegative")
    # UniTS's FFT workspace can outgrow the free-memory estimate on 16 GB cards.
    workspace_cap = (16 if allow_reduction and pair == "widargait_units"
                     and total_bytes is not None and total_bytes < 20 * 1024**3
                     else requested_batch)
    batch = min(requested_batch, workspace_cap)
    fixed_slots = pair.endswith("_stfnet")
    while (allow_reduction and not fixed_slots and batch > _MIN_BATCH_SIZE
           and required_free_gib(pair, batch) > free_gib):
        batch = max(_MIN_BATCH_SIZE, batch // 2)
    needed = required_free_gib(pair, batch)
    if needed > free_gib:
        detail = ("STFNet uses fixed training batch slots." if fixed_slots else
                  "The full protocol keeps its requested batch size." if not allow_reduction else
                  "The minimum batch needs more free memory.")
        raise RuntimeError(
            f"{pair} needs an estimated {needed:.2f} GiB free for batch {batch}; "
            f"{free_gib:.2f} GiB is available. {detail}"
        )
    return {
        "requested_batch_size": requested_batch, "batch_size": batch,
        "free_gib_at_selection": free_gib, "estimated_required_free_gib": needed,
        "reason": ("available_gpu_memory" if batch < min(requested_batch, workspace_cap)
                   else "model_workspace" if batch < requested_batch else "requested_batch_fits"),
        "reduced": batch != requested_batch, "full_protocol": not allow_reduction,
    }


def check_paired_memory(pair, budget, free_bytes):
    free_gib = free_bytes / 1024**3
    needed = budget["estimated_required_free_gib"]
    if free_gib < needed:
        raise RuntimeError(
            f"{pair} GPU availability changed after batch selection. "
            f"Both routes use batch {budget['batch_size']}, needing an estimated "
            f"{needed:.2f} GiB free; {free_gib:.2f} GiB is available. "
            "Completed route reports are saved."
        )


def print_run_plan(protocols, datasets, epochs, free_bytes, subset, *, total_bytes=None):
    """Print start-of-run estimates; each pair checks actual memory again on entry."""
    for path in sorted(protocols.glob("*.json")):
        cfg = json.loads(path.read_text())
        dataset, key = cfg["dataset"], cfg["pair_key"]
        if dataset not in datasets:
            continue
        cap = subset(dataset)
        selection = ", ".join(f"{s}≤{n}" for s, n in cap.items() if s in cfg["split"].get("splits", ("train", "val", "test")))
        try:
            budget = choose_paired_batch(key, cfg["batch_size"], free_bytes, total_bytes=total_bytes)
            decision = f"batch {cfg['batch_size']} → {budget['batch_size']}"
        except RuntimeError as exc:
            decision = f"blocked at current availability · {exc}"
        print(f"Table 2 · {key} · {epochs or cfg['epochs']} epochs · {decision} · "
              f"{selection or 'all split samples'}", flush=True)
