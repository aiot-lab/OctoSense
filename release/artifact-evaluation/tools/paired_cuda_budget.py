"""Select one CUDA batch budget for both WidarGait comparison routes."""

import math

# Conservative per-sample estimates from the full-data S2 correctness runs.
# Leave room for CUDA context/workspaces and activity from other GPU clients.
_GIB_PER_SAMPLE = {
    "widargait_rfnet": 0.64,
    "widargait_units": 0.29,
    "widargait_stfnet": 0.11,
}
_HEADROOM_GIB = 2.0
_MIN_BATCH_SIZE = 2


def required_free_gib(pair, batch_size):
    return _GIB_PER_SAMPLE[pair] * batch_size + _HEADROOM_GIB


def choose_paired_batch(pair, requested_batch, free_bytes, *, allow_reduction):
    """Return a recorded, common batch choice before either route is launched."""
    if pair not in _GIB_PER_SAMPLE:
        raise ValueError(f"No measured CUDA budget for {pair}")
    if type(requested_batch) is not int or requested_batch < _MIN_BATCH_SIZE:
        raise ValueError("The paired batch size must be an integer of at least two")
    free_gib = free_bytes / 1024**3
    if not math.isfinite(free_gib) or free_gib < 0:
        raise ValueError("CUDA available memory must be finite and nonnegative")
    batch = requested_batch
    while allow_reduction and batch > _MIN_BATCH_SIZE and required_free_gib(pair, batch) > free_gib:
        batch = max(_MIN_BATCH_SIZE, batch // 2)
    needed = required_free_gib(pair, batch)
    if needed > free_gib:
        raise RuntimeError(
            f"{pair} needs an estimated {needed:.2f} GiB free for batch {batch}; "
            f"{free_gib:.2f} GiB is available. Release other GPU runtimes or choose "
            "a GPU with more free memory, then rerun this comparison. "
            + ("The full protocol keeps its requested batch size." if not allow_reduction else "")
        )
    return {
        "requested_batch_size": requested_batch,
        "batch_size": batch,
        "free_gib_at_selection": free_gib,
        "estimated_required_free_gib": needed,
        "reason": "available_gpu_memory" if batch != requested_batch else "requested_batch_fits",
        "reduced": batch != requested_batch,
        "full_protocol": not allow_reduction,
    }


def check_paired_memory(pair, budget, free_bytes):
    """Keep the agreed batch when checking a later route against current memory."""
    free_gib = free_bytes / 1024**3
    needed = budget["estimated_required_free_gib"]
    if free_gib < needed:
        raise RuntimeError(
            f"{pair} GPU availability changed after batch selection. "
            f"Both routes use batch {budget['batch_size']}, needing an estimated "
            f"{needed:.2f} GiB free; {free_gib:.2f} GiB is available. "
            "Release other GPU runtimes or choose a GPU with more free memory, "
            "then rerun the complete comparison. Completed route reports are saved."
        )
