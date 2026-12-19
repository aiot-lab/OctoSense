"""Collect loss from the current training loops, once per optimizer step."""

from __future__ import annotations

import json
import math
import os
import runpy
import sys
from pathlib import Path

WINDOW = 3


def training_locals(filename, function):
    # A post-step hook runs inside PyTorch. Restrict observation to the exact
    # training frame, never to a criterion call in validation or test.
    frame = sys._getframe(1)
    while frame is not None:
        code = frame.f_code
        if code.co_filename == filename and code.co_name == function:
            return frame.f_locals
        frame = frame.f_back
    raise RuntimeError("No matching training loop for this optimizer step")


def window_evaluator(ctx, framework, protocol, weights):
    """Keep the epoch-three checkpoint on CPU. Test it only after training ends."""
    model = ctx["model"]
    split = protocol["primary_metric_split"]
    loader = ctx["loaders"][split]
    if framework:
        objective = ctx["objective"]
        device = ctx["dev"]

        def score():
            metrics = objective.evaluate(model, loader, split, device)
            return metrics[f"{split}_{protocol['primary_metric']}"]
    else:
        evaluate = ctx["evaluate"]
        device = ctx["device"]
        params = (ctx["bones"],) if "bones" in ctx else (
            (ctx["loss_params"],) if "loss_params" in ctx else ()
        )

        def score():
            result = evaluate(model, loader, device, *params)
            return result[1] if isinstance(result, tuple) else result

    def measure():
        model.load_state_dict(weights, strict=True)
        return float(score())

    return measure


def run(script, output, protocol):
    framework = script.stem == "with_octosense"
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    if not framework:
        from _neutral import forbid_octosense

        forbid_octosense.install()
    import torch
    from torch.optim.optimizer import register_optimizer_step_post_hook

    if framework:
        source = (
            Path(__file__).resolve().parents[3]
            / "src/octosense/pipelines/execution/component_train.py"
        )
        objective = "batch_loss"
    else:
        source, objective = script, "loss"
    filename = str(source)
    function = "train" if framework else "<module>"
    rows = []
    batch_losses = []
    sizes = []
    measure_window = None
    cap = int(sys.argv[sys.argv.index("--epochs") + 1])
    best = protocol["checkpoint"] == "best"

    def observe(optimizer, args, kwargs):
        nonlocal measure_window
        ctx = training_locals(filename, function)
        loss = ctx[objective]
        if loss.ndim != 0 or not ctx["model"].training:
            raise ValueError("Expected one scalar objective per training step")
        epoch = len(rows) + 1
        if epoch == WINDOW + 1 and not sizes and best:
            # Both training loops replace best_state with a new
            # CPU clone after validation. Later epochs do not mutate this copy.
            if ctx["best_state"] is None:
                raise ValueError("No validation-selected checkpoint after three epochs")
            measure_window = window_evaluator(ctx, framework, protocol, ctx["best_state"])
        sizes.append(int(ctx["inputs"].shape[0]))
        batch_losses.append(loss.detach())
        if len(sizes) < len(ctx["loaders"]["train"]):
            return
        if epoch == WINDOW and cap > WINDOW and not best:
            weights = {k: t.detach().cpu().clone() for k, t in ctx["model"].state_dict().items()}
            measure_window = window_evaluator(ctx, framework, protocol, weights)
        # One scalar transfer per epoch, avoiding one CUDA synchronization per step.
        values = torch.stack(batch_losses).cpu().tolist()
        count = sum(sizes)
        avg = math.fsum(x * n for x, n in zip(values, sizes, strict=True)) / count
        if not math.isfinite(avg) or avg < 0:
            raise ValueError(f"Invalid training loss at epoch {epoch}")
        row = dict(epoch=epoch, train_loss=avg, samples=count, batches=len(sizes))
        rows.append(row)
        with (output / "train_loss.jsonl").open("a", encoding="utf-8") as f:
            f.write(json.dumps(row, allow_nan=False) + "\n")
        print(f"Epoch {epoch}/{cap} | train loss {avg:.6f} | {count} samples", flush=True)
        batch_losses.clear()
        sizes.clear()

    handle = register_optimizer_step_post_hook(observe)
    try:
        runpy.run_path(str(script), run_name="__main__")
    finally:
        handle.remove()
    result = json.loads((output / "result.json").read_text())
    if batch_losses or len(rows) != len(result["epoch_times_sec"]) or not rows:
        raise ValueError("Inconsistent optimizer steps and completed epochs")
    window_score = None
    if len(rows) == WINDOW:
        window_score = result["primary_metric_value"]
    elif len(rows) > WINDOW:
        if measure_window is None:
            raise ValueError("Missing three-epoch checkpoint")
        with torch.no_grad():
            window_score = measure_window()
    record = dict(
        pair=result["pair_key"], arm=result["arm"], history=rows, three_epoch_score=window_score
    )
    (output / "history.json").write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    sys.argv.pop(0)
    source = Path(sys.argv[0]).resolve()
    config = source.parents[1] / "_neutral" / "protocol" / f"{source.parent.name}.json"
    dest = Path(sys.argv[sys.argv.index("--output-dir") + 1])
    run(source, dest, json.loads(config.read_text()))
