"""Verify strict state_dict loading and forward parity between reference and OctoSense models.

Lives under ``release/artifact-evaluation/tools/`` (NOT ``pairs/_neutral/``) because
it intentionally imports ``octosense`` to audit parity against the neutral reference model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import torch

AE_ROOT = Path(__file__).resolve().parents[1]
NEUTRAL_DIR = AE_ROOT / "pairs" / "_neutral"


def _load_neutral_module(name: str):
    path = NEUTRAL_DIR / f"{name}.py"
    full_name = f"_ae_tools_neutral_{name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Cannot load neutral module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _extract_output_tensor(output: object, key: str) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, dict):
        value = output.get(key)
        if isinstance(value, torch.Tensor):
            return value
    raise TypeError(f"Parity requires a tensor output or a tensor in field {key!r}")


def check_pair_model_parity(
    pair_key: str,
    *,
    initial_state_path: str | Path | None = None,
    batch_size: int | None = None,
    atol: float = 1e-5,
    rtol: float = 1e-4,
) -> dict[str, Any]:
    """Strict-load neutral state into both models and verify forward equivalence."""
    import octosense as octo

    harness = _load_neutral_module("harness")
    make_initial_state = _load_neutral_module("make_initial_state")

    protocol, protocol_sha = harness.load_protocol(pair_key)
    seed = int(protocol["seed"])
    effective_batch = int(
        protocol.get("parity_batch_size", 2) if batch_size is None else batch_size
    )
    harness.set_determinism(seed)

    ref_model = make_initial_state.build_reference_model(protocol)
    if initial_state_path is not None:
        harness.load_initial_state(ref_model, Path(initial_state_path), seed=seed)
    raw_state = ref_model.state_dict()
    prefix = protocol["state_dict_prefix"]
    mapped_state = harness.apply_prefix(raw_state, prefix)

    with_spec = protocol["with_model"]
    with_model = octo.models.load(with_spec["id"], **with_spec["overrides"])
    with_model.load_state_dict(mapped_state, strict=True)

    ref_params = int(sum(p.numel() for p in ref_model.parameters()))
    with_params = int(sum(p.numel() for p in with_model.parameters()))
    if ref_params != with_params:
        raise AssertionError(
            f"Parameter count mismatch for {pair_key}: ref={ref_params}, with={with_params}"
        )

    input_shape = tuple(int(dim) for dim in protocol["input_shape"])
    harness.set_determinism(seed + 1000)
    sample = torch.randn((effective_batch, *input_shape), dtype=torch.float32)

    ref_model.eval()
    with_model.eval()
    output_key = "joints" if protocol["task_kind"] == "pose" else "logits"
    with torch.no_grad():
        ref_out = _extract_output_tensor(ref_model(sample), output_key)
        with_out = _extract_output_tensor(with_model(sample), output_key)

    if tuple(ref_out.shape) != tuple(with_out.shape):
        raise AssertionError(
            f"Output shape mismatch for {pair_key}: ref={tuple(ref_out.shape)}, "
            f"with={tuple(with_out.shape)}"
        )
    max_abs_diff = float((ref_out - with_out).abs().max().item())
    if not torch.allclose(ref_out, with_out, atol=atol, rtol=rtol):
        raise AssertionError(
            f"Forward parity failed for {pair_key}: max_abs_diff={max_abs_diff:.3e} > atol={atol}"
        )

    return {
        "pair_key": pair_key,
        "protocol_sha256": protocol_sha,
        "initial_state_sha256": harness.state_digest(raw_state),
        "state_dict_prefix": prefix,
        "strict_load": True,
        "num_params": ref_params,
        "batch_size": effective_batch,
        "input_shape": list(input_shape),
        "output_shape": list(ref_out.shape),
        "max_abs_diff": max_abs_diff,
        "atol": float(atol),
        "passed": True,
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pair", help="Pair key to audit")
    group.add_argument("--all", action="store_true", help="Audit all 13 pairs")
    parser.add_argument("--initial-state", type=Path, default=None, help="Optional neutral .pt")
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override synthetic batch size (defaults to protocol parity_batch_size or 2)",
    )
    parser.add_argument("--atol", type=float, default=1e-5, help="Absolute tolerance")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.all:
        harness = _load_neutral_module("harness")
        reports = [
            check_pair_model_parity(
                key,
                batch_size=args.batch_size,
                atol=args.atol,
            )
            for key in harness.list_protocol_keys()
        ]
        payload: dict[str, Any] = {
            "total_pairs": len(reports),
            "passed_pairs": sum(1 for r in reports if r["passed"]),
            "pairs": reports,
        }
    else:
        payload = check_pair_model_parity(
            args.pair,
            initial_state_path=args.initial_state,
            batch_size=args.batch_size,
            atol=args.atol,
        )
    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(payload, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
    print(json.dumps(payload, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
