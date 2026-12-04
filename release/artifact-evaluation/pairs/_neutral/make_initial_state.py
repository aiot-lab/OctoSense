"""Generate neutral initial model weights from ``pairs/_reference_models/``.

This module MUST NEVER import ``octosense`` or ``demo``.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import re
import sys
import warnings
from contextlib import contextmanager
from pathlib import Path
from types import ModuleType
from typing import Any

import torch

if __package__ in {None, ""}:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    import harness  # type: ignore[no-redef]
else:
    from . import harness

REFERENCE_MODELS_DIR = harness.PAIRS_DIR / "_reference_models"
_WEIGHT_NORM_WARNING = (
    "`torch.nn.utils.weight_norm` is deprecated "
    "in favor of `torch.nn.utils.parametrizations.weight_norm`."
)


@contextmanager
def _cli_initialization_warnings(pair_key: str):
    """Quiet only RFNet's initialization deprecation, respecting explicit -W options."""
    with warnings.catch_warnings():
        if pair_key.endswith("_rfnet"):
            warnings.filterwarnings(
                "ignore",
                message=re.escape(_WEIGHT_NORM_WARNING) + "$",
                category=FutureWarning,
                module=r"torch\.nn\.utils\.weight_norm$",
                # Earlier user/library policies retain their original precedence.
                append=True,
            )
        yield


def _load_reference_module(module_name: str) -> ModuleType:
    if str(harness.PAIRS_DIR) not in sys.path:
        sys.path.insert(0, str(harness.PAIRS_DIR))
    module_path = REFERENCE_MODELS_DIR / f"{module_name}.py"
    if not module_path.is_file():
        raise FileNotFoundError(
            f"Reference model module '{module_name}' not found at {module_path}"
        )
    full_name = f"_ae_reference_models_{module_name}"
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to create module spec for {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def build_reference_model(protocol: dict[str, Any]) -> torch.nn.Module:
    """Instantiate the neutral reference model declared in a protocol JSON."""
    ref_spec = protocol["reference_model"]
    module = _load_reference_module(str(ref_spec["module"]))
    factory_name = str(ref_spec["factory"])
    factory = getattr(module, factory_name, None)
    if not callable(factory):
        raise AttributeError(
            f"Reference module '{ref_spec['module']}' does not expose callable '{factory_name}'"
        )
    kwargs = dict(ref_spec.get("kwargs") or {})
    model = factory(**kwargs)
    if not isinstance(model, torch.nn.Module):
        raise TypeError(f"Reference factory '{factory_name}' did not return an nn.Module")
    return model


def generate_initial_state(
    pair_key: str,
    output_path: str | Path,
    *,
    seed: int | None = None,
) -> dict[str, Any]:
    """Create and save pure tensor initial weights for ``pair_key``."""
    protocol, protocol_sha = harness.load_protocol(pair_key)
    resolved_seed = int(protocol["seed"] if seed is None else seed)
    harness.set_determinism(resolved_seed)
    model = build_reference_model(protocol)
    state_dict = {key: value.detach().cpu() for key, value in model.state_dict().items()}
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state_dict, out)
    digest = harness.state_digest(state_dict)
    return {
        "pair_key": pair_key,
        "protocol_sha256": protocol_sha,
        "seed": resolved_seed,
        "output": str(out),
        "initial_state_sha256": digest,
        "num_keys": len(state_dict),
        "num_params": int(sum(param.numel() for param in model.parameters())),
    }


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair", required=True, help="Pair key (e.g. octonet_mmwave_resnet18)")
    parser.add_argument("--output", type=Path, required=True, help="Output .pt file path")
    parser.add_argument("--seed", type=int, default=None, help="Override protocol seed")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    with _cli_initialization_warnings(args.pair):
        summary = generate_initial_state(args.pair, args.output, seed=args.seed)
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
