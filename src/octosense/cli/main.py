"""Unified command-line entrypoint for OctoSense."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Sequence

_SUBCOMMAND_MODULES: dict[str, str] = {
    "inspect-dataset": "octosense.cli.inspect_dataset",
    "export-spec": "octosense.cli.export_spec",
    "check-contracts": "octosense.cli.check_contracts",
}


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level OctoSense CLI parser."""
    parser = argparse.ArgumentParser(
        prog="octosense",
        description="OctoSense command-line interface",
    )
    parser.add_argument(
        "command",
        choices=tuple(_SUBCOMMAND_MODULES),
        help="Subcommand to run",
    )
    parser.add_argument(
        "args",
        nargs=argparse.REMAINDER,
        help="Arguments forwarded to the selected subcommand",
    )
    return parser


def _dispatch(command: str, args: Sequence[str]) -> int:
    module_name = _SUBCOMMAND_MODULES[command]
    module = importlib.import_module(module_name)
    return int(module.main(list(args)))


def main(argv: Sequence[str] | None = None) -> int:
    """Dispatch an OctoSense CLI subcommand."""
    raw = list(argv) if argv is not None else sys.argv[1:]
    if raw and raw[0] in _SUBCOMMAND_MODULES:
        return _dispatch(raw[0], raw[1:])
    parser = build_parser()
    parsed = parser.parse_args(raw)
    return _dispatch(parsed.command, list(parsed.args))


if __name__ == "__main__":
    raise SystemExit(main())
