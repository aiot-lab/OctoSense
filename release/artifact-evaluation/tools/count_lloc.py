"""Count workflow LLOC for paired AE arms using the paper's v4 AST call-site rule."""

from __future__ import annotations

import argparse
import ast
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any

AE_ROOT = Path(__file__).resolve().parents[1]
PAIRS_DIR = AE_ROOT / "pairs"
NEUTRAL_DIR = PAIRS_DIR / "_neutral"
LLOC_AST_RULE_VERSION = "comparison-ast-call-sites-v4"

ORCHESTRATION_FUNCTIONS = {
    "build_parser",
    "collect_environment",
    "ensure_output_dir",
    "main",
    "make_result",
    "model_entry_semantics_payload",
    "model_input_contract_payload",
    "peak_memory_mb",
    "pipeline_steps",
    "progress",
    "resolve_device",
    "run_demo",
    "timestamp",
    "workflow_stats",
    "write_json",
}

ORCHESTRATION_CALLEES = {
    "argparse.ArgumentParser",
    "bool",
    "callable",
    "clock.before_evaluation",
    "dataclass",
    "datetime.now",
    "dict",
    "ensure_output_dir",
    "enumerate",
    "FileNotFoundError",
    "finalize_canonical_comparison_run",
    "float",
    "getattr",
    "int",
    "isinstance",
    "json.dumps",
    "len",
    "list",
    "max",
    "min",
    "Path",
    "print",
    "ProfileDefaults",
    "range",
    "read_text",
    "ResolvedProfile",
    "resolve_profile",
    "set",
    "sorted",
    "str",
    "sum",
    "super",
    "time.perf_counter",
    "tuple",
    "TypeError",
    "type",
    "ValueError",
    "workflow_stats",
    "write_json",
}

ORCHESTRATION_CALLEE_SUFFIXES = (
    ".append",
    ".get",
    ".items",
    ".open",
    ".read_text",
    ".resolve",
    ".split",
    ".to_dict",
    ".write_text",
    "append",
    "open",
)


def _load_module(full_name: str, path: Path):
    if full_name in sys.modules:
        return sys.modules[full_name]
    spec = importlib.util.spec_from_file_location(full_name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Failed to load module from {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[full_name] = module
    spec.loader.exec_module(module)
    return module


def _count_physical_lloc(source: str) -> int:
    return sum(
        1 for line in source.splitlines() if line.strip() and not line.lstrip().startswith("#")
    )


def _call_name(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        base = _call_name(node.value)
        return f"{base}.{node.attr}" if base else node.attr
    return ""


class _LogicalCallCounter(ast.NodeVisitor):
    def __init__(self) -> None:
        self.stack: list[str] = []
        self.calls: list[dict[str, object]] = []

    def visit_FunctionDef(self, node: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
        self.visit_FunctionDef(node)

    def visit_Call(self, node: ast.Call) -> None:
        callee = _call_name(node.func)
        owner = self.stack[-1] if self.stack else "<module>"
        is_orchestration_callee = callee in ORCHESTRATION_CALLEES or any(
            callee.endswith(suffix) for suffix in ORCHESTRATION_CALLEE_SUFFIXES
        )
        if owner not in ORCHESTRATION_FUNCTIONS and not is_orchestration_callee:
            self.calls.append({"line": node.lineno, "owner": owner, "callee": callee})
        self.generic_visit(node)


def _count_logical_call_lloc(source: str, *, filename: str = "<unknown>") -> int:
    tree = ast.parse(source, filename=filename)
    counter = _LogicalCallCounter()
    counter.visit(tree)
    return len(counter.calls)


def _is_docstring_expr(node: ast.stmt) -> bool:
    return (
        isinstance(node, ast.Expr)
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    )


def _count_ast_statement_lloc(source: str, *, filename: str = "<unknown>") -> int:
    """Count Python AST statements, excluding only real container docstrings."""
    tree = ast.parse(source, filename=filename)
    docstrings: set[int] = set()
    for container in ast.walk(tree):
        if not isinstance(
            container,
            (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef),
        ):
            continue
        if container.body and _is_docstring_expr(container.body[0]):
            docstrings.add(id(container.body[0]))
    return sum(isinstance(node, ast.stmt) and id(node) not in docstrings for node in ast.walk(tree))


def same_order_of_magnitude(repro: int, paper: int) -> bool:
    """Return True iff ``floor(log10(repro)) == floor(log10(paper))`` for positive counts."""
    if repro <= 0 or paper <= 0:
        return repro == paper
    return math.floor(math.log10(repro)) == math.floor(math.log10(paper))


def count_arm_lloc(arm_path: str | Path) -> dict[str, Any]:
    """Compute v4 AST logical call-site LLOC and physical LOC for a single arm file."""
    path = Path(arm_path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Arm file not found: {path}")
    source = path.read_text(encoding="utf-8")
    return {
        "path": str(path),
        "lloc": _count_logical_call_lloc(source, filename=str(path)),
        "loc": len(source.splitlines()),
        "physical_lloc": _count_physical_lloc(source),
        "ast_statement_lloc": _count_ast_statement_lloc(source, filename=str(path)),
        "lloc_ast_rule_version": LLOC_AST_RULE_VERSION,
    }


def compare_pair_lloc(pair_key: str) -> dict[str, Any]:
    """Compare rewritten pair LLOC against frozen paper Table 3 values."""
    harness = _load_module("_ae_tools_neutral_harness", NEUTRAL_DIR / "harness.py")
    protocol, _ = harness.load_protocol(pair_key)
    paper = protocol["paper"]
    paper_wo = int(paper["lloc_wo"])
    paper_w = int(paper["lloc_w"])

    wo_path = PAIRS_DIR / pair_key / "without_octosense.py"
    w_path = PAIRS_DIR / pair_key / "with_octosense.py"
    if not wo_path.is_file() or not w_path.is_file():
        return {
            "pair_key": pair_key,
            "status": "pending",
            "paper_wo": paper_wo,
            "paper_w": paper_w,
        }

    wo_stats = count_arm_lloc(wo_path)
    w_stats = count_arm_lloc(w_path)
    if protocol["dataset"] == "hupr":
        for stats, helper_name in (
            (wo_stats, "_hupr_reference.py"),
            (w_stats, "_hupr_octosense.py"),
        ):
            helper = count_arm_lloc(PAIRS_DIR / helper_name)
            stats["included_files"] = [stats["path"], helper["path"]]
            for key in ("lloc", "loc", "physical_lloc", "ast_statement_lloc"):
                stats[key] += helper[key]
    if protocol["dataset"] == "widar3":
        helper = count_arm_lloc(PAIRS_DIR / "_widar3_packet_filter.py")
        w_stats["included_files"] = [w_stats["path"], helper["path"]]
        for key in ("lloc", "loc", "physical_lloc", "ast_statement_lloc"):
            w_stats[key] += helper[key]
    repro_wo = wo_stats["lloc"]
    repro_w = w_stats["lloc"]

    paper_reduction = (1.0 - paper_w / paper_wo) * 100.0 if paper_wo > 0 else 0.0
    repro_reduction = (1.0 - repro_w / repro_wo) * 100.0 if repro_wo > 0 else 0.0

    return {
        "pair_key": pair_key,
        "status": "measured",
        "without_octosense": wo_stats,
        "with_octosense": w_stats,
        "paper_wo": paper_wo,
        "paper_w": paper_w,
        "paper_reduction_pct": round(paper_reduction, 2),
        "repro_wo": repro_wo,
        "repro_w": repro_w,
        "repro_reduction_pct": round(repro_reduction, 2),
        "wo_same_order": same_order_of_magnitude(repro_wo, paper_wo),
        "w_same_order": same_order_of_magnitude(repro_w, paper_w),
        "same_order": (
            same_order_of_magnitude(repro_wo, paper_wo)
            and same_order_of_magnitude(repro_w, paper_w)
        ),
        "wo_ratio": round(repro_wo / paper_wo, 3) if paper_wo > 0 else None,
        "w_ratio": round(repro_w / paper_w, 3) if paper_w > 0 else None,
    }


def format_markdown(rows: list[dict[str, Any]]) -> str:
    """Render LLOC comparison rows as a Markdown table."""
    lines = [
        (
            "| Pair | Status | Paper w/o | Repro w/o | w/o Ratio | Paper w/ | Repro w/ "
            "| w/ Ratio | Paper Red. | Repro Red. | Same Order |"
        ),
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for row in rows:
        if row["status"] != "measured":
            lines.append(
                f"| `{row['pair_key']}` | pending | {row['paper_wo']} | - | - | "
                f"{row['paper_w']} | - | - | - | - | - |"
            )
            continue
        lines.append(
            f"| `{row['pair_key']}` | measured | {row['paper_wo']} | {row['repro_wo']} | "
            f"{row['wo_ratio']:.2f}x | {row['paper_w']} | {row['repro_w']} | "
            f"{row['w_ratio']:.2f}x | -{row['paper_reduction_pct']:.2f}% | "
            f"-{row['repro_reduction_pct']:.2f}% | {'YES' if row['same_order'] else 'NO'} |"
        )
    return "\n".join(lines) + "\n"


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--pair", help="Single pair key")
    group.add_argument("--all", action="store_true", help="Measure all 13 pairs")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON output path")
    parser.add_argument("--md-out", type=Path, default=None, help="Optional Markdown output path")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    harness = _load_module("_ae_tools_neutral_harness", NEUTRAL_DIR / "harness.py")
    keys = harness.list_protocol_keys() if args.all else [args.pair]
    rows = [compare_pair_lloc(key) for key in keys]
    payload = {"rule_version": "comparison-ast-call-sites-v4", "pairs": rows}
    md_text = format_markdown(rows)

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    if args.md_out is not None:
        args.md_out.parent.mkdir(parents=True, exist_ok=True)
        args.md_out.write_text(md_text, encoding="utf-8")

    print(json.dumps(payload, indent=2))
    print()
    print(md_text, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
