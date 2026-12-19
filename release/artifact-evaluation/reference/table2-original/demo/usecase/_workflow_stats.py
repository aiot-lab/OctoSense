"""Demo-local workflow stats helpers.

These counters are used by demo/report artifact writers and intentionally stay
out of benchmark provenance ownership.
"""

from __future__ import annotations

import ast
from collections.abc import Iterable
from pathlib import Path
from typing import Any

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


def _resolve_unique_paths(paths: Iterable[str | Path]) -> list[Path]:
    resolved: dict[Path, None] = {}
    for candidate in paths:
        path = Path(candidate).expanduser()
        if not path.exists():
            continue
        resolved[path.resolve()] = None
    return list(resolved)


def _count_any(source: str, needles: tuple[str, ...]) -> int:
    return sum(source.count(needle) for needle in needles)


def _count_physical_lloc(source: str) -> int:
    return sum(
        1
        for line in source.splitlines()
        if line.strip() and not line.lstrip().startswith("#")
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
        is_orchestration_callee = (
            callee in ORCHESTRATION_CALLEES
            or any(callee.endswith(suffix) for suffix in ORCHESTRATION_CALLEE_SUFFIXES)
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
    return sum(
        isinstance(node, ast.stmt) and id(node) not in docstrings for node in ast.walk(tree)
    )


def build_workflow_stats(paths: Iterable[str | Path]) -> dict[str, Any]:
    script_paths = _resolve_unique_paths(paths)
    sources = [path.read_text(encoding="utf-8") for path in script_paths]
    joined = "\n".join(sources)
    payload: dict[str, Any] = {
        "loc": sum(len(source.splitlines()) for source in sources),
        "physical_lloc": sum(_count_physical_lloc(source) for source in sources),
        "lloc": sum(
            _count_logical_call_lloc(source, filename=str(path))
            for path, source in zip(script_paths, sources, strict=True)
        ),
        "lloc_definition": (
            "Logical Line of Code counts AST call sites once per logical call, "
            "ignores physical line wrapping, and excludes "
            "CLI/artifact/logging/type/builtin orchestration."
        ),
        "lloc_ast_rule_version": "comparison-ast-call-sites-v4",
        "ast_statement_lloc": sum(
            _count_ast_statement_lloc(source, filename=str(path))
            for path, source in zip(script_paths, sources, strict=True)
        ),
        "ast_statement_rule_version": "python-ast-statements-v1",
        "ast_statement_definition": (
            "Counts Python ast.stmt nodes across supplied files, excluding only the first "
            "true docstring expression in module, class, and function bodies. "
            "This is an AST statement count, not physical line count."
        ),
        "lloc_inclusion_rule": (
            "Only the explicitly supplied comparison entry and owned helper paths are included; "
            "unmodified third-party source is excluded for both styles."
        ),
        "lloc_included_files": [str(path) for path in script_paths],
        "lloc_excluded_files": [],
        "axis_index_mentions": _count_any(
            joined,
            (
                "axis_name=",
                "axis=",
                "new_axis=",
                "height_axis=",
                "width_axis=",
            ),
        ),
        "permute_calls": _count_any(joined, ("np.transpose(", ".permute(", ".transpose(")),
        "reshape_calls": _count_any(joined, (".reshape(", "reshape(")),
        "stft_calls": _count_any(joined, ("torch.stft(", ".stft(", "stft(", "fft(")),
        "sequential_mentions": _count_any(joined, ("Sequential(", ".compose(")),
        "numpy_calls": _count_any(joined, ("np.", "numpy.")),
        "helper_imports": _count_any(joined, ("from demo.usecase", "import demo.usecase")),
        "script_files_touched_for_variant": len(script_paths),
        "script_paths": [str(path) for path in script_paths],
    }
    if script_paths:
        payload["script_path"] = str(script_paths[0])
    return payload


__all__ = ["build_workflow_stats"]
