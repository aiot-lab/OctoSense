"""CLI for transform contract checks."""

from __future__ import annotations

import argparse
import importlib
import inspect
import json
import sys
from collections.abc import Callable, Sequence
from typing import Any

from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import ensure_operator_registry_bootstrapped
from octosense.transforms.ops.axis import AxisNormalize
from octosense.transforms.ops.einops import Rearrange, Reduce, Repeat
from octosense.transforms.ops.temporal import AssumeNominalRate, ButterworthFilter, ResampleTime

_TRANSFORM_FACTORIES: dict[str, Callable[[], BaseTransform]] = {
    "AssumeNominalRate": lambda: AssumeNominalRate(axis_name="time", rate_hz=100.0),
    "AxisNormalize": lambda: AxisNormalize(axis_name="time", method="l2"),
    "ButterworthFilter": lambda: ButterworthFilter(cutoff_hz=10.0),
    "Rearrange": lambda: Rearrange("batch time subc -> batch (time subc)"),
    "Reduce": lambda: Reduce("batch time subc -> batch time", reduction="mean"),
    "Repeat": lambda: Repeat("batch time subc -> batch time subc rx", rx=1),
    "ResampleTime": lambda: ResampleTime(axis_name="time", rate_hz=100.0),
}


def _bootstrap_transform_registry() -> tuple[str, ...]:
    try:
        ensure_operator_registry_bootstrapped()
    except Exception as exc:  # pragma: no cover - defensive
        return (f"octosense.transforms.core.registry: {exc}",)
    return ()


def _has_required_init_args(transform_cls: type[BaseTransform]) -> bool:
    sig = inspect.signature(transform_cls)
    for param in sig.parameters.values():
        if param.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
            continue
        if param.default is inspect.Parameter.empty:
            return True
    return False


def _instantiate_transform(
    name: str,
    transform_cls: type[BaseTransform],
) -> tuple[BaseTransform | None, str | None]:
    factory = _TRANSFORM_FACTORIES.get(name)
    if factory is not None:
        return factory(), None
    if _has_required_init_args(transform_cls):
        return None, f"Skipped (requires init args): {name}"
    try:
        return transform_cls(), None
    except Exception as exc:  # pragma: no cover - defensive
        return None, str(exc)


def check_contracts() -> dict[str, Any]:
    """Discover registered transform classes and inspect constructible axis contracts.

    Returns:
        dict[str, Any]: Total, passed, runtime_only, failed, skipped, and error entries.
            Discovery imports transform modules and may update their registry;
            constructible classes are instantiated, but forward processing is not run.
            Runtime-only operators are reported separately under ``runtime_only`` rather
            than counted as statically verified ``passed`` contracts. Required-argument
            classes that cannot be constructed may be skipped.
    """
    from octosense.transforms.core import registry as transform_registry

    results: dict[str, Any] = {
        "total_transforms": 0,
        "passed": 0,
        "runtime_only": 0,
        "failed": 0,
        "skipped": 0,
        "errors": [],
    }
    errors = results["errors"]
    assert isinstance(errors, list)

    for error in _bootstrap_transform_registry():
        results["failed"] = int(results["failed"]) + 1
        errors.append({"transform": "<bootstrap>", "error": error})

    snapshot = transform_registry.get_registry_snapshot()
    operator_names = sorted(snapshot.operators)
    results["total_transforms"] = len(operator_names)
    if not operator_names:
        results["failed"] = int(results["failed"]) + 1
        errors.append(
            {
                "transform": "<registry>",
                "error": "No transforms registered after bootstrap; contract discovery is broken.",
            }
        )
        return results

    for name in operator_names:
        obj = snapshot.classes.get(name)
        if not isinstance(obj, type):
            results["failed"] = int(results["failed"]) + 1
            errors.append(
                {
                    "transform": name,
                    "error": "Registered transform class missing from class registry",
                }
            )
            continue

        operator_info = snapshot.operators[name]
        if operator_info.runtime_only:
            results["runtime_only"] = int(results["runtime_only"]) + 1
            continue

        if not issubclass(obj, BaseTransform) or obj is BaseTransform:
            results["failed"] = int(results["failed"]) + 1
            errors.append(
                {"transform": name, "error": "Registered class is not a concrete BaseTransform"}
            )
            continue
        instance, err = _instantiate_transform(name, obj)
        if instance is None:
            if err and err.startswith("Skipped"):
                results["skipped"] = int(results["skipped"]) + 1
                continue
            results["failed"] = int(results["failed"]) + 1
            errors.append({"transform": name, "error": err or "Failed to instantiate transform"})
            continue
        try:
            input_contract = instance.input_contract
            output_contract = instance.output_contract
            if input_contract and output_contract:
                results["passed"] = int(results["passed"]) + 1
            else:
                results["failed"] = int(results["failed"]) + 1
                errors.append(
                    {"transform": name, "error": "Missing input_contract or output_contract"}
                )
        except Exception as exc:
            results["failed"] = int(results["failed"]) + 1
            errors.append({"transform": name, "error": str(exc)})
    return results


def check_schema_registry() -> dict[str, Any]:
    """Validate the canonical IO semantic vocabularies, reader catalog, and sidecar bundles.

    Returns:
        dict[str, Any]: Active schema version, checked modality, reader, and sidecar
            bundle counts, and a list of contract error mappings (empty when all pass).
    """
    from octosense.io.readers._base import CanonicalReader
    from octosense.io.readers._catalog import iter_reader_catalog
    from octosense.io.readers._sidecars import load_reader_definition_bundle
    from octosense.io.semantics.vocabulary import (
        SUPPORTED_MODALITIES,
        get_schema_version,
        load_semantic_bundle,
    )

    errors: list[dict[str, str]] = []
    schema_version = get_schema_version()
    if not isinstance(schema_version, str) or not schema_version.strip():
        errors.append({"family": "<semantics>", "error": "IO schema version must be non-empty"})

    for modality in SUPPORTED_MODALITIES:
        try:
            bundle = load_semantic_bundle(modality)
        except Exception as exc:
            errors.append({"family": f"semantics/{modality}", "error": str(exc)})
            continue
        if not bundle.get("semantic_registry"):
            errors.append(
                {
                    "family": f"semantics/{modality}",
                    "error": "Semantic vocabulary declares no entries",
                }
            )

    try:
        catalog_entries = iter_reader_catalog()
    except Exception as exc:
        errors.append({"family": "<readers>", "error": f"Failed to load reader catalog: {exc}"})
        catalog_entries = ()
    else:
        if not catalog_entries:
            errors.append({"family": "<readers>", "error": "No IO readers discovered in catalog"})

    seen_reader_ids: dict[str, str] = {}
    bundles_checked = 0
    for entry in catalog_entries:
        descriptor = entry.descriptor
        reader_id = entry.reader_id
        if descriptor.reader_id != reader_id:
            errors.append(
                {
                    "family": reader_id,
                    "error": (
                        f"Catalog reader_id mismatch: key {reader_id!r} != "
                        f"descriptor {descriptor.reader_id!r}"
                    ),
                }
            )
            continue
        if descriptor.modality not in SUPPORTED_MODALITIES:
            errors.append(
                {
                    "family": reader_id,
                    "error": (
                        f"Unsupported reader modality {descriptor.modality!r}; "
                        f"expected one of {SUPPORTED_MODALITIES}"
                    ),
                }
            )
            continue
        existing_path = seen_reader_ids.get(reader_id)
        if existing_path is not None:
            errors.append(
                {
                    "family": reader_id,
                    "error": (
                        f"Duplicate catalog reader_id {reader_id!r}: "
                        f"{existing_path} and {descriptor.package_root}"
                    ),
                }
            )
            continue
        seen_reader_ids[reader_id] = str(descriptor.package_root or descriptor.import_path)
        try:
            module = importlib.import_module(descriptor.reader_module)
            reader_cls = getattr(module, descriptor.reader_class)
        except Exception as exc:
            errors.append(
                {
                    "family": reader_id,
                    "error": f"Failed to import {descriptor.import_path}: {exc}",
                }
            )
            continue
        if not isinstance(reader_cls, type) or not issubclass(reader_cls, CanonicalReader):
            errors.append(
                {
                    "family": reader_id,
                    "error": f"{descriptor.import_path} is not a CanonicalReader subclass",
                }
            )
            continue
        try:
            resolved_id = reader_cls.descriptor().reader_id
        except Exception as exc:
            errors.append(
                {
                    "family": reader_id,
                    "error": f"Failed to resolve descriptor for {descriptor.import_path}: {exc}",
                }
            )
            continue
        if resolved_id != reader_id:
            errors.append(
                {
                    "family": reader_id,
                    "error": (
                        f"Reader class descriptor mismatch: {resolved_id!r} != {reader_id!r}"
                    ),
                }
            )
            continue
        package_root = descriptor.package_root
        if package_root is None:
            errors.append(
                {
                    "family": reader_id,
                    "error": "Reader catalog entry is missing package_root for sidecar validation",
                }
            )
            continue
        bundles_checked += 1
        try:
            reader_bundle = load_reader_definition_bundle(
                descriptor.modality,
                descriptor.device_family,
            )
        except Exception as exc:
            errors.append(
                {
                    "family": reader_id,
                    "error": f"Invalid reader definition bundle: {exc}",
                }
            )
            continue
        if reader_bundle.reader_id != reader_id:
            errors.append(
                {
                    "family": reader_id,
                    "error": (
                        f"Reader bundle id mismatch: {reader_bundle.reader_id!r} != {reader_id!r}"
                    ),
                }
            )

    return {
        "schema_version": schema_version,
        "modalities_checked": len(SUPPORTED_MODALITIES),
        "readers_checked": len(catalog_entries),
        "bundles_checked": bundles_checked,
        "errors": errors,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build module-scope and output-format options for contract inspection."""
    parser = argparse.ArgumentParser(
        description="Validate canonical transform contracts and IO schema registry"
    )
    parser.add_argument(
        "--module",
        choices=["all", "transforms", "io"],
        default="all",
        help="Scope the contract check to one canonical owner module",
    )
    parser.add_argument("--format", choices=["text", "json"], default="text", help="Output format")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the selected contract checks and print their text or JSON summary.

    Args:
        argv (Sequence[str], optional): CLI arguments; ``None`` uses process arguments.

    Returns:
        int: One when reported checks fail, otherwise zero. Discovery can import and
            instantiate registered operators, but does not execute their forward paths.

    Raises:
        SystemExit: If CLI options are invalid.
    """
    parser = build_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    payload: dict[str, Any] = {}
    contract_results: dict[str, Any] | None = None
    registry_results: dict[str, Any] | None = None

    if args.module in {"all", "transforms"}:
        contract_results = check_contracts()
        payload["contracts"] = contract_results
    if args.module in {"all", "io"}:
        registry_results = check_schema_registry()
        payload["registry"] = registry_results

    total_errors = 0
    if contract_results is not None:
        total_errors += int(contract_results["failed"])
    if registry_results is not None:
        total_errors += len(registry_results["errors"])

    if args.format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
        return 1 if total_errors > 0 else 0

    print("=" * 60)
    print("OctoSense Contract Check")
    print("=" * 60)
    print()
    if contract_results is not None:
        print("Checking transform contracts...")
    if registry_results is not None:
        print("Checking IO schema registry...")
    if contract_results is not None:
        print("\nTransform Contracts:")
        print(f"  Total: {contract_results['total_transforms']}")
        print(f"  Passed: {contract_results['passed']}")
        if "runtime_only" in contract_results:
            print(f"  Runtime-only: {contract_results['runtime_only']}")
        print(f"  Skipped: {contract_results['skipped']}")
        print(f"  Failed: {contract_results['failed']}")
        errors = contract_results["errors"]
        assert isinstance(errors, list)
        if errors:
            print("\n  Errors:")
            for error in errors:
                print(f"    - {error['transform']}: {error['error']}")
    if registry_results is not None:
        print("\nSchema Registry:")
        print(f"  Schema version: {registry_results['schema_version']}")
        if "modalities_checked" in registry_results:
            print(f"  Modalities checked: {registry_results['modalities_checked']}")
        if "readers_checked" in registry_results:
            print(f"  Readers checked: {registry_results['readers_checked']}")
        if "bundles_checked" in registry_results:
            print(f"  Bundles checked: {registry_results['bundles_checked']}")
        registry_errors = registry_results["errors"]
        assert isinstance(registry_errors, list)
        if registry_errors:
            print("\n  Errors:")
            for error in registry_errors:
                print(f"    - {error['family']}: {error['error']}")

    print()
    print("=" * 60)
    if total_errors > 0:
        print(f"FAILED: {total_errors} errors found")
        return 1
    print("PASSED: All checks successful")
    return 0


if __name__ == "__main__":
    sys.exit(main())
