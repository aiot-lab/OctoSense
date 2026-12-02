"""CLI for dataset inspection."""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TypedDict

from octosense import datasets
from octosense.core.describe import DescribeNode


class _LoadOptions(TypedDict, total=False):
    task: str
    representation: str
    sensor: str


def inspect_dataset(
    dataset_id: str,
    *,
    modalities: Sequence[str] | None = None,
    variant: str | None = None,
    split_scheme: str | None = None,
    task: str | None = None,
    representation: str | None = None,
    sensor: str | None = None,
    path: str | Path | None = None,
    split: str | None = None,
) -> dict[str, object]:
    """Load a dataset view and summarize its structure without indexing samples.

    Args:
        dataset_id (str): Canonical dataset identifier.
        modalities (Sequence[str], optional): Modalities passed to the dataset loader.
        variant (str, optional): Dataset variant selection.
        split_scheme (str, optional): Dataset partitioning scheme applied via ``view.split(...)``.
        task (str, optional): Dataset-local task identifier.
        representation (str, optional): Signal representation selector.
        sensor (str, optional): Hardware sensor selector.
        path (str or Path, optional): Dataset root override.
        split (str, optional): Named split selected from the loaded view.

    Returns:
        dict[str, object]: Selection fields, view type, sample count, and an optional
            serialized description tree. Loading may read dataset metadata or
            indexes according to the dataset implementation; no sample is requested.
    """
    load_kwargs: _LoadOptions = {}
    if task is not None:
        load_kwargs["task"] = task
    if representation is not None:
        load_kwargs["representation"] = representation
    if sensor is not None:
        load_kwargs["sensor"] = sensor
    view = datasets.load(
        dataset_id, modalities=modalities, variant=variant, path=path, **load_kwargs
    )
    if split_scheme is not None:
        normalized_scheme = str(split_scheme).strip()
        if not normalized_scheme:
            raise ValueError("split_scheme must be a non-empty string when provided")
        split_scheme = normalized_scheme
    if split is not None:
        if split_scheme is not None:
            try:
                splits = view.split(split_scheme)
            except KeyError as exc:
                raise ValueError(
                    f"Invalid split scheme {split_scheme!r} for dataset {dataset_id!r}: {exc}"
                ) from exc
            if split not in splits:
                available = ", ".join(sorted(splits)) or "<none>"
                raise KeyError(
                    f"Split '{split}' is not available under scheme {split_scheme!r}. "
                    f"Available: {available}"
                )
            view = splits[split]
        else:
            view = view.get_split(split)
    elif split_scheme is not None:
        try:
            splits = view.split(split_scheme)
        except KeyError as exc:
            raise ValueError(
                f"Invalid split scheme {split_scheme!r} for dataset {dataset_id!r}: {exc}"
            ) from exc
        if not isinstance(splits, Mapping) or not splits:
            raise ValueError(
                f"Split scheme {split_scheme!r} produced no splits for dataset {dataset_id!r}"
            )
    resolved_modalities = list(getattr(view, "modalities", ())) or (
        list(modalities) if modalities is not None else []
    )
    payload: dict[str, object] = {
        "dataset_id": dataset_id,
        "modalities": resolved_modalities,
        "variant": variant,
        "split_scheme": split_scheme,
        "task": task,
        "representation": representation,
        "sensor": sensor,
        "path": str(path) if path is not None else None,
        "split": split,
        "view_type": type(view).__name__,
        "sample_count": len(view),
    }
    describe = getattr(view, "describe_tree", None)
    if callable(describe):
        payload["describe_tree"] = describe().to_dict()
    return payload


def _render_text_payload(payload: dict[str, object]) -> str:
    modalities = payload["modalities"]
    if not isinstance(modalities, list) or not all(isinstance(item, str) for item in modalities):
        raise ValueError("Dataset inspection modalities must be a list of strings")
    lines = [
        f"dataset_id: {payload['dataset_id']}",
        f"modalities: {', '.join(modalities)}",
        f"variant: {payload['variant'] or '-'}",
        f"split_scheme: {payload['split_scheme'] or '-'}",
        f"task: {payload['task'] or '-'}",
        f"representation: {payload['representation'] or '-'}",
        f"sensor: {payload['sensor'] or '-'}",
        f"path: {payload['path'] or '-'}",
        f"split: {payload['split'] or '-'}",
        f"view_type: {payload['view_type']}",
        f"sample_count: {payload['sample_count']}",
    ]
    describe_tree = payload.get("describe_tree")
    if isinstance(describe_tree, dict):
        lines.extend(
            [
                "describe_tree:",
                DescribeNode.from_dict(describe_tree).render(),
            ]
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    """Parse dataset-inspection options and print a text or JSON summary.

    Args:
        argv (Sequence[str], optional): Arguments excluding the executable;
            ``None`` reads process arguments.

    Returns:
        int: Zero after inspection. Dataset-loading failures propagate.

    Raises:
        SystemExit: If required options or argument values are invalid.
    """
    parser = argparse.ArgumentParser(description="Inspect a canonical dataset bundle")
    parser.add_argument("--dataset-id", required=True, help="Canonical dataset identifier")
    parser.add_argument(
        "--modalities",
        nargs="+",
        default=None,
        help="Optional modality list passed through datasets.load(...)",
    )
    parser.add_argument("--variant", default=None, help="Canonical dataset variant")
    parser.add_argument(
        "--split-scheme", default=None, help="Dataset split scheme applied via view.split(...)"
    )
    parser.add_argument("--task", default=None, help="Canonical dataset task identifier")
    parser.add_argument(
        "--representation", default=None, help="Optional signal representation selector"
    )
    parser.add_argument("--sensor", default=None, help="Optional hardware sensor selector")
    parser.add_argument("--path", default=None, help="Optional dataset root override")
    parser.add_argument(
        "--split", default=None, help="Optional split to materialize via view.split(...)"
    )
    parser.add_argument("--format", choices=["text", "json"], default="text")
    args = parser.parse_args(list(argv) if argv is not None else None)

    payload = inspect_dataset(
        args.dataset_id,
        modalities=args.modalities,
        variant=args.variant,
        split_scheme=args.split_scheme,
        task=args.task,
        representation=args.representation,
        sensor=args.sensor,
        path=args.path,
        split=args.split,
    )
    if args.format == "json":
        print(json.dumps(payload, indent=2, sort_keys=True))
    else:
        print(_render_text_payload(payload))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
