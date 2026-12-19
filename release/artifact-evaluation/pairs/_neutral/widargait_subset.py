"""Restore the sample IDs for the standalone WidarGait fast preset."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

MANIFEST_NAME = "t4_subset.json"


def load_manifest(root, *, seed, active, caps):
    root = Path(root).resolve()
    path = root / MANIFEST_NAME
    if not path.is_file():
        return None
    if not active:
        raise ValueError("The compact WidarGait archive is for free_t4_fast only. Use widargait.tar.zst for the full evaluation.")
    manifest = json.loads(path.read_text())
    if (manifest.get("version") != 1 or manifest.get("dataset") != "widargait"
            or manifest.get("seed") != seed or manifest.get("caps") != caps):
        raise ValueError("WidarGait compact manifest profile or seed differs")
    protocol = json.loads((Path(__file__).parent / "protocol/widargait_stfnet.json").read_text())["split"]
    if manifest.get("split_protocol") != protocol:
        raise ValueError("WidarGait compact split protocol differs")
    expected = {}
    for row in manifest["files"]:
        relative = Path(row["path"])
        source = root / relative
        if relative.is_absolute() or ".." in relative.parts or not str(relative).startswith("CSI/"):
            raise ValueError("Unsafe WidarGait compact member")
        if (row["sample_id"] in expected or source.is_symlink() or not source.is_file()
                or not source.resolve().is_relative_to(root)):
            raise ValueError("Duplicate or missing WidarGait compact member")
        if source.stat().st_size != row["size"] or row["size"] <= 0:
            raise ValueError("WidarGait compact member size differs")
        with source.open("rb") as handle:
            if hashlib.file_digest(handle, "sha256").hexdigest() != row["sha256"]:
                raise ValueError("WidarGait compact payload checksum differs")
        expected[row["sample_id"]] = row
    paths = {r["path"] for r in expected.values()}
    if len(paths) != len(expected):
        raise ValueError("Duplicate WidarGait compact source path")
    actual = {p.relative_to(root).as_posix() for p in (root / "CSI").rglob("*.dat")}
    if actual != {r["path"] for r in expected.values()}:
        raise ValueError("WidarGait compact population differs")
    selected = []
    if set(manifest["splits"]) != set(caps):
        raise ValueError("WidarGait compact split names differ")
    for name, rows in manifest["splits"].items():
        if len(rows) != caps[name]:
            raise ValueError("WidarGait compact split size differs")
        for row in rows:
            if row["sample_id"] not in expected or row["label"] != expected[row["sample_id"]]["label"]:
                raise ValueError("WidarGait compact split identity or label differs")
            selected.append(row["sample_id"])
    if len(selected) != len(set(selected)) or set(selected) != set(expected):
        raise ValueError("WidarGait compact splits overlap or omit members")
    return manifest


def restore_views(splits, *, seed, active, caps):
    template = next(iter(splits.values()))
    source = getattr(template, "dataset", None)
    if source is None or not hasattr(source, "root"):
        return None
    root = Path(source.root)
    root = root.parent if root.name == "CSI" else root
    manifest = load_manifest(root, seed=seed, active=active, caps=caps)
    if manifest is None:
        return None
    rows = source.metadata_rows()
    positions = {row["sample_id"]: i for i, row in enumerate(rows)}
    expected = {row["sample_id"]: row["label"] for row in manifest["files"]}
    if len(positions) != len(rows) or {r["sample_id"]: int(r["label"]) for r in rows} != expected:
        raise ValueError("WidarGait OctoSense population differs from compact manifest")
    result = {}
    for name, selected in manifest["splits"].items():
        indices = [positions[row["sample_id"]] for row in selected]
        result[name] = type(template)(
            source, indices, dataset_id=template.dataset_id, variant=template.variant,
            split=name, task_id=template.task_id, label_mapping=template.get_label_mapping(),
            target_schema=template.get_target_schema(),
            target_field_bridge=template.get_execution_target_bridge(),
            load_request=template.load_request, metadata_rows=[rows[i] for i in indices],
            sample_describe_tree=template.sample_describe_tree(),
        )
    return result


def restore_reference(splits, *, seed, active, caps):
    from torch.utils.data import Subset

    source = next(iter(splits.values()))
    while isinstance(source, Subset):
        source = source.dataset
    records = getattr(source, "records", [])
    if not records:
        return None
    first = Path(records[0][1]).resolve()
    root = next((p.parent for p in first.parents if p.name == "CSI"), None)
    if root is None:
        return None
    manifest = load_manifest(root, seed=seed, active=active, caps=caps)
    if manifest is None:
        return None
    records = source.records
    positions = {row[0]: i for i, row in enumerate(records)}
    expected = {row["sample_id"]: row["label"] for row in manifest["files"]}
    if len(positions) != len(records) or {r[0]: int(r[2]) for r in records} != expected:
        raise ValueError("WidarGait reference population differs from compact manifest")
    ids = {name: [row["sample_id"] for row in selected] for name, selected in manifest["splits"].items()}
    return {name: Subset(source, [positions[sid] for sid in selected]) for name, selected in ids.items()}, ids
