"""Post-load split engine operating on DatasetView metadata rows."""

from __future__ import annotations

import json
import os
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml

from octosense.datasets.catalog import (
    _builtin_root,
    dataset_cards,
    get_dataset_binding_payload,
    list_dataset_binding_ids,
)
from octosense.datasets.core.builder import stratified_train_val_indices
from octosense.datasets.core.member_fields import MEMBER_FIELD_ALIASES
from octosense.datasets.core.packaged_metadata import read_packaged_split_parquet
from octosense.datasets.views.group_split import GroupSplitPlan, resolve_group_split

if TYPE_CHECKING:
    from octosense.datasets.views.dataset_view import DatasetView


def list_splits(dataset_id: str) -> tuple[str, ...]:
    """Return available split schemes for ``dataset_id`` with ``'all'`` first."""
    sidecars = list_dataset_binding_ids(dataset_id, binding_kind="split_scheme")
    others = tuple(sorted(name for name in sidecars if name != "all"))
    return ("all", *others)


def default_split(dataset_id: str) -> str:
    """Return the split scheme marked ``default: true``, or ``'all'`` if none."""
    defaults: list[str] = []
    for name in list_dataset_binding_ids(dataset_id, binding_kind="split_scheme"):
        payload = get_dataset_binding_payload(
            dataset_id, binding_kind="split_scheme", binding_id=name
        )
        if payload.get("default") is True:
            defaults.append(name)
    if len(defaults) > 1:
        raise ValueError(
            f"Dataset {dataset_id!r} declares multiple default splits: {sorted(defaults)}"
        )
    return defaults[0] if defaults else "all"


def _query_rows(view: DatasetView) -> list[dict[str, Any]]:
    iter_rows = getattr(view, "_iter_query_rows", None)
    if callable(iter_rows):
        return [dict(row) for row in iter_rows()]
    return [dict(row) for row in view.metadata_rows()]


def _normalize_optional_fields(raw: object) -> frozenset[str]:
    if raw is None:
        return frozenset()
    if isinstance(raw, (str, bytes, bytearray)) or not isinstance(raw, Sequence):
        raise TypeError("split 'optional_fields' must be a sequence of field names")
    fields: set[str] = set()
    for item in raw:
        if not isinstance(item, str) or not item.strip():
            raise ValueError(f"split 'optional_fields' entries must be non-empty strings: {item!r}")
        fields.add(item.strip())
    return frozenset(fields)


def _validate_query_row_aliases(
    view: DatasetView,
    rows: list[dict[str, Any]],
    fields_used: Collection[str],
) -> None:
    """Detect canonical/source field conflicts and backfill non-null source aliases."""
    if not fields_used or not view.dataset_id:
        return
    aliases = MEMBER_FIELD_ALIASES.get(view.dataset_id)
    if not aliases:
        return
    field_partners: dict[str, tuple[str, ...]] = {}
    for field in fields_used:
        partners: set[str] = set()
        if field in aliases:
            canonical = aliases[field]
            partners.add(canonical)
            partners.update(src for src, dst in aliases.items() if dst == canonical)
        else:
            partners.update(src for src, dst in aliases.items() if dst == field)
        partners.discard(field)
        if partners:
            field_partners[field] = tuple(sorted(partners))
    if not field_partners:
        return
    source_rows = view.metadata_rows(naming="source")
    if len(source_rows) != len(rows):
        return
    for idx, raw_row in enumerate(source_rows):
        for field, partner_tuple in field_partners.items():
            present_keys = [k for k in (field, *partner_tuple) if k in raw_row]
            if len(present_keys) >= 2:
                first_val = raw_row[present_keys[0]]
                for other_key in present_keys[1:]:
                    other_val = raw_row[other_key]
                    if type(other_val) is not type(first_val) or other_val != first_val:
                        values_desc = {k: raw_row[k] for k in present_keys}
                        raise ValueError(
                            f"Conflicting canonical/source metadata values for split field "
                            f"{field!r} at position {idx}: {values_desc!r}"
                        )
            elif rows[idx].get(field) is None:
                for partner in partner_tuple:
                    if raw_row.get(partner) is not None:
                        rows[idx][field] = raw_row[partner]
                        break


def _matches_where(
    row: Mapping[str, Any],
    where: Mapping[str, Any],
    *,
    optional_fields: Collection[str] = (),
) -> bool:
    """Return True when ``row`` satisfies every criterion in ``where``.

    Required fields must be present and non-null in ``row``. Only fields
    explicitly listed in ``optional_fields`` (for example Widar3 BVP rows
    without ``rx_id`` or offline Parquet rows without ``source_status``) treat
    absent/``None`` values as satisfied. All non-null values are compared after
    ``str()`` normalization.
    """
    for field, allowed in where.items():
        row_value = row.get(field)
        if row_value is None:
            if field in optional_fields:
                continue
            return False
        if isinstance(allowed, (list, tuple, set, frozenset)):
            allowed_strs = {str(v) for v in allowed}
        else:
            allowed_strs = {str(allowed)}
        if str(row_value) not in allowed_strs:
            return False
    return True


def _optional_sample_id_at(view: DatasetView, rows: list[dict[str, Any]], idx: int) -> str | None:
    raw_id = rows[idx].get("sample_id")
    if raw_id is None:
        getter = getattr(view.dataset, "get_sample_id", None)
        if callable(getter):
            raw_id = getter(view.indices[idx])
    if raw_id is None:
        return None
    sample_id = str(raw_id).strip()
    return sample_id or None


def _group_positions_by_sample_id(
    view: DatasetView,
    rows: list[dict[str, Any]],
    positions: Sequence[int],
) -> list[tuple[str | None, list[int]]]:
    grouped: dict[object, tuple[str | None, list[int]]] = {}
    for pos in positions:
        sid = _optional_sample_id_at(view, rows, pos)
        key: object = ("id", sid) if sid is not None else ("pos", pos)
        if key not in grouped:
            grouped[key] = (sid, [pos])
        else:
            grouped[key][1].append(pos)
    return list(grouped.values())


def _partition_positions(
    view: DatasetView,
    rows: list[dict[str, Any]],
    positions: list[int],
    *,
    method: str,
    by: str,
    left_ratio: float,
    seed: int,
) -> tuple[list[int], list[int]]:
    groups = _group_positions_by_sample_id(view, rows, positions)
    rep_positions: list[int] = []
    for sid, group_pos in groups:
        if len(group_pos) > 1:
            values = {rows[p].get(by) for p in group_pos}
            if len(values) > 1:
                raise ValueError(
                    f"Duplicate sample_id {sid!r} has conflicting values for split field "
                    f"{by!r}: {sorted(values, key=str)!r}"
                )
        rep_positions.append(group_pos[0])
    if method == "stratified":
        labels = [int(rows[p][by]) for p in rep_positions]
        left_rel, right_rel = stratified_train_val_indices(
            labels, train_ratio=left_ratio, seed=seed
        )
        left_pos = [pos for idx in left_rel for pos in groups[idx][1]]
        right_pos = [pos for idx in right_rel for pos in groups[idx][1]]
        return left_pos, right_pos
    if method == "group":
        sub_rows = [rows[p] for p in rep_positions]
        result = resolve_group_split(
            sub_rows,
            plan=GroupSplitPlan(fields=(by,), ratio=left_ratio),
        )
        left_pos = [pos for idx in result.left_positions for pos in groups[idx][1]]
        right_pos = [pos for idx in result.right_positions for pos in groups[idx][1]]
        return left_pos, right_pos
    raise ValueError(f"Unsupported split method {method!r}; expected 'stratified' or 'group'")


def _apply_derive(
    view: DatasetView,
    rows: list[dict[str, Any]],
    positions: dict[str, list[int]],
    derive_specs: list[Mapping[str, Any]],
    declared_splits: set[str],
) -> None:
    for entry in derive_specs:
        target = str(entry["split"]).strip()
        source = str(entry["from"]).strip()
        method = str(entry["method"]).strip()
        by = str(entry["by"]).strip()
        ratio = float(entry["ratio"])
        seed = int(entry.get("seed", 41))
        if not 0.0 < ratio < 1.0:
            raise ValueError(f"derive ratio for {target!r} must be between 0 and 1, got {ratio}")
        declared_splits.add(source)
        declared_splits.add(target)
        src_pos = positions.get(source, [])
        if not src_pos:
            raise ValueError(f"Cannot derive split {target!r} from empty split {source!r}")
        keep_pos, take_pos = _partition_positions(
            view,
            rows,
            src_pos,
            method=method,
            by=by,
            left_ratio=1.0 - ratio,
            seed=seed,
        )
        positions[source] = keep_pos
        positions[target] = take_pos


def _sample_id_at(view: DatasetView, rows: list[dict[str, Any]], idx: int) -> str:
    raw_id = rows[idx].get("sample_id")
    if raw_id is None:
        getter = getattr(view.dataset, "get_sample_id", None)
        if not callable(getter):
            raise ValueError(f"Split requires a sample ID at position {idx}")
        raw_id = getter(view.indices[idx])
    sample_id = str(raw_id).strip()
    if not sample_id:
        raise ValueError(f"Split requires a non-empty sample ID at position {idx}")
    return sample_id


def _resolve_active_task(
    view: DatasetView,
    rows: list[dict[str, Any]],
    *,
    available_tasks: Collection[str] = (),
) -> str | None:
    load_request = view.load_request
    if (
        load_request is not None
        and isinstance(load_request.task, str)
        and load_request.task.strip()
    ):
        return load_request.task.strip()
    metadata = view.dataset_metadata
    if metadata is not None:
        meta_task = getattr(metadata, "task", None)
        if isinstance(meta_task, str) and meta_task.strip():
            return meta_task.strip()
        extra = getattr(metadata, "extra", None)
        if isinstance(extra, Mapping):
            extra_task = extra.get("task")
            if isinstance(extra_task, str) and extra_task.strip():
                return extra_task.strip()
    row_tasks = {
        str(row["task"]).strip()
        for row in rows
        if isinstance(row.get("task"), str) and str(row["task"]).strip()
    }
    if len(row_tasks) == 1:
        return next(iter(row_tasks))
    view_task_id = getattr(view, "task_id", None)
    if isinstance(view_task_id, str) and view_task_id.strip():
        tid = view_task_id.strip()
        if not available_tasks or tid in available_tasks:
            return tid
        if view.dataset_id is not None and view.dataset_id in dataset_cards():
            matches = [
                binding_id
                for binding_id in list_dataset_binding_ids(view.dataset_id, binding_kind="task")
                if str(
                    get_dataset_binding_payload(
                        view.dataset_id,
                        binding_kind="task",
                        binding_id=binding_id,
                    ).get("task_id")
                    or ""
                ).strip()
                == tid
                and (not available_tasks or binding_id in available_tasks)
            ]
            if len(matches) == 1:
                return matches[0]
    return None


def _project_ordered_split_lists(
    view: DatasetView,
    rows: list[dict[str, Any]],
    assignment: Mapping[str, Sequence[Any]],
    *,
    declared_splits: set[str],
    positions: dict[str, list[int]],
) -> None:
    positions_by_id: dict[str, list[int]] = {}
    for idx in range(len(rows)):
        positions_by_id.setdefault(_sample_id_at(view, rows, idx), []).append(idx)

    seen_assigned: dict[str, str] = {}
    seen_split_names: set[str] = set()
    for raw_split_name, id_list in assignment.items():
        if not isinstance(raw_split_name, str) or not raw_split_name.strip():
            raise ValueError(f"Split names must be non-empty strings, got {raw_split_name!r}")
        split_name = raw_split_name.strip()
        if split_name in seen_split_names:
            raise ValueError(f"Duplicate split name after normalization: {split_name!r}")
        seen_split_names.add(split_name)
        if not isinstance(id_list, Sequence) or isinstance(id_list, (str, bytes, bytearray)):
            raise TypeError(
                f"Split {split_name!r} membership must be a sequence of sample IDs, "
                f"got {type(id_list)!r}"
            )
        seen_in_split: set[str] = set()
        matched: list[int] = []
        for raw_id in id_list:
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise ValueError(
                    f"Split {split_name!r} sample IDs must be non-empty strings, got {raw_id!r}"
                )
            sample_id = raw_id.strip()
            if sample_id in seen_in_split:
                raise ValueError(f"Split {split_name!r} contains duplicate sample ID {sample_id!r}")
            if sample_id in seen_assigned:
                previous = seen_assigned[sample_id]
                raise ValueError(
                    f"Splits {previous!r} and {split_name!r} overlap on sample ID {sample_id!r}"
                )
            seen_in_split.add(sample_id)
            seen_assigned[sample_id] = split_name
            if sample_id in positions_by_id:
                matched.extend(positions_by_id[sample_id])
        declared_splits.add(split_name)
        positions.setdefault(split_name, []).extend(matched)


def _project_id_to_split_mapping(
    view: DatasetView,
    rows: list[dict[str, Any]],
    assignment: Mapping[str, str],
    *,
    declared_splits: set[str],
    positions: dict[str, list[int]],
) -> None:
    normalized: dict[str, str] = {}
    for raw_sid, raw_split in assignment.items():
        if not isinstance(raw_sid, str) or not raw_sid.strip():
            raise ValueError(f"Sample IDs must be non-empty strings, got {raw_sid!r}")
        if not isinstance(raw_split, str) or not raw_split.strip():
            raise ValueError(
                f"Split name for sample ID {raw_sid!r} must be a non-empty string, "
                f"got {raw_split!r}"
            )
        sid = raw_sid.strip()
        split_name = raw_split.strip()
        if sid in normalized:
            raise ValueError(f"Duplicate sample ID after normalization: {sid!r}")
        normalized[sid] = split_name
        declared_splits.add(split_name)
        positions.setdefault(split_name, [])

    for idx in range(len(rows)):
        sample_id = _sample_id_at(view, rows, idx)
        assigned_split = normalized.get(sample_id)
        if assigned_split is not None:
            positions[assigned_split].append(idx)


def _apply_manifest_rows(
    view: DatasetView,
    rows: list[dict[str, Any]],
    manifest_rows: list[dict[str, str]],
    *,
    scheme_label: str,
    declared_splits: set[str],
    positions: dict[str, list[int]],
) -> None:
    if manifest_rows and "task" in manifest_rows[0]:
        available_tasks = sorted({row["task"] for row in manifest_rows})
        active_task = _resolve_active_task(view, rows, available_tasks=available_tasks)
        if active_task is None or active_task not in available_tasks:
            raise ValueError(
                f"Split scheme {scheme_label!r} for dataset {view.dataset_id!r} does not define "
                f"memberships for task {active_task!r}. Supported tasks: "
                f"{', '.join(available_tasks)}."
            )
        manifest_rows = [row for row in manifest_rows if row["task"] == active_task]

    ordered_by_split: dict[str, list[str]] = {}
    for row in manifest_rows:
        ordered_by_split.setdefault(row["split"], []).append(row["sample_id"])
    _project_ordered_split_lists(
        view,
        rows,
        ordered_by_split,
        declared_splits=declared_splits,
        positions=positions,
    )


def _finalize_split_views(
    view: DatasetView,
    rows: list[dict[str, Any]],
    positions: dict[str, list[int]],
    declared_splits: set[str],
    *,
    split_scheme: str | None = None,
) -> dict[str, DatasetView]:
    seen_pos: set[int] = set()
    seen_id_split: dict[str, str] = {}
    for split_name, idx_list in positions.items():
        idx_set = set(idx_list)
        if len(idx_set) != len(idx_list):
            raise ValueError(f"Split {split_name!r} contains duplicate sample indices")
        overlap = seen_pos.intersection(idx_set)
        if overlap:
            raise ValueError(f"Splits overlap on sample position {min(overlap)}")
        seen_pos.update(idx_set)
        for pos in idx_list:
            sid = _optional_sample_id_at(view, rows, pos)
            if sid is None:
                continue
            previous = seen_id_split.get(sid)
            if previous is not None and previous != split_name:
                raise ValueError(
                    f"Splits {previous!r} and {split_name!r} overlap on sample ID {sid!r}"
                )
            seen_id_split[sid] = split_name

    if "train" in declared_splits and not positions.get("train"):
        raise ValueError("Split scheme produced an empty 'train' split.")

    views: dict[str, DatasetView] = {}
    for split_name, idx_list in positions.items():
        spawned = view._spawn(idx_list, split=split_name)
        spawned._split_scheme = split_scheme
        views[split_name] = spawned
    return views


def _resolve_manifest_parquet_path(
    view: DatasetView,
    file_spec: str,
    *,
    base_dir: Path | None,
) -> Path:
    raw_path = Path(file_spec).expanduser()
    if raw_path.is_absolute():
        parquet_path = raw_path.resolve()
    elif base_dir is not None:
        parquet_path = (base_dir / raw_path).resolve()
    elif view.dataset_id is not None and view.dataset_id in dataset_cards():
        candidate = (_builtin_root() / view.dataset_id / "splits" / raw_path).resolve()
        parquet_path = candidate if candidate.is_file() else raw_path.resolve()
    else:
        parquet_path = raw_path.resolve()
    if not parquet_path.is_file():
        raise FileNotFoundError(f"Split manifest parquet not found: {parquet_path}")
    return parquet_path


def apply_split_spec(
    view: DatasetView,
    spec: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, DatasetView]:
    """Apply an in-memory split specification mapping to ``view``."""
    strategy = str(spec.get("strategy") or "").strip()
    rows = _query_rows(view)
    positions: dict[str, list[int]] = {}
    declared_splits: set[str] = set()

    if strategy == "rules":
        rules = spec.get("assign")
        if not isinstance(rules, list) or not rules:
            raise ValueError("rules split strategy requires a non-empty 'assign' list")
        top_optional = _normalize_optional_fields(spec.get("optional_fields"))
        derive_specs = spec.get("derive") or []
        fields_used: set[str] = set()
        rule_entries: list[tuple[str, Mapping[str, Any], frozenset[str]]] = []
        for rule in rules:
            split_name = str(rule["split"]).strip()
            declared_splits.add(split_name)
            positions.setdefault(split_name, [])
            where = rule.get("where")
            if not isinstance(where, Mapping):
                raise ValueError(f"rules assign entry for {rule.get('split')!r} requires 'where'")
            fields_used.update(str(k) for k in where)
            rule_optional = top_optional | _normalize_optional_fields(rule.get("optional_fields"))
            rule_entries.append((split_name, where, rule_optional))
        for entry in derive_specs:
            if isinstance(entry, Mapping) and entry.get("by"):
                fields_used.add(str(entry["by"]).strip())
        _validate_query_row_aliases(view, rows, fields_used)
        for idx, row in enumerate(rows):
            for split_name, where, rule_optional in rule_entries:
                if _matches_where(row, where, optional_fields=rule_optional):
                    positions[split_name].append(idx)
                    break
        if derive_specs:
            _apply_derive(view, rows, positions, derive_specs, declared_splits)

    elif strategy == "ratio":
        fractions = spec.get("fractions")
        if not isinstance(fractions, Mapping) or len(fractions) < 2:
            raise ValueError("ratio split strategy requires 'fractions' with at least two splits")
        items = [(str(k).strip(), float(v)) for k, v in fractions.items()]
        if any(v <= 0.0 for _, v in items):
            raise ValueError("ratio split fractions must be positive")
        total = sum(v for _, v in items)
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"ratio split fractions must sum to 1.0, got {total}")
        method = str(spec.get("method") or "").strip()
        by = str(spec.get("by") or "").strip()
        seed = int(spec.get("seed", 41))
        top_optional = _normalize_optional_fields(spec.get("optional_fields"))
        where = spec.get("where")
        derive_specs = spec.get("derive") or []
        fields_used = set()
        if where is not None:
            if not isinstance(where, Mapping):
                raise ValueError("ratio split 'where' must be a mapping")
            fields_used.update(str(k) for k in where)
        if by:
            fields_used.add(by)
        for entry in derive_specs:
            if isinstance(entry, Mapping) and entry.get("by"):
                fields_used.add(str(entry["by"]).strip())
        _validate_query_row_aliases(view, rows, fields_used)
        if where is not None:
            remaining = [
                idx
                for idx, row in enumerate(rows)
                if _matches_where(row, where, optional_fields=top_optional)
            ]
        else:
            remaining = list(range(len(rows)))
        for split_name, _ in items:
            declared_splits.add(split_name)
        if method == "random":
            import torch

            groups = _group_positions_by_sample_id(view, rows, remaining)
            perm = torch.randperm(
                len(groups), generator=torch.Generator().manual_seed(seed)
            ).tolist()
            ordered_groups = [groups[p] for p in perm]
            cursor = 0
            for split_name, frac in items[:-1]:
                count = int(frac * len(ordered_groups))
                positions[split_name] = [
                    pos for _, g_pos in ordered_groups[cursor : cursor + count] for pos in g_pos
                ]
                cursor += count
            positions[items[-1][0]] = [pos for _, g_pos in ordered_groups[cursor:] for pos in g_pos]
        else:
            remaining_frac = total
            for split_name, frac in items[:-1]:
                take_ratio = frac / remaining_frac
                take_pos, remaining = _partition_positions(
                    view,
                    rows,
                    remaining,
                    method=method,
                    by=by,
                    left_ratio=take_ratio,
                    seed=seed,
                )
                positions[split_name] = take_pos
                remaining_frac -= frac
            positions[items[-1][0]] = remaining
        if derive_specs:
            _apply_derive(view, rows, positions, derive_specs, declared_splits)

    elif strategy == "manifest":
        scheme_label = str(
            spec.get("binding_id") or spec.get("name") or spec.get("file") or "manifest"
        )
        required_variant = spec.get("variant")
        if required_variant not in {None, ""}:
            expected_variant = str(required_variant).strip()
            if view.variant != expected_variant:
                raise ValueError(
                    f"Split scheme {scheme_label!r} for dataset {view.dataset_id!r} requires "
                    f"variant={expected_variant!r}, got variant={view.variant!r}."
                )
        raw_declared = spec.get("splits") or []
        if raw_declared:
            if not isinstance(raw_declared, (list, tuple)):
                raise ValueError("manifest split 'splits' must be a sequence of split names")
            for item in raw_declared:
                split_name = str(item).strip()
                if split_name:
                    declared_splits.add(split_name)
                    positions.setdefault(split_name, [])
        file_spec = str(spec.get("file") or "").strip()
        if not file_spec:
            raise ValueError("manifest split strategy requires a non-empty 'file' path")
        parquet_path = _resolve_manifest_parquet_path(view, file_spec, base_dir=base_dir)
        manifest_rows = read_packaged_split_parquet(parquet_path)
        _apply_manifest_rows(
            view,
            rows,
            manifest_rows,
            scheme_label=scheme_label,
            declared_splits=declared_splits,
            positions=positions,
        )
    else:
        raise ValueError(
            f"Unsupported split strategy {strategy!r}; expected 'rules', 'ratio', or 'manifest'"
        )

    return _finalize_split_views(view, rows, positions, declared_splits, split_scheme=None)


def _apply_mapping_split(
    view: DatasetView,
    mapping: Mapping[str, Any],
    *,
    base_dir: Path | None = None,
) -> dict[str, DatasetView]:
    if not mapping:
        raise ValueError("Custom split mapping must not be empty.")
    if "strategy" in mapping:
        return apply_split_spec(view, mapping, base_dir=base_dir)

    values = list(mapping.values())
    is_id_to_split = all(isinstance(v, str) for v in values)
    is_split_to_ids = all(
        isinstance(v, Sequence) and not isinstance(v, (str, bytes, bytearray)) for v in values
    )
    if not (is_id_to_split or is_split_to_ids):
        raise TypeError(
            "Custom split mapping must be a split spec dict with 'strategy', "
            "Mapping[sample_id, split_name], or Mapping[split_name, Sequence[sample_id]]."
        )

    rows = _query_rows(view)
    positions: dict[str, list[int]] = {}
    declared_splits: set[str] = set()
    if is_id_to_split:
        _project_id_to_split_mapping(
            view,
            rows,
            mapping,
            declared_splits=declared_splits,
            positions=positions,
        )
    else:
        _project_ordered_split_lists(
            view,
            rows,
            mapping,
            declared_splits=declared_splits,
            positions=positions,
        )
    return _finalize_split_views(view, rows, positions, declared_splits, split_scheme=None)


def _apply_path_split(view: DatasetView, path_like: os.PathLike[str]) -> dict[str, DatasetView]:
    path = Path(os.fspath(path_like)).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Split definition file not found: {path}")
    suffix = path.suffix.lower()
    if suffix == ".parquet":
        rows = _query_rows(view)
        positions: dict[str, list[int]] = {}
        declared_splits: set[str] = set()
        manifest_rows = read_packaged_split_parquet(path)
        _apply_manifest_rows(
            view,
            rows,
            manifest_rows,
            scheme_label=path.name,
            declared_splits=declared_splits,
            positions=positions,
        )
        return _finalize_split_views(view, rows, positions, declared_splits, split_scheme=None)
    if suffix in {".yaml", ".yml"}:
        payload = yaml.safe_load(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise TypeError(f"YAML split file {path} must define a mapping, got {type(payload)!r}")
        return _apply_mapping_split(view, payload, base_dir=path.parent)
    if suffix == ".json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(payload, Mapping):
            raise TypeError(
                f"JSON split file {path} must define an object mapping, got {type(payload)!r}"
            )
        return _apply_mapping_split(view, payload, base_dir=path.parent)
    raise ValueError(
        f"Unsupported split file suffix {suffix!r} for {path}; "
        "expected '.parquet', '.yaml', '.yml', or '.json'."
    )


def _looks_like_file_path(value: str) -> bool:
    lowered = value.lower()
    return "/" in value or "\\" in value or lowered.endswith((".parquet", ".yaml", ".yml", ".json"))


def apply_split(
    view: DatasetView,
    scheme: str | os.PathLike[str] | Mapping[str, Any] | None = None,
) -> dict[str, DatasetView]:
    """Split ``view`` using a builtin scheme name, external file ``Path``, or mapping."""
    if isinstance(scheme, (Path, os.PathLike)):
        return _apply_path_split(view, scheme)
    if isinstance(scheme, Mapping):
        if "strategy" not in scheme:
            raise TypeError(
                "An inline split protocol must declare 'strategy'. "
                "Use view.split_by_sample_ids(...) to assign explicit members."
            )
        return apply_split_spec(view, scheme)
    if scheme is not None and not isinstance(scheme, str):
        raise TypeError(
            "split(scheme=...) expects None, a scheme name str, a Path, or a Mapping; "
            f"got {type(scheme)!r}."
        )
    if isinstance(scheme, str) and not scheme.strip():
        raise ValueError(
            "Split scheme name must be a non-empty string; pass None to use the default split."
        )

    dataset_id = view.dataset_id
    selected = scheme.strip() if scheme is not None else None
    if selected == "all":
        return {"all": view}

    # from_tensor computes its default stratified partitions during construction.
    metadata_extra = getattr(view.dataset_metadata, "extra", None)
    if selected is None and isinstance(metadata_extra, Mapping):
        if (
            metadata_extra.get("source") == "dataset.from_tensor"
            and metadata_extra.get("variant") == view.variant
        ):
            names = set(view.available_split_names())
            return {
                name: view.get_split(name) for name in ("train", "val", "test") if name in names
            }

    if dataset_id is None or dataset_id not in dataset_cards():
        if selected is None:
            raise ValueError(
                f"Dataset {dataset_id!r} has no default split protocol. Pass a protocol or "
                "use available_split_names() and get_split() for source partitions."
            )
        hint = (
            " Pass pathlib.Path(...) to load an external split file."
            if _looks_like_file_path(selected)
            else ""
        )
        raise KeyError(
            f"Unknown split scheme {selected!r} for non-builtin dataset {view.dataset_id!r}.{hint}"
        )

    if selected is None:
        selected = default_split(dataset_id)
    if selected == "all":
        return {"all": view}
    try:
        spec = get_dataset_binding_payload(
            dataset_id, binding_kind="split_scheme", binding_id=selected
        )
    except KeyError as exc:
        if _looks_like_file_path(selected):
            raise KeyError(
                f"{exc.args[0]} Pass pathlib.Path({selected!r}) to load an external split file."
            ) from exc
        raise
    base_dir = (_builtin_root() / dataset_id / "splits").resolve()
    split_views = apply_split_spec(view, spec, base_dir=base_dir)
    for split_view in split_views.values():
        split_view._split_scheme = selected
    return split_views


__all__ = [
    "apply_split",
    "apply_split_spec",
    "default_split",
    "list_splits",
]
