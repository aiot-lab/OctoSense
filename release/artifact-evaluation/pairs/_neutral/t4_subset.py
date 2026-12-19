"""Deterministic subsets for the free_t4_fast preset in individual dataset notebooks.

Both evaluation notebooks use full splits, including on a T4.
Selection never decodes signals or shares preprocessed tensors between arms.
"""
from __future__ import annotations

import hashlib
import os
import re
from functools import lru_cache
from collections import defaultdict

_CAPS = {
    "widargait": {"train": 768, "val": 128, "test": 256},
    "widar3": {"train": 768, "val": 128, "test": 256},
    "mmfi": {"train": 1024, "val": 256, "test": 256},
    "xrf55": {"train": 1100, "val": 550, "test": 550},
    "csi_bench": {"train": 1024, "val": 256, "test": 256},
    "signfi": {"train": 2208, "val": 552, "test": 552},
    "hupr": {"train": 512, "val": 128, "test": 128},
}


def t4_split_caps(dataset):
    """Return per-split sample caps; an empty mapping means the full dataset."""
    return dict(_CAPS.get(dataset, {}))


def enabled():
    return os.environ.get("OCTOSENSE_T4_PROFILE") == "1"


def select_indices(sample_ids, labels, cap, seed=41):
    """Balance observed classes, hashing IDs within classes; preserve source order."""
    if len(sample_ids) != len(labels) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Subset selection requires unique IDs and one label per ID")
    if type(cap) is not int or cap <= 0:
        raise ValueError("Subset cap must be a positive integer")
    if len(sample_ids) <= cap:
        return list(range(len(sample_ids)))
    groups = defaultdict(list)
    for i, (sid, label) in enumerate(zip(sample_ids, labels, strict=True)):
        rank = hashlib.sha256(f"{seed}\0{sid}".encode()).digest()
        groups[str(label)].append((rank, str(sid), i))
    if cap < len(groups):
        raise ValueError("Subset cap cannot retain all observed classes")
    ordered = [sorted(groups[key]) for key in sorted(groups)]
    selected = []
    offset = 0
    while len(selected) < cap:
        for group in ordered:
            if offset < len(group):
                selected.append(group[offset][2])
                if len(selected) == cap:
                    break
        offset += 1
    return sorted(selected)


@lru_cache(maxsize=None)
def xrf55_selected_keys(seed=41):
    """Select fixed filename identities from the complete official 30x55x20 grid."""
    result = set()
    for split, trials in (("train", range(1, 15)), ("test", range(15, 21))):
        keys = [(subject, action, trial) for subject in range(1, 31)
                for action in range(1, 56) for trial in trials]
        positions = select_indices([f"{s}_{a}_{t}" for s, a, t in keys],
                                   [a for s, a, t in keys], t4_split_caps("xrf55")[split], seed)
        result.update(keys[i] for i in positions)
    return frozenset(result)


def xrf55_indices(sample_ids, split, seed=41):
    """Require the fixed cohort, whether supplied a full or selectively extracted tree."""
    if split not in ("train", "test"):
        raise ValueError(f"XRF55 paired source has no split {split!r}")
    wanted = {key for key in xrf55_selected_keys(seed)
              if (key[2] <= 14) == (split == "train")}
    found = {}
    for i, sid in enumerate(sample_ids):
        filename = str(sid).split("|", 1)[0].rsplit("/", 1)[-1]
        match = re.fullmatch(r"(\d+)_(\d+)_(\d+)\.npy", filename)
        if match is None:
            raise ValueError(f"Invalid XRF55 source identity: {sid}")
        key = tuple(map(int, match.groups()))
        if key in wanted:
            if key in found:
                raise ValueError(f"Duplicate XRF55 selected identity: {key}")
            found[key] = i
    if wanted - found.keys():
        raise ValueError(f"XRF55 {split} is missing {len(wanted - found.keys())} predetermined T4 samples")
    return sorted(found.values())


def subset_views(splits, dataset, seed=41, *, fixed_xrf55=False):
    """Select OctoSense views through metadata only; no framework import here."""
    if dataset == "widargait":
        from _neutral.widargait_subset import restore_views
        restored = restore_views(splits, seed=seed, active=enabled(), caps=t4_split_caps(dataset))
        if restored is not None:
            return restored
    caps = t4_split_caps(dataset) if enabled() else {}
    result = dict(splits)
    for name, view in splits.items():
        if name not in caps:
            continue
        rows = view.metadata_rows(naming="source")
        indices = (xrf55_indices([str(r["sample_id"]) for r in rows], name, seed)
                   if dataset == "xrf55" and fixed_xrf55 else
                   select_indices([str(r["sample_id"]) for r in rows],
                                  [r["label"] for r in rows], caps[name], seed))
        result[name] = view.select(indices)
        print(f"T4 subset · {dataset}/{name} · {len(indices)}/{len(rows)} samples", flush=True)
    return result


def subset_reference(splits, split_ids, labels, dataset, seed=41):
    """Select independent PyTorch datasets using the same metadata selector."""
    if dataset == "widargait":
        from _neutral.widargait_subset import restore_reference
        restored = restore_reference(splits, seed=seed, active=enabled(), caps=t4_split_caps(dataset))
        if restored is not None:
            return restored
    caps = t4_split_caps(dataset) if enabled() else {}
    if not caps:
        return splits, split_ids
    from torch.utils.data import Subset
    result, ids = dict(splits), dict(split_ids)
    for name, source_ids in split_ids.items():
        if name not in caps:
            continue
        indices = (xrf55_indices(source_ids, name, seed) if dataset == "xrf55" else
                   select_indices(source_ids, labels[name], caps[name], seed))
        result[name] = Subset(splits[name], indices)
        ids[name] = [source_ids[i] for i in indices]
        print(f"T4 subset · {dataset}/{name} · {len(indices)}/{len(source_ids)} samples", flush=True)
    return result, ids


def hupr_capture_ids(file_indexes, *, active=None):
    """Spread a small capture cohort across each original official split list."""
    active = enabled() if active is None else active
    result = {}
    for name, values in file_indexes.items():
        count = min(len(values), {"train": 4, "val": 2, "test": 2}.get(name, len(values)))
        result[name] = ([values[round(i * (len(values) - 1) / (count - 1))]
                         for i in range(count)] if active and count > 1 else list(values))
    return result


def hupr_frame_indices(sample_ids, captures, split, file_indexes, seed=41):
    """Select a single split or a combined annotation index using the same ID policy."""
    if len(sample_ids) != len(captures) or len(set(sample_ids)) != len(sample_ids):
        raise ValueError("HuPR requires a unique sample ID and a capture for every frame")
    if not enabled():
        return list(range(len(sample_ids)))
    cohorts = hupr_capture_ids(file_indexes)
    selected = []
    for name in (file_indexes if split is None else [split]):
        allowed = set(cohorts[name])
        eligible = [i for i, capture in enumerate(captures) if capture in allowed]
        missing = allowed - {captures[i] for i in eligible}
        if missing:
            raise ValueError(f"HuPR {name} is missing annotations for captures {sorted(missing)}")
        local = select_indices([sample_ids[i] for i in eligible],
                               [captures[i] for i in eligible], t4_split_caps("hupr")[name], seed)
        selected.extend(eligible[i] for i in local)
        print(f"T4 subset · hupr/{name} · {len(local)}/{len(eligible)} frames in "
              f"{len(allowed)} selected captures", flush=True)
    return sorted(selected)


def reference_source_files(splits, root, dataset):
    """Resolve only selected raw files without calling a dataset's __getitem__."""
    from torch.utils.data import Subset
    files = set()
    for view in splits.values():
        for i in range(len(view)):
            source, position = view, i
            while isinstance(source, Subset):
                position = source.indices[position]
                source = source.dataset
            row = source.records[position]
            files.add(row[1] if dataset == "widargait" else root / row[1])
    return sorted(files)
