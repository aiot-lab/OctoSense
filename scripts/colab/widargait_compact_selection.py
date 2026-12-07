"""Select the existing T4 cohort before copying unchanged publisher files."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re


def select(source, policy, protocol):
    import torch

    if not source.is_dir():
        raise ValueError("WidarGait compact packing requires the verified extracted source tree")
    records = []
    seen = set()
    for path in sorted((source / "CSI").rglob("*.dat")):
        match = re.fullmatch(r"user(\d+)-(\d+)-(\d+)-r(\d+)\.dat", path.name)
        if not match or path.is_symlink():
            raise ValueError(f"Invalid original WidarGait member: {path}")
        user, track, repeat, receiver = map(int, match.groups())
        if min(user, track, repeat, receiver) < 1 or user > 11 or track > 6 or receiver > 6:
            raise ValueError(f"Invalid original WidarGait identity: {path}")
        relative = path.relative_to(source)
        date = next((part for part in relative.parts if re.fullmatch(r"\d{8}(?:_sup)?", part)), None)
        if date is None:
            raise ValueError(f"Missing original WidarGait date: {path}")
        sid = f"{date[:8]}/user{user}/{path.name}"
        if sid in seen:
            raise ValueError(f"Duplicate original WidarGait identity: {sid}")
        seen.add(sid)
        if path.stat().st_size:
            records.append({"sample_id": sid, "label": user - 1, "path": relative.as_posix()})
    if not records:
        raise ValueError("No nonempty WidarGait sources")
    seed = protocol["seed"]
    permutation = torch.randperm(len(records), generator=torch.Generator().manual_seed(seed)).tolist()
    n_train = int(len(records) * protocol["ratios"][0])
    n_val = int(len(records) * protocol["ratios"][1])
    original = {"train": permutation[:n_train], "val": permutation[n_train:n_train + n_val], "test": permutation[n_train + n_val:]}
    caps = policy.t4_split_caps("widargait")
    splits = {}
    selected = set()
    for name, indices in original.items():
        rows = [records[i] for i in indices]
        positions = policy.select_indices([r["sample_id"] for r in rows], [r["label"] for r in rows], caps[name], seed)
        splits[name] = [{"sample_id": rows[i]["sample_id"], "label": rows[i]["label"]} for i in positions]
        selected.update(rows[i]["path"] for i in positions)
    payload = {"version": 1, "dataset": "widargait", "seed": seed, "caps": caps,
               "split_protocol": protocol, "population_count": len(records),
               "population_sha256": hashlib.sha256(json.dumps(records, sort_keys=True).encode()).hexdigest(),
               "splits": splits}
    return selected, {r["path"]: r for r in records if r["path"] in selected}, payload
