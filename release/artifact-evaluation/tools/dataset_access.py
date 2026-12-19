"""Inspect packaged dataset views without acquiring or decoding signal files."""

from __future__ import annotations

import hashlib
import json
import os
import random
from pathlib import Path


def inspect_dataset_view(dataset_id, *, selectors=None, seed=41):
    import octosense as octo

    selectors = dict(selectors or {})
    if set(selectors) - {"modalities", "variant", "task", "sensor", "representation"}:
        raise ValueError("Dataset access accepts only metadata selectors")
    source_root = os.environ.pop("OCTOSENSE_DATASETS_ROOT", None)
    try:
        view = octo.datasets.load(dataset_id, **selectors)
    finally:
        if source_root is not None:
            os.environ["OCTOSENSE_DATASETS_ROOT"] = source_root
    if not isinstance(view, octo.datasets.DatasetView):
        raise TypeError("Dataset access must return a DatasetView")
    indices = random.Random(seed).sample(range(len(view)), min(10, len(view)))
    selected = view.select(indices).metadata_rows()
    if len(selected) != len(indices):
        raise ValueError("Dataset metadata must describe every selected member")
    ids = [row.get("sample_id") for row in selected]
    if not all(isinstance(value, str) and value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("Dataset metadata requires unique, nonempty sample IDs")
    encoded = json.dumps(selected, sort_keys=True, ensure_ascii=False, default=str)
    return view, {
        "kind": "dataset_access",
        "status": "passed",
        "dataset_id": dataset_id,
        "metadata_source": "packaged_metadata",
        "sample_count": len(view),
        "preview_count": len(selected),
        "preview_rows": json.loads(encoded),
        "preview_sha256": hashlib.sha256(encoded.encode()).hexdigest(),
        "seed": seed,
        "selectors": selectors,
    }


def show_dataset_access(
    dataset_id, *, selectors=None, seed=41, results_dir, candidate_sha256, run_id, emit
):
    from colab_storage import atomic_json

    if not run_id or Path(run_id).name != run_id or run_id in {".", ".."}:
        raise ValueError("The dataset access run ID must be a single directory name")
    view, receipt = inspect_dataset_view(dataset_id, selectors=selectors, seed=seed)
    receipt.update(candidate_sha256=candidate_sha256, run_id=run_id)
    path = Path(results_dir) / "runs" / run_id / f"{dataset_id}_dataset_access.json"
    atomic_json(path, receipt)
    rows = [
        ("View", "DatasetView"),
        ("Metadata", "Packaged dataset metadata"),
        ("Samples", f"{len(view):,}"),
        ("Random sample", f"{receipt['preview_count']} entries · seed {seed}"),
    ]
    fields = ("label_name", "label", "subject_id", "room_id", "rx_id", "split", "task", "modality")
    for sample in receipt["preview_rows"]:
        detail = " · ".join(f"{key}={sample[key]}" for key in fields if sample.get(key) is not None)
        rows.append((sample["sample_id"], detail or "Metadata entry"))
    emit("dataset", f"{dataset_id} · Dataset access · Table 1", rows=rows)
    emit("line", f"Dataset access report saved: {path}")
    return view, receipt


def _print_table1():
    """Run the same metadata selections as the ten Colab dataset notebooks on CPU."""
    from candidate_runtime import activate_candidate

    activate_candidate(Path(__file__).resolve().parents[3], install=False, dependencies=())
    selections = {
        "widar3": {"task": "gesture6"},
        "widargait": {},
        "signfi": {"variant": "home"},
        "falldar": {},
        "csi_bench": {"task": "human-activity-recognition"},
        "hupr": {},
        "operanet": {"modalities": ["uwb"], "representation": "raw_cir"},
        "mmfi": {"modalities": ["wifi"], "representation": "csi_amplitude"},
        "xrf55": {},
        "octonet": {
            "modalities": ["mmwave"],
            "variant": "full",
            "sensor": "fmcw",
            "representation": "point_cloud",
            "task": "activity",
        },
    }
    print("\n### Table 1 · packaged dataset views\n")
    print("| Dataset | Selected view | View rows | Rows sampled |")
    print("|:--|:--|--:|--:|")
    for name, selectors in selections.items():
        _, receipt = inspect_dataset_view(name, selectors=selectors)
        view = " · ".join(", ".join(v) if isinstance(v, list) else v for v in selectors.values())
        print(
            f"| {name} | {view or 'default'} | {receipt['sample_count']:,} "
            f"| {receipt['preview_count']} |"
        )


if __name__ == "__main__":
    _print_table1()
