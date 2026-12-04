"""Prepare disk-backed HuPR model inputs through OctoSense before training."""

import json
import shutil
from pathlib import Path

import numpy as np
import torch
from _neutral.hupr_captures import iter_hupr_captures
from _neutral.t4_subset import hupr_frame_indices

import octosense as octo
from octosense.datasets.api import dataset as dataset_namespace


class PreparedHuPR:
    """Disk-backed model inputs prepared through the OctoSense dataset and transforms."""

    def __init__(self, values, targets, rows, template):
        self.values, self.targets, self.rows, self.template = values, targets, rows, template

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        metadata = self.template.metadata.copy()
        metadata.extra.update(self.rows[index])
        signal = octo.io.RadioTensor.from_tensor(
            torch.from_numpy(np.array(self.values[index], copy=True)),
            axes=self.template.axis_schema.axes,
            metadata=metadata,
        )
        return signal, self.targets[index]


def prepare_splits(root, split_cfg, transform, shape, cache_dir, archive=None):
    file_indexes = split_cfg["file_indexes"]
    rows, offsets, targets, arrays = {}, {}, {}, {}
    for name, captures in file_indexes.items():
        groups = json.loads((root / "annotations" / f"hrnet_annot_{name}.json").read_text())
        if len(groups) != len(captures):
            raise ValueError(f"HuPR {name} annotations do not match the official capture list")
        rows[name] = [
            {
                "sample_id": f"single_{capture}/frame={int(Path(block['image']).stem)}",
                "scene_id": capture,
                "radar_map_path": f"radar_maps/single_{capture}.pkl",
                "source_archive": str(archive) if archive else None,
                "frame_index": int(Path(block["image"]).stem),
            }
            for capture, blocks in zip(captures, groups, strict=True)
            for block in blocks
        ]
        positions = hupr_frame_indices(
            [row["sample_id"] for row in rows[name]],
            [row["scene_id"] for row in rows[name]], name, file_indexes,
            int(split_cfg["seed"]),
        )
        rows[name] = [rows[name][i] for i in positions]
        offsets[name] = {row["sample_id"]: i for i, row in enumerate(rows[name])}
        if len(offsets[name]) != len(rows[name]) or not rows[name]:
            raise ValueError(f"HuPR {name} contains duplicated or empty sample identities")
        targets[name] = [None] * len(rows[name])
    needed = sum(len(items) for items in rows.values()) * int(np.prod(shape)) * 4
    if shutil.disk_usage(cache_dir).free < needed + 1024**3:
        raise OSError(
            f"HuPR requires {needed / 1024**3:.1f} GiB for local model inputs "
            "plus space for one capture. Free Colab disk space before running."
        )
    for name, items in rows.items():
        arrays[name] = np.lib.format.open_memmap(
            cache_dir / f"{name}.npy",
            mode="w+",
            dtype=np.float32,
            shape=(len(items), *shape),
        )
    required = sorted({row["scene_id"] for split_rows in rows.values() for row in split_rows})
    roles = {capture: name for name, captures in file_indexes.items() for capture in captures}
    template = None
    with iter_hupr_captures(root, archive, required_ids=required) as captures:
        for capture, path in captures:
            dataset_namespace.clear_cache()
            dataset = octo.datasets.load(
                "hupr",
                modalities=["mmwave"],
                variant=split_cfg["variant"],
                representation="radar_map",
                task=split_cfg["task"],
                path=path.parent.parent,
                options={"cache_captures": 1},
            )
            name = roles[capture]
            for index, row in enumerate(dataset.metadata_rows()):
                if row["sample_id"] not in offsets[name]:
                    continue
                position = offsets[name][row["sample_id"]]
                if targets[name][position] is not None:
                    raise ValueError(f"Duplicate HuPR sample {row['sample_id']}")
                signal, target = dataset[index]
                converted = transform(signal)
                arrays[name][position] = converted.as_tensor().detach().cpu().numpy()
                targets[name][position] = target
                template = converted
            del dataset
            dataset_namespace.clear_cache()
            print(f"Prepared HuPR capture {capture}", flush=True)
    result = {}
    for name, values in arrays.items():
        if any(target is None for target in targets[name]):
            raise ValueError(f"HuPR {name} is missing annotated frames")
        values.flush()
        source = PreparedHuPR(values, targets[name], rows[name], template)
        result[name] = octo.datasets.DatasetView(
            source,
            range(len(source)),
            dataset_id="hupr",
            variant=split_cfg["variant"],
            split=name,
            task_id="pose/human_pose",
            target_schema={"joints": [14, 2], "bbox": [4]},
            target_field_bridge={"joints": "joints", "bbox": "bbox"},
            metadata_rows=rows[name],
        )
    return result
