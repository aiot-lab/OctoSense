"""Choose the input archive for a Colab run without changing the experiment split."""

from pathlib import Path

T4_ARCHIVES = {
    "widargait": "widargait_t4_default_v1.tar.zst",
    "widar3": "widar3_t4_default_v1.tar.zst",
    "hupr": "hupr_t4_default_v1.tar.zst",
    "xrf55": "xrf55_t4_default_v1.tar.zst",
}


def dataset_archive(root: Path, dataset: str, *, t4: bool, main_training: bool = False) -> Path:
    """XRF55's main notebook reads raw CSI; its Table 2 features are resolved separately."""
    if t4 and (dataset == "hupr" or (dataset in ("widar3", "widargait") and not main_training)):
        compact = root / T4_ARCHIVES[dataset]
        if compact.is_file():
            return compact
    return root / f"{dataset}.tar.zst"
