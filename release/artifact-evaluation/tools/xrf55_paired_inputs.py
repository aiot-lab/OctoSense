"""Locate the published Scene1 Wi-Fi arrays used by the XRF55 paired protocol."""

import re
from pathlib import Path

import numpy as np

_SCENES = ("Scene1", "Scene1-part2")
_SAMPLE_NAME = re.compile(r"(\d+)_(\d+)_(\d+)\.npy")
_EXPECTED_SAMPLES = frozenset(
    (subject, action, trial)
    for subject in range(1, 31)
    for action in range(1, 56)
    for trial in range(1, 21)
)


def _validate_scene_grid(root: Path) -> None:
    """Check the same Scene1 population and trial identities used by both arms."""
    samples: set[tuple[int, int, int]] = set()
    for scene in _SCENES:
        directory = root / scene / "WiFi"
        if not directory.is_dir():
            raise FileNotFoundError(f"XRF55 paired input is missing {directory}")
        for path in sorted(directory.glob("*.npy")):
            if not path.is_file():
                continue
            match = _SAMPLE_NAME.fullmatch(path.name)
            if match is None:
                raise ValueError(f"Invalid XRF55 paired sample filename: {path}")
            key = tuple(map(int, match.groups()))
            if key in samples:
                raise ValueError(f"Duplicate XRF55 paired subject/action/trial {key}: {path}")
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            if array.shape != (270, 1000) or array.dtype.kind not in "iuf":
                raise ValueError(
                    f"XRF55 paired input requires real numeric (270, 1000) arrays: "
                    f"{path} has shape {array.shape} and dtype {array.dtype}"
                )
            del array
            samples.add(key)
    missing = sorted(_EXPECTED_SAMPLES - samples)
    unexpected = sorted(samples - _EXPECTED_SAMPLES)
    if missing or unexpected:
        raise FileNotFoundError(
            "XRF55 paired Scene1 Wi-Fi arrays are incomplete. "
            f"Missing {len(missing)} samples (first {missing[:3]}); "
            f"unexpected {len(unexpected)} samples (first {unexpected[:3]}). "
            "The shared datasets release needs the complete published Scene1/WiFi and "
            "Scene1-part2/WiFi arrays."
        )


def resolve_xrf55_paired_inputs(dataset_root: Path, shared_datasets_root: Path) -> Path:
    """Resolve supplied inputs automatically, before launching either training arm.

    The paper protocol consumes the publisher's (270, 1000) scene arrays.
    The raw-CSI archive supports the ordinary dataset notebook. Its decoder
    supplies no verified recipe for reconstructing the published scene arrays.
    """
    candidates = (
        Path(dataset_root),
        Path(shared_datasets_root) / "xrf55",
        Path(shared_datasets_root) / "xrf55_preprocessed",
    )
    for root in dict.fromkeys(candidates):
        if any((root / scene / "WiFi").is_dir() for scene in _SCENES):
            _validate_scene_grid(root)
            return root
    raise FileNotFoundError(
        "The shared datasets release is missing XRF55 paired inputs: "
        "xrf55/Scene1/WiFi/*.npy and xrf55/Scene1-part2/WiFi/*.npy. "
        "These must contain the published (270, 1000) Wi-Fi features for "
        "subjects 1–30, actions 1–55, and trials 1–20. "
        "The raw WiFi/Scene_* DAT/MAT captures alone do not supply these arrays. "
        "The dataset release must include the published arrays so this notebook "
        "can locate them automatically."
    )
