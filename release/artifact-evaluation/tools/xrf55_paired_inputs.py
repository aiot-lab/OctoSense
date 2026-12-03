"""Locate the published Scene1 Wi-Fi arrays used by the XRF55 paired protocol."""

import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

import numpy as np

_SCENES = ("Scene1", "Scene1-part2")
_SCENE_ALIASES = {
    "Scene1": "Scene1",
    "Scene1-part2": "Scene1-part2",
    "Scene1_part2": "Scene1-part2",
}
_LOOSE_ROOTS = ("xrf55_scene1_wifi_features", "xrf55", "xrf55_preprocessed", "xrf55-all")
XRF55_PAIR_KEY = "xrf55_wifi_resnet18"
PAIR_ARCHIVE_NAME = "xrf55_scene1_wifi_features.tar.zst"
PAIR_ARCHIVES = (PAIR_ARCHIVE_NAME, "xrf55_preprocessed.tar.zst", "xrf55.tar.zst")
PAIR_ARCHIVE_MEMBERS = tuple(f"{scene}/WiFi/*.npy" for scene in _SCENE_ALIASES)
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
        *(Path(shared_datasets_root) / name for name in _LOOSE_ROOTS),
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


def _published_scene_dirs(root: Path) -> tuple[Path, Path] | None:
    scene1 = (root / "Scene1/WiFi", root / "Scene1/Scene1/WiFi")
    scene1_part2 = (root / "Scene1-part2/WiFi", root / "Scene1_part2/WiFi")
    first = next((path for path in scene1 if path.is_dir()), None)
    second = next((path for path in scene1_part2 if path.is_dir()), None)
    return (first, second) if first is not None and second is not None else None


def _extract_archive(archive: Path, destination: Path, emit) -> None:
    """Copy the two publisher Wi-Fi trees, retaining no other modalities or scenes."""
    count = 0
    with tempfile.TemporaryFile() as error_log:
        with subprocess.Popen(
            ["zstd", "-dc", str(archive.resolve())], stdout=subprocess.PIPE, stderr=error_log
        ) as proc:
            assert proc.stdout is not None
            try:
                with tarfile.open(fileobj=proc.stdout, mode="r|", bufsize=1024**2) as stream:
                    for entry in stream:
                        parts = PurePosixPath(entry.name).parts
                        if len(parts) < 3 or parts[-2] != "WiFi" or not parts[-1].endswith(".npy"):
                            continue
                        scene = _SCENE_ALIASES.get(parts[-3])
                        if scene is None:
                            continue
                        match = _SAMPLE_NAME.fullmatch(parts[-1])
                        if (
                            not entry.isfile()
                            or match is None
                            or tuple(map(int, match.groups())) not in _EXPECTED_SAMPLES
                        ):
                            raise ValueError(f"Invalid XRF55 Table 2 archive member: {entry.name}")
                        target = destination / scene / "WiFi" / parts[-1]
                        target.parent.mkdir(parents=True, exist_ok=True)
                        content = stream.extractfile(entry)
                        assert content is not None
                        with content, target.open("xb") as output:
                            shutil.copyfileobj(content, output, 1024**2)
                        count += 1
                        if count % 1000 == 0:
                            emit(
                                "progress",
                                "Extracting XRF55 Table 2 Wi-Fi features",
                                completed=count,
                                total=len(_EXPECTED_SAMPLES),
                            )
                while proc.stdout.read(1024**2):
                    pass
            except BaseException:
                proc.terminate()
                raise
            if proc.wait() != 0:
                error_log.seek(0)
                error = error_log.read().decode(errors="replace").strip()
                raise OSError(f"Unable to read {archive.name}: {error}")


def _valid_archive_cache(destination: Path, receipt: dict) -> bool:
    try:
        recorded = json.loads((destination / ".archive_receipt.json").read_text())
        if recorded != receipt:
            return False
        _validate_scene_grid(destination)
        return True
    except (OSError, ValueError):
        return False


class InsufficientXRF55Space(OSError):
    """Actual free storage cannot hold the canonical published feature payload."""


def prepare_xrf55_paired_inputs(
    shared_root: Path,
    workspace: Path,
    *,
    emit,
    raw_cleanup: dict | None = None,
) -> tuple[Path, dict]:
    """Find published arrays under the mounted Drive or prepare their local archive subset."""
    from candidate_runtime import archive_receipt_payload

    errors = []
    workspace.mkdir(parents=True, exist_ok=True)
    for root in (shared_root, *(shared_root / name for name in _LOOSE_ROOTS)):
        paths = _published_scene_dirs(root)
        if paths is None:
            continue
        try:
            emit("phase", "Checking XRF55 Table 2 Wi-Fi feature files")
            with tempfile.TemporaryDirectory(dir=workspace, prefix="xrf55-loose-") as temporary:
                staged = Path(temporary) / "inputs"
                for scene, original in zip(_SCENES, paths, strict=True):
                    (staged / scene).mkdir(parents=True)
                    (staged / scene / "WiFi").symlink_to(
                        original.resolve(), target_is_directory=True
                    )
                _validate_scene_grid(staged)
                destination = workspace / "loose"
                if destination.exists():
                    shutil.rmtree(destination)
                staged.rename(destination)
            emit(
                "line",
                f"XRF55 Table 2 inputs ready · {len(_EXPECTED_SAMPLES):,} samples in {root}",
            )
            return destination, {"kind": "directory", "path": str(root)}
        except (OSError, ValueError) as error:
            errors.append(f"{root.name}: {error}")

    for name in PAIR_ARCHIVES:
        archive = shared_root / name
        if not archive.is_file():
            continue
        try:
            receipt = archive_receipt_payload(archive, list(PAIR_ARCHIVE_MEMBERS))
            destination = workspace / name.removesuffix(".tar.zst")
            if not _valid_archive_cache(destination, receipt):
                emit("phase", f"Looking for XRF55 Table 2 Wi-Fi features in {name}")
                if destination.exists():
                    shutil.rmtree(destination)
                free = shutil.disk_usage(workspace).free
                if (
                    raw_cleanup
                    and not raw_cleanup["local_base"]
                    .resolve()
                    .is_relative_to(shared_root.resolve())
                    and (raw_cleanup["enabled"] or free < PAIR_EXPANDED_BYTES)
                ):
                    release_owned_xrf55_raw(
                        raw_cleanup["local_base"],
                        raw_cleanup["dataset_root"],
                        raw_cleanup["expected_receipt"],
                        raw_cleanup["saved_summary"],
                        run_id=raw_cleanup["run_id"],
                        emit=emit,
                    )
                    emit(
                        "line",
                        f"XRF55 Table 2 disk · free after staging "
                        f"{shutil.disk_usage(workspace).free / 1024**3:.2f} GiB "
                        "· published features 66.39 GiB",
                    )
                free = shutil.disk_usage(workspace).free
                if name == PAIR_ARCHIVE_NAME and free < PAIR_EXPANDED_BYTES:
                    raise InsufficientXRF55Space(
                        f"XRF55 Table 2 needs {PAIR_EXPANDED_BYTES / 1024**3:.2f} GiB "
                        f"for published features; only {free / 1024**3:.2f} GiB is free. "
                        "Free local space and rerun Cell 7; Drive sources and reports are retained."
                    )
                with tempfile.TemporaryDirectory(
                    dir=workspace, prefix="xrf55-archive-"
                ) as temporary:
                    staged = Path(temporary) / "inputs"
                    _extract_archive(archive, staged, emit)
                    _validate_scene_grid(staged)
                    (staged / ".archive_receipt.json").write_text(json.dumps(receipt))
                    staged.rename(destination)
            emit(
                "line",
                f"XRF55 Table 2 inputs ready · {len(_EXPECTED_SAMPLES):,} samples from {name}",
            )
            return destination, {"kind": "archive", "path": str(archive), "receipt": receipt}
        except InsufficientXRF55Space:
            raise
        except (OSError, ValueError, tarfile.TarError) as error:
            errors.append(f"{name}: {error}")

    detail = " | ".join(errors)
    raise FileNotFoundError(
        "XRF55 Table 2 needs the published Scene1/WiFi and Scene1-part2/WiFi arrays "
        "(33,000 samples of shape 270 × 1000). With access to the authors' preprocessed "
        "XRF55 release, place both extracted Wi-Fi trees together under the mounted datasets "
        f"folder, or provide {PAIR_ARCHIVE_NAME} there. "
        "Author data access: https://github.com/airslab2020/XRF55-repo#dataset-download-links. "
        f"Checked {shared_root}. {detail}"
    )


# Exact published archive payload; no reservation for hypothetical DriveFS caching.
PAIR_EXPANDED_BYTES = 71_284_224_000


def inspect_xrf55_paired_inputs(shared_root: Path) -> tuple[None, dict]:
    """Check source metadata without reading arrays or expanding an archive."""
    for root in (shared_root, *(shared_root / name for name in _LOOSE_ROOTS)):
        if _published_scene_dirs(root) is not None:
            return None, {"kind": "directory", "path": str(root)}
    # The raw capture archive alone does not establish published-feature availability.
    for name in PAIR_ARCHIVES[:-1]:
        archive = shared_root / name
        if archive.is_file() and archive.stat().st_size > 0:
            return None, {
                "kind": "archive",
                "path": str(archive),
                "size_bytes": archive.stat().st_size,
            }
    raise FileNotFoundError(
        f"Shared datasets is missing {PAIR_ARCHIVE_NAME} or both published Wi-Fi trees. "
        "The raw xrf55.tar.zst captures alone do not establish Table 2 inputs. "
        "Author data access: https://github.com/airslab2020/XRF55-repo#dataset-download-links."
    )


def release_owned_xrf55_raw(
    local_base: Path,
    dataset_root: Path,
    expected_receipt: dict,
    saved_summary: Path | None,
    *,
    run_id: str | None,
    emit,
) -> bool:
    """Release only receipt-owned raw WiFi after this run's Table 1 report is saved."""
    receipt_path = local_base / ".extract_receipt.json"
    raw = dataset_root / "WiFi"
    if saved_summary is None or local_base.is_symlink() or raw.is_symlink():
        return False
    try:
        base = local_base.resolve()
        raw.resolve().relative_to(base)
        if any(part.is_symlink() for part in (dataset_root, *raw.parents) if part != base.parent):
            return False
        receipt = json.loads(receipt_path.read_text())
        report = json.loads(saved_summary.read_text())
        if (
            receipt != expected_receipt
            or receipt.get("owner") != "octosense_colab_ae"
            or receipt.get("archive") != "xrf55.tar.zst"
            or report.get("dataset_id") != "xrf55"
            or report.get("extract_receipt") != receipt
            or report.get("run_id") != run_id
            or not raw.is_dir()
        ):
            return False
        shutil.rmtree(raw)
        receipt_path.unlink()
    except (OSError, ValueError):
        return False
    emit("line", f"Released receipt-owned local XRF55 raw captures: {raw}; Table 1 report retained")
    return True


def preflight_xrf55_table2(
    shared_root: Path,
    workspace: Path,
    results_dir: Path,
    *,
    run_id: str,
    candidate: str,
    emit,
    metadata_only: bool = False,
    raw_cleanup: dict | None = None,
) -> tuple[Path | None, dict] | None:
    """Record an input blocker separately from the main XRF55 experiment."""
    try:
        if metadata_only:
            result = inspect_xrf55_paired_inputs(shared_root)
            emit(
                "line",
                "XRF55 Table 2 source found; array extraction and validation deferred until Cell 7",
            )
            return result
        workspace.mkdir(parents=True, exist_ok=True)
        free = shutil.disk_usage(workspace).free
        emit(
            "line",
            f"XRF55 Table 2 disk · free {free / 1024**3:.2f} GiB · published features 66.39 GiB",
        )
        return prepare_xrf55_paired_inputs(
            shared_root,
            workspace,
            emit=emit,
            raw_cleanup=raw_cleanup,
        )
    except (OSError, ValueError) as exc:
        results_dir.mkdir(parents=True, exist_ok=True)
        path = results_dir / "paired_summary.json"
        pending = path.with_suffix(f".{run_id}.json.tmp")
        blocked = {
            "status": "blocked",
            "stage": "input_preflight",
            "reason": str(exc),
            "run_id": run_id,
            "candidate_sha256": candidate,
            "selected_pairs": [XRF55_PAIR_KEY],
            "pairs": {},
        }
        pending.write_text(json.dumps(blocked, indent=2) + "\n", encoding="utf-8")
        pending.replace(path)
        emit("line", f"XRF55 Table 2 blocked · {exc}")
        print(f"Table 2 input report: {path}")
        return None
