"""Use one extracted OctoSense runtime for the notebooks, runner and package."""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any
from zipfile import ZipFile

RELEASE_TAG = "sensys27-ae-v1"


def check_notebook_settings() -> None:
    """Do not silently expand a request made with the old subset controls."""
    removed = (
        "OCTOSENSE_BATCH_DATASETS",
        "OCTOSENSE_ORIGINAL_PAIR",
        "OCTOSENSE_ORIGINAL_EPOCHS",
        "OCTOSENSE_ORIGINAL_WORKERS",
        "OCTOSENSE_ORIGINAL_BATCH_SIZE",
    )
    stale = [key for key in removed if os.environ.get(key, "").strip()]
    if os.environ.get("OCTOSENSE_T4_PROFILE") == "1":
        stale.append("OCTOSENSE_T4_PROFILE")
    if stale:
        raise ValueError(
            "These notebooks use fixed dataset and training settings. Unset "
            + ", ".join(stale)
            + " and rerun Cell 1."
        )


def notebook_paths(home: Path, *, colab: bool) -> tuple[Path, Path]:
    """Both notebook entry points use the same archives and extracted inputs."""
    archives = home / ("OctoSense/datasets" if colab else "octosense-archives")
    data = home / "octosense-inputs"
    return (
        Path(os.getenv("OCTOSENSE_DRIVE_DATASET_ROOT") or archives).expanduser().resolve(),
        Path(os.getenv("OCTOSENSE_ORIGINAL_DATASET_ROOT") or data).expanduser().resolve(),
    )


def archive_receipt_payload(
    archive_path: Path,
    wildcards: list[str] | None = None,
) -> dict[str, Any]:
    import hashlib

    head_tail_window_bytes = 4 * 1024 * 1024  # 4 MiB
    full_hash_threshold_bytes = 2 * head_tail_window_bytes  # 8 MiB
    stat = archive_path.stat()
    size = int(stat.st_size)
    base: dict[str, Any] = {
        "owner": "octosense_colab_ae",
        "archive": archive_path.name,
        "wildcards": list(wildcards) if wildcards is not None else None,
        "archive_size": size,
    }
    if size <= full_hash_threshold_bytes:
        with archive_path.open("rb") as fh:
            digest = hashlib.file_digest(fh, "sha256").hexdigest()
        base["archive_sha256"] = digest
        return base
    hasher = hashlib.sha256()
    with archive_path.open("rb") as fh:
        hasher.update(fh.read(head_tail_window_bytes))
        fh.seek(size - head_tail_window_bytes)
        hasher.update(fh.read(head_tail_window_bytes))
    base["archive_head_tail_sha256"] = hasher.hexdigest()
    base["head_tail_window_bytes"] = head_tail_window_bytes
    return base


def identify_candidate(root: Path) -> tuple[str, Path | None]:
    ae = root / "release" / "artifact-evaluation"
    colab = ae / "colab"
    tools = ae / "tools"
    if not (tools / "run_all_colab.py").is_file() or not (ae / "pairs").is_dir():
        raise ValueError(f"Expected the OctoSense Colab runner and paired scripts under {root}")

    wheels = sorted((root / "wheels").glob("octosense-*.whl"))
    if len(wheels) > 1:
        raise ValueError(f"Expected only one OctoSense wheel under {root / 'wheels'}")
    wheel = wheels[0] if wheels else None
    paths = [
        *colab.glob("*.ipynb"),
        colab / "README.md",
        *(ae / "pairs").rglob("*"),
        *(ae / "reference").rglob("*"),
        *tools.rglob("*"),
    ]
    compare_pairs = ae / "compare_pairs.py"
    if compare_pairs.is_file():
        paths.append(compare_pairs)
    if wheel:
        paths.append(wheel)
    else:
        source = root / "src" / "octosense"
        if not (root / "pyproject.toml").is_file() or not (source / "__init__.py").is_file():
            raise ValueError(f"Expected an OctoSense source tree or wheel under {root}")
        paths.extend([(root / "pyproject.toml"), *source.rglob("*")])

    identity = hashlib.sha256()
    for path in sorted(set(paths)):
        if (
            not path.is_file()
            or "__pycache__" in path.parts
            or path.name.startswith(".")
            or path.suffix in {".pyc", ".pyo"}
        ):
            continue
        identity.update(path.relative_to(root).as_posix().encode("utf-8") + b"\0")
        with path.open("rb") as stream:
            identity.update(hashlib.file_digest(stream, "sha256").digest())
    candidate = identity.hexdigest()
    # The lock itself is outside the digest. Development trees may omit it.
    lock = ae / "RELEASE.json"
    if lock.exists():
        release = json.loads(lock.read_text(encoding="utf-8"))
        if (
            not isinstance(release, dict)
            or release.get("tag") != RELEASE_TAG
            or release.get("candidate_sha256") != candidate
        ):
            raise ValueError(
                f"OctoSense runtime or reference files do not match {lock}. "
                f"Computed SHA-256 {candidate}. Use a clean evaluation checkout."
            )
    expected = os.environ.get("OCTOSENSE_CANDIDATE_SHA256")
    if expected and expected != candidate:
        raise ValueError(
            f"OctoSense runtime changed. Expected {expected}, found {candidate} under {root}"
        )
    return candidate, wheel


def _installed_wheel_package(wheel: Path) -> Path | None:
    try:
        distribution = importlib.metadata.distribution("octosense")
        with ZipFile(wheel) as archive:
            files = [
                name
                for name in archive.namelist()
                if name.startswith("octosense/") and not name.endswith("/")
            ]
            if "octosense/__init__.py" not in files:
                return None
            expected_files = set(files)
            init_path = Path(distribution.locate_file("octosense/__init__.py")).resolve()
            pkg_root = init_path.parent
            disk_rel_files = {
                f"octosense/{disk_file.relative_to(pkg_root).as_posix()}"
                for disk_file in pkg_root.rglob("*")
                if disk_file.is_file()
                and "__pycache__" not in disk_file.parts
                and disk_file.suffix not in {".pyc", ".pyo"}
            }
            if disk_rel_files != expected_files:
                return None
            if not all(
                Path(distribution.locate_file(name)).read_bytes() == archive.read(name)
                for name in expected_files
            ):
                return None
            return init_path
    except (importlib.metadata.PackageNotFoundError, FileNotFoundError, OSError):
        return None


def activate_candidate(
    root: Path, *, install: bool, dependencies: tuple[str, ...]
) -> tuple[str, Path]:
    candidate, wheel = identify_candidate(root)
    if install and dependencies:
        subprocess.run([sys.executable, "-m", "pip", "install", "-q", *dependencies], check=True)
    if wheel:
        expected_module = _installed_wheel_package(wheel)
        if expected_module is None and install:
            if "octosense" in sys.modules:
                raise RuntimeError(
                    "Restart the kernel before installing another OctoSense release."
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "pip",
                    "install",
                    "-q",
                    "--no-deps",
                    "--force-reinstall",
                    str(wheel),
                ],
                check=True,
            )
            importlib.invalidate_caches()
            expected_module = _installed_wheel_package(wheel)
        if expected_module is None:
            raise RuntimeError(f"Install {wheel} in this environment before starting the notebook.")
    else:
        source = root / "src"
        if not sys.path or sys.path[0] != str(source):
            sys.path.insert(0, str(source))
        expected_module = (source / "octosense" / "__init__.py").resolve()
        importlib.invalidate_caches()

    import octosense

    actual_module = Path(octosense.__file__).resolve()
    if actual_module != expected_module:
        raise RuntimeError(
            f"OctoSense loaded from {actual_module}, expected {expected_module}. "
            "Restart the kernel."
        )
    import torch

    print(f"[OctoSense] sha256={candidate} module={actual_module}")
    print(
        f"[Runtime] Python {sys.version.split()[0]} · PyTorch {torch.__version__} · "
        f"PyTorch CUDA build {torch.version.cuda or 'none'}"
    )
    return candidate, actual_module
