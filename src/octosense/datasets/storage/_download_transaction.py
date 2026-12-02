"""Serialize acquisition and recover interrupted file overlays."""

from __future__ import annotations

import json
import os
import shutil
import sys
import threading
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import TypedDict

PENDING_DOWNLOAD = ".octosense-download-pending"
KAGGLE_TRANSACTION = ".octosense-kaggle-transaction"
KAGGLE_STAGING_PREFIX = ".octosense-kaggle-staging-"
_HELD_LOCKS = threading.local()


@contextmanager
def download_lock(root: Path, name: str = ".octosense-download.lock") -> Iterator[None]:
    """Hold a process-safe lock until acquisition and its receipt finish."""
    key = (os.getpid(), str(root.resolve()), name)
    held: set[tuple[int, str, str]] = getattr(_HELD_LOCKS, "paths", set())
    if key in held:
        yield
        return
    _HELD_LOCKS.paths = held
    with (root / name).open("a+b") as stream:
        if sys.platform == "win32":
            import msvcrt

            stream.seek(0)
            stream.write(b"\0")
            stream.flush()
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_LOCK, 1)
        else:
            import fcntl

            fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
        held.add(key)
        try:
            yield
        finally:
            held.remove(key)
            if sys.platform == "win32":
                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                fcntl.flock(stream.fileno(), fcntl.LOCK_UN)


def recover_overlay(root: Path) -> None:
    """Restore saved files from an interrupted install before another writer runs."""
    transaction = root / KAGGLE_TRANSACTION
    journal = transaction / "journal.json"
    if transaction.exists():
        _recover_journal(root, transaction, journal)
    for staged in root.glob(f"{KAGGLE_STAGING_PREFIX}*"):
        if staged.is_dir() and not staged.is_symlink():
            shutil.rmtree(staged)


def _recover_journal(root: Path, transaction: Path, journal: Path) -> None:
    if journal.exists() and not (transaction / "committed").exists():
        plan = json.loads(journal.read_text())
        for entry in reversed(plan["files"]):
            target = root / entry["path"]
            backup = transaction / "backup" / entry["path"]
            if backup.exists():
                backup.replace(target)
            elif not entry["existed"]:
                target.unlink(missing_ok=True)
        for relative in reversed(plan["directories"]):
            directory = root / relative
            if directory.exists():
                directory.rmdir()
    journal.unlink(missing_ok=True)
    shutil.rmtree(transaction)


class _OverlayFile(TypedDict):
    path: str
    existed: bool


def install_overlay(root: Path, files: Sequence[tuple[Path, Path]]) -> None:
    """Preflight a file overlay and restore original files if installation fails.

    A journal records each target before mutation. Replacements use same-filesystem
    renames, and the original files remain available until the commit marker exists.
    Callers must hold the acquisition lock and run ``recover_overlay`` on entry.
    """
    plan: list[_OverlayFile] = []
    directories: set[Path] = set()
    targets: set[Path] = set()
    for _, target in files:
        if target in targets:
            raise ValueError(f"Duplicate archive target: {target.name}")
        targets.add(target)
        if target.is_symlink() or (target.exists() and not target.is_file()):
            raise ValueError(f"Archive file conflicts with an existing path: {target}")
        for parent in target.parents:
            if parent == root:
                break
            if parent.is_symlink() or (parent.exists() and not parent.is_dir()):
                raise ValueError(f"Archive directory conflicts with an existing path: {parent}")
            if not parent.exists():
                directories.add(parent)
        plan.append({"path": target.relative_to(root).as_posix(), "existed": target.exists()})
    if targets.intersection(directories):
        raise ValueError("Archive uses the same path as a file and a directory.")
    ordered_directories = sorted(directories, key=lambda path: (len(path.parts), str(path)))
    transaction = root / KAGGLE_TRANSACTION
    transaction.mkdir()
    with (transaction / "journal.tmp").open("w") as journal:
        json.dump(
            {"files": plan, "directories": [str(p.relative_to(root)) for p in ordered_directories]},
            journal,
        )
        journal.flush()
        os.fsync(journal.fileno())
    (transaction / "journal.tmp").replace(transaction / "journal.json")
    try:
        for directory in ordered_directories:
            directory.mkdir()
        for (source, target), entry in zip(files, plan, strict=True):
            if entry["existed"]:
                backup = transaction / "backup" / entry["path"]
                backup.parent.mkdir(parents=True, exist_ok=True)
                target.replace(backup)
            source.replace(target)
        (transaction / "committed").touch()
    except BaseException:
        recover_overlay(root)
        raise
    recover_overlay(root)
