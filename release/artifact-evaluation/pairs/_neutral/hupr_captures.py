"""Stage one published HuPR capture at a time for either paired experiment."""

import re
import json
import os
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


CAPTURE_CACHE_ENV = "OCTOSENSE_HUPR_CAPTURE_CACHE"


def archive_identity(archive):
    path = Path(archive).resolve()
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns}


def shared_capture_paths(archive, required):
    """Use only a complete, source-bound cache published by the notebook owner."""
    location = os.environ.get(CAPTURE_CACHE_ENV)
    if not location or archive is None or required is None:
        return {}
    root = Path(location)
    try:
        receipt = json.loads((root / "capture_receipt.json").read_text())
        if receipt.get("source") != archive_identity(archive):
            return {}
        paths = {int(key): root / "radar_maps" / f"single_{int(key)}.pkl"
                 for key in receipt["sizes"]}
        if not set(required) <= paths.keys():
            return {}
        if any(not path.is_file() or path.stat().st_size != receipt["sizes"][str(key)]
               for key, path in paths.items()):
            return {}
        return paths
    except (OSError, ValueError, KeyError, TypeError):
        return {}


@contextmanager
def iter_hupr_captures(
    dataset_root: Path, archive: Path | None = None, *, required_ids: Iterable[int] | None = None
) -> Iterator[Iterator[tuple[int, Path]]]:
    """Yield a one-capture HuPR directory with the official shared annotations."""
    dataset_root = Path(dataset_root)
    required = set(required_ids) if required_ids is not None else None
    with tempfile.TemporaryDirectory(prefix="hupr-capture-") as scratch:
        root = Path(scratch)
        for split in ("train", "val", "test"):
            path = dataset_root / "annotations" / f"hrnet_annot_{split}.json"
            if not path.is_file():
                raise FileNotFoundError(f"Missing shared HuPR annotation: {path.name}")
        def staging_path(capture: int, filename: str) -> Path:
            capture_root = root / str(capture)
            maps = capture_root / "radar_maps"
            maps.mkdir(parents=True)
            (capture_root / "annotations").symlink_to(
                (dataset_root / "annotations").resolve(), target_is_directory=True
            )
            return maps / filename

        pattern = re.compile(r"single_(\d+)\.pkl")
        local = {
            int(match[1]): path
            for path in (dataset_root / "radar_maps").glob("single_*.pkl")
            if (match := pattern.fullmatch(path.name)) and path.is_file()
        }

        if required is not None and not required <= local.keys():
            local = shared_capture_paths(archive, required) or local

        def captures() -> Iterator[tuple[int, Path]]:
            if archive is None or (required is not None and required <= local.keys()):
                if required is not None and required - local.keys():
                    raise FileNotFoundError(
                        f"Missing shared HuPR radar maps: {sorted(required - local.keys())}"
                    )
                if not local:
                    raise FileNotFoundError("Missing shared HuPR radar_maps/single_*.pkl captures")
                for capture, path in sorted(local.items()):
                    if required is None or capture in required:
                        staged = staging_path(capture, path.name)
                        staged.symlink_to(path.resolve())
                        yield capture, staged
                        staged.unlink()
                return
            with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as process:
                assert process.stdout is not None
                seen = set()
                try:
                    with tarfile.open(fileobj=process.stdout, mode="r|", bufsize=1024**2) as tar:
                        for member in tar:
                            name = PurePosixPath(member.name)
                            match = pattern.fullmatch(name.name)
                            if not match or name.parent.name != "radar_maps" or not member.isfile():
                                continue
                            capture = int(match[1])
                            if required is not None and capture not in required:
                                continue
                            if capture in seen:
                                raise ValueError(f"Duplicate HuPR radar map: {name.name}")
                            seen.add(capture)
                            staged = staging_path(capture, name.name)
                            if shutil.disk_usage(staged.parent).free < member.size + 1024**3:
                                raise OSError(
                                    f"HuPR capture {capture} needs {member.size} bytes plus "
                                    "1 GiB staging reserve; insufficient temporary disk space"
                                )
                            with tar.extractfile(member) as source, staged.open("wb") as output:
                                shutil.copyfileobj(source, output, length=1024**2)
                            yield capture, staged
                            staged.unlink()
                    # tarfile stops at the first end marker; drain the stream for zstd's checksum.
                    while process.stdout.read(1024**2):
                        pass
                    if process.wait():
                        raise OSError(f"Could not decompress the shared HuPR archive: {archive}")
                    if not seen or (required is not None and required - seen):
                        raise FileNotFoundError(
                            f"Missing shared HuPR radar maps: {sorted((required or set()) - seen)}"
                        )
                finally:
                    if process.poll() is None:
                        process.kill()
                    process.stdout.close()

        iterator = captures()
        try:
            yield iterator
        finally:
            iterator.close()
