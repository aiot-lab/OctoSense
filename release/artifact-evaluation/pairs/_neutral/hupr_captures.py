"""Stage one published HuPR capture at a time for either paired experiment."""

import re
import shutil
import subprocess
import tarfile
import tempfile
from collections.abc import Iterable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath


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
