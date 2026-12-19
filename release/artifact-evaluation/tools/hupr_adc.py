"""Prepare the Table 2 HuPR raw ADC split on Linux, one pinned archive at a time."""

from __future__ import annotations

import hashlib
import shutil
import stat
import tempfile
import time
import zipfile
from http.client import HTTPException
from pathlib import Path, PurePosixPath
from urllib.error import URLError
from urllib.request import Request, urlopen

_REVISION = "9524c3b09040f8bd9f307cef9aeb999075be7109"
_BASE = f"https://huggingface.co/datasets/nirajpkini/HuPR/resolve/{_REVISION}"
_VIEW_BYTES = 600 * 192 * 4 * 256 * 2 * 2  # frames, chirps, channels, samples, I/Q, int16
_CHUNK = 8 * 1024**2

# Pinned file sizes and object IDs. LFS uses SHA-256, ordinary Git blobs use SHA-1.
_ANNOTATIONS = (
    ("test", 8720121, "df999a967c120b9ce4a7dc531049b29336f6fa98"),
    ("train", 80104654, "0829f4c42ad93b142acf7e6083442b03eb0dbb50a7ef9083b4558483190fbdf2"),
    ("val", 8713655, "a1859bb9497e57b6b928efa4a7bd0d49c98141a3"),
)
_RADAR = (
    ("1-10", 7021074536, "8fd235e71aac41e9eda043b7af30d3650f53e990f311240df549e5489ed2bf6b"),
    ("11-20", 7076625426, "5b87ac9ea00f13b14433ecd2447e493d18f3b9478d40cd4c618dd6a5a4f436fa"),
    ("21-30", 7035714454, "9eef3f3e37b1a22329db1525c63eae367a2981adf4a48cea6fa1c4c51f5b1e21"),
    ("31-40", 7071127610, "56b466828950463882c4646afe864e97547d9e7e0a84b03dc7bbd8302eb0986c"),
    ("41-50", 7051014015, "777eed2c450bffd238f1e3ce95385e391d0258f70f90c9b8a94de3eb89a2835d"),
    ("51-60", 7087383436, "3700e44596b7e299413922a45232143c1b85954cdc3e3bd33e063c6877d47a67"),
    ("61-70", 7127386361, "ddb941da1ccaa2399484cf7a3728c7bfbd9c4aed6b8a5fb704317ca78183c8be"),
    ("71-80", 7030520468, "b781a03aa51c6cb6e88a46c7223583f0a5205d1815fe83bc1b7d8b1af5ac5acc"),
    ("81-90", 7063825751, "b6a48e87e271fb20bde1a7b52e9bd512022f3bed0f1bf6546127a2e3003f5375"),
    ("91-100", 7084920432, "e5f85ff19efd471430a66415d30bdaf304aaf60b439f7193edf5c6b0aeffdf09"),
    ("101-110", 7078858597, "a1cfef4a7c23f707d03c09c9f15ee1ad218f27f9caa3e779cf2c2f09e001d818"),
    ("111-120", 7041323045, "c0b24d8cfe767a316932aa9785b3f392e8d9431259c55a887f9d9076744e33cf"),
    ("121-130", 7015725781, "fae4e06812ab1fd268abc27b062822f35103a0a8ab38eaf9802e8433db72ab24"),
    ("131-140", 7025973200, "aaf0cdacf45b0c2e93f47dacbcdb03cd4f99ebb3d66f4d0137a244fb91345331"),
    ("141-150", 7030583961, "90358a4e3bc36b961d6821091226e97a372d23070d1229a2323a559b7ee0c4a0"),
    ("151-160", 7035036177, "a7e027b9513a4d1d00a4d7b33d28fbb045327242a3c89aa035a06812841eb202"),
    ("161-170", 7021811486, "1e153ced99dd900f98f87041263b1f7640241e43689c54a7f34b8529927c4ea8"),
    ("171-180", 7027425470, "2f3ac1b18c45fdc7f20f1c57110caabbff7179aded7ade19e928823b9f7ba6a3"),
    ("181-190", 7047666832, "d13a22bcaaff5af7c0dad1aa023b5bbb774a7d6f9d28117a4b008409f900e589"),
    ("191-200", 6959000145, "8947cf491c8d35bf64525699e0378139514a405a32ac992411f650e9d6ea7739"),
    ("201-210", 6938879048, "24bd8d2eaa7972dae28516c1262e45cf923a9fe67f7cfcf5a667d3b9a51b7d02"),
    ("211-220", 6952357199, "f102104f8146a7df1b7e9a41d07b901efddfce3840195cd96370d9d299dc4b7b"),
    ("221-230", 6936544064, "2d8160a87e3173824ea2c798f2c12c84ca1d5bf4ce4fc32d4afdbb8084df4e99"),
    ("231-240", 7020407900, "86dad8c5cc406da91a85d09f285788ebf422118f67cad7f3a83a0301e06ea6a5"),
    ("241-250", 7011744126, "4da236f24efd911ab3558efb6059165fb51fb32a069c2f207c73b9ef19d8698a"),
    ("251-260", 7009571882, "3f4077859e132ed61748307ab9929cf9688a7d6cc2305fbe244f7afb479e7870"),
    ("261-270", 7030771647, "40728cb88982f22dc3c931a3634fa3c755f64ef5381eda536dd2d36e24a4ea01"),
    ("271-276", 4219048368, "19af37adda636bd93986c96b98fa14fb71765d9b80c20483a63484123c740823"),
)


def _download(name: str, path: Path, size: int) -> None:
    """Resume interrupted transfers, including when a server ignores Range."""
    for attempt in range(4):
        offset = path.stat().st_size if path.exists() else 0
        request = Request(f"{_BASE}/{name}", headers={"Accept-Encoding": "identity"})
        if offset:
            request.add_header("Range", f"bytes={offset}-")
        try:
            with urlopen(request, timeout=120) as response:
                if response.status == 200:
                    offset = 0
                elif response.status != 206 or response.headers.get("Content-Range") != (
                    f"bytes {offset}-{size - 1}/{size}"
                ):
                    raise ValueError(f"Invalid download range for {name}")
                with path.open("ab" if offset else "wb") as out:
                    while chunk := response.read(_CHUNK):
                        if out.tell() + len(chunk) > size:
                            raise ValueError(f"Oversized download for {name}")
                        out.write(chunk)
        except (URLError, HTTPException, TimeoutError, ConnectionError):
            pass  # Redirect URLs in network exceptions may contain temporary credentials.
        if path.exists() and path.stat().st_size == size:
            return
        if attempt < 3:
            time.sleep(2**attempt)
    raise RuntimeError(f"Could not download HuPR {name}. Retry or supply archives/hupr/{name}.")


def _source(cache: Path, scratch: Path, name: str, size: int, oid: str) -> Path:
    path = cache / name
    if not path.exists() and not path.is_symlink():
        path = scratch / Path(name).name
        _download(name, path, size)
    if not path.is_file() or path.stat().st_size != size:
        raise ValueError(f"Unexpected HuPR file size for {name}")
    digest = (
        hashlib.sha256()
        if len(oid) == 64
        else hashlib.sha1(f"blob {size}\0".encode(), usedforsecurity=False)
    )
    with path.open("rb") as stream:
        while chunk := stream.read(_CHUNK):
            digest.update(chunk)
    if digest.hexdigest() != oid:
        raise ValueError(f"HuPR checksum mismatch for {name}")
    return path


def _extract(path: Path, radar: Path, captures: set[int]) -> None:
    wanted = {
        (f"single_{scene}", side, "adc_data.bin") for scene in captures for side in ("hori", "vert")
    }
    with zipfile.ZipFile(path) as archive:
        for member in archive.infolist():
            name = PurePosixPath(member.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in member.filename:
                raise ValueError(f"Unsafe member in {path.name}")
            key = name.parts[-3:]
            if key not in wanted:
                continue
            target = radar.joinpath(*key)
            if target.exists() or stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError(f"Duplicate or linked HuPR member {target.name} in {path.name}")
            if member.file_size != _VIEW_BYTES:
                raise ValueError(f"Unexpected ADC size for {name}")
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(member) as src, target.open("xb") as dst:
                shutil.copyfileobj(src, dst, _CHUNK)
            if target.stat().st_size != _VIEW_BYTES:
                raise ValueError(f"Truncated ADC file for {name}")
    for key in sorted(wanted):
        if not radar.joinpath(*key).is_file():
            raise ValueError(f"Missing {'/'.join(key)} in {path.name}")


def prepare_adc(destination: Path, archives: Path, capture_ids: set[int]) -> None:
    """Reuse archives/hupr/{annotations,radar} offline or fetch missing files."""
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(destination)
    cache = archives / "hupr"
    jobs = []
    for span, size, oid in _RADAR:
        first, last = map(int, span.split("-"))
        selected = capture_ids.intersection(range(first, last + 1))
        if selected:
            jobs.append((f"radar/radar_seq_{span}.zip", size, oid, selected))
    if not jobs or set().union(*(job[3] for job in jobs)) != capture_ids:
        raise ValueError("Invalid HuPR capture selection")
    destination.parent.mkdir(parents=True, exist_ok=True)
    largest = max((n for name, n, _, _ in jobs if not (cache / name).is_file()), default=0)
    required = 2 * _VIEW_BYTES * len(capture_ids) + sum(n for _, n, _ in _ANNOTATIONS) + largest
    if shutil.disk_usage(destination.parent).free < required:
        raise OSError(f"HuPR raw ADC requires at least {required / 1e9:.2f} GB of free space")

    with tempfile.TemporaryDirectory(dir=destination.parent, prefix=".hupr-") as tmp:
        scratch = Path(tmp)
        staged = scratch / "hupr"
        (staged / "annotations").mkdir(parents=True)
        for split, size, oid in _ANNOTATIONS:
            name = f"annotations/hrnet_annot_{split}.json"
            source = _source(cache, scratch, name, size, oid)
            if source.parent == scratch:
                source.rename(staged / name)
            else:
                shutil.copyfile(source, staged / name)
        for index, (name, size, oid, selected) in enumerate(jobs, 1):
            print(f"HuPR raw ADC [{index}/{len(jobs)}] {name}", flush=True)
            source = _source(cache, scratch, name, size, oid)
            _extract(source, staged / "radar", selected)
            if source.parent == scratch:
                source.unlink()
        if destination.exists() or destination.is_symlink():
            raise FileExistsError(destination)
        staged.rename(destination)
