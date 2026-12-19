"""Check the shared download and prepare inputs without modifying source data."""

from __future__ import annotations

import argparse
import json
import os
import shutil
import tarfile
import tempfile
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

from colab_archive_progress import decompress_zstd

_PAIRS = Path(__file__).resolve().parents[1] / "pairs"
# Full archives in the shared datasets folder, in bytes.
FULL_ARCHIVES = {
    "csi_bench.tar.zst": 42_285_964_518,
    "falldar.tar.zst": 874_306_008,
    "hupr.tar.zst": 69_117_251_374,
    "mmfi.tar.zst": 9_697_388_793,
    "octonet.tar.zst": 2_524_504_269,
    "operanet.tar.zst": 5_861_472_225,
    "signfi.tar.zst": 6_065_258_526,
    "widar3.tar.zst": 89_519_881_391,
    "widargait.tar.zst": 12_290_287_341,
    "xrf55_scene1_wifi_features.tar.zst": 61_557_081_718,
    "xrf55.tar.zst": 24_450_517_988,
}

# Table 2 split membership, hashed with sample IDs sorted within each split.
SPLITS = {
    "widar3": (
        {"train": 7198, "val": 1800, "test": 36450},
        "bf93e9ce1c1f0dd3c937a3c75b226f41501c19989c6487f6573e229cd9eb50f3",
    ),
    "widargait": (
        {"train": 13498, "val": 2249, "test": 6750},
        "f68e272b9ad7774eb1ed967c6c515eff22b5f00254c88cb6edffba5da187e885",
    ),
    "mmfi": (
        {"train": 256608, "val": 64152},
        "aa605d0bfce86211e7c45cc57439944d00c8e87a732ccca3f94fda7c73e80009",
    ),
    "xrf55": (
        {"train": 23100, "test": 9900},
        "66f4b46f7bf4f5263fa6237a4ae501a244636a7595029a7d45baec19ad382a3e",
    ),
    "octonet": (
        {"train": 405, "val": 57, "test": 117},
        "4af5e8dfde9c4d0a334296dc4fe199ed7f2dde71e64f9795da8baf432affcea7",
    ),
    "hupr": (
        {"train": 115800, "val": 12600, "test": 12600},
        "16082c76d14eed5ec518e3b26465a6fb4c6502c65ea29e6f8a55bc0d6a441e35",
    ),
}

_MARKERS = {
    "octonet": ("cut_manual.csv",),
    "widar3": ("metas.csv", "CSI"),
    "widargait": ("CSI",),
    "mmfi": ("E01",),
    "xrf55": ("Scene1/WiFi", "Scene1-part2/WiFi"),
    "hupr": (
        "radar",
        "annotations/hrnet_annot_train.json",
        "annotations/hrnet_annot_val.json",
        "annotations/hrnet_annot_test.json",
    ),
}
_SPECIAL = {
    "hupr": (
        "Linux training uses original HuPR ADC captures. Keep the downloaded archives "
        "available for automatic setup, or reuse a complete raw ADC directory."
    ),
    "xrf55": (
        "Provide the full XRF55 features in "
        "both Scene1/WiFi and Scene1-part2/WiFi with .npy samples."
    ),
}


def _hupr_capture_ids() -> set[int]:
    protocol = _PAIRS / "_neutral/protocol/hupr_resnet18.json"
    splits = json.loads(protocol.read_text())["split"]["file_indexes"]
    return {capture for ids in splits.values() for capture in ids}


def _check_root(dataset: str, root: Path) -> Path:
    if "_t4_default_" in str(root) or (root / "t4_subset.json").exists():
        raise ValueError("Use the full dataset. Compact T4 archives omit samples.")
    missing = []
    for name in _MARKERS[dataset]:
        path = root / name
        present = path.is_file() if name.endswith((".csv", ".json")) else path.is_dir()
        if not present:
            missing.append(name)
    if missing:
        raise FileNotFoundError(
            f"Missing {', '.join(missing)} under {root}. " + _SPECIAL.get(dataset, "")
        )
    if dataset == "hupr":
        for scene in sorted(_hupr_capture_ids()):
            for side in ("hori", "vert"):
                capture = root / "radar" / f"single_{scene}" / side / "adc_data.bin"
                if not capture.is_file() or not capture.stat().st_size:
                    raise FileNotFoundError(f"Missing raw ADC capture {capture}")
    if dataset == "xrf55":
        expected = sum(SPLITS[dataset][0].values())
        counts = [
            sum(p.is_file() for p in (root / scene).glob("*.npy")) for scene in _MARKERS[dataset]
        ]
        if not all(counts) or sum(counts) != expected:
            raise ValueError(f"Expected {expected} XRF55 arrays across both trees, found {counts}")
    return root


def _extract(archive: Path, dataset: str, target: Path) -> Path:
    """Stream regular files into a new private directory, accepting one dataset root."""
    if not archive.is_file():
        raise FileNotFoundError(f"Full archive required at {archive}")
    if not shutil.which("zstd"):
        raise RuntimeError("Install zstd or provide the extracted dataset directory.")
    roots = set()
    marker = _MARKERS[dataset][0]

    def progress(_kind, message, **_):
        print(message, end="\r", flush=True)

    with decompress_zstd(archive, emit=progress, interval=5) as stream:
        with tarfile.open(fileobj=stream, mode="r|") as tar:
            for member in tar:
                name = PurePosixPath(member.name)
                if (
                    name.is_absolute()
                    or ".." in name.parts
                    or not (member.isdir() or member.isfile())
                ):
                    raise ValueError(f"Unsupported archive member {member.name!r}")
                parts = name.parts
                if member.isdir() or "__MACOSX" in parts:
                    continue
                if name.name == "t4_subset.json":
                    raise ValueError("Compact T4 archives omit samples. Use the full archive.")
                if dataset == "mmfi" and "wifi-csi" not in parts:
                    continue
                if (
                    dataset in ("widar3", "widargait")
                    and "CSI" not in parts
                    and name.name != "metas.csv"
                ):
                    continue
                if marker in parts:
                    roots.add(target.joinpath(*parts[: parts.index(marker)]))
                if len(roots) > 1:
                    raise ValueError(f"Multiple dataset roots in {archive.name}")
                tar.extract(member, target, filter="data")
    print()
    if not roots:
        raise ValueError(f"Could not locate {marker} in {archive.name}")
    return _check_root(dataset, roots.pop())


@contextmanager
def original_inputs(
    dataset: str,
    data_root: str,
    *,
    archive_dir: Path | None = None,
) -> Iterator[Path]:
    """Prefer an explicit dataset root. Clean only temporary data created here."""
    if dataset not in _MARKERS:
        raise ValueError(f"Unknown dataset {dataset!r}")
    if data_root:
        yield _check_root(dataset, Path(data_root).expanduser().resolve())
        return
    if dataset in _SPECIAL:
        raise ValueError(_SPECIAL[dataset])
    if archive_dir is None:
        raise ValueError(f"Provide the full extracted directory for {dataset}.")
    with tempfile.TemporaryDirectory(prefix=f"original-{dataset}-") as scratch:
        yield _extract(archive_dir / f"{dataset}.tar.zst", dataset, Path(scratch))


def _check_downloads(
    archives: Path | None,
    data: Path,
    datasets=(),
    *,
    check_all=True,
    training=True,
    hupr_source="raw_adc",
) -> dict[str, tuple[Path, Path | None]]:
    """Plan every input and collect all layout and archive errors before extraction."""
    if hupr_source not in {"raw_adc", "radar_map"}:
        raise ValueError(f"Unknown HuPR representation: {hupr_source}")
    plan = {}
    problems = []
    required = set(FULL_ARCHIVES) if check_all else set()
    if check_all and archives is None:
        problems.append("Provide the directory containing the 11 full dataset archives.")
    targets = dict.fromkeys(datasets or _MARKERS) if training else ()
    for name in targets:
        if name not in _MARKERS:
            problems.append(f"Unknown dataset {name!r}")
            continue
        dest = data / name
        archive = None
        try:
            if name == "xrf55" and not dest.exists() and (data / "xrf55-all").is_dir():
                dest = data / "xrf55-all"
            if name == "hupr" and hupr_source == "radar_map":
                if archives is None:
                    raise FileNotFoundError("Colab training requires hupr.tar.zst.")
                archive = archives / "hupr.tar.zst"
                required.add(archive.name)
            elif dest.exists() or dest.is_symlink() or archives is None:
                _check_root(name, dest)
            elif name == "hupr":
                if not archives.is_dir():
                    raise FileNotFoundError(f"Missing archive directory {archives}")
                # Raw ADC comes from the pinned upstream release, never from hupr.tar.zst.
            else:
                filename = f"{name}.tar.zst"
                if name == "xrf55":
                    from xrf55_paired_inputs import PAIR_ARCHIVE_NAME

                    filename = PAIR_ARCHIVE_NAME
                    if os.environ.get("OCTOSENSE_T4_PROFILE") == "1":
                        problems.append("Unset OCTOSENSE_T4_PROFILE to prepare all XRF55 samples.")
                archive = archives / filename
                required.add(filename)
            plan[name] = (dest, archive)
        except (OSError, ValueError) as exc:
            problems.append(f"{dest}: {exc}")

    if archives is not None:
        for filename in sorted(required):
            path = archives / filename
            try:
                if not path.is_file():
                    problems.append(f"Missing {path}")
                    continue
                actual = path.stat().st_size
                expected = FULL_ARCHIVES[filename]
                if actual != expected:
                    problems.append(f"{path}: expected {expected:,} bytes, found {actual:,}")
                    continue
                with path.open("rb") as stream:
                    magic = int.from_bytes(stream.read(4), "little")
                if magic != 0xFD2FB528 and not 0x184D2A50 <= magic <= 0x184D2A5F:
                    problems.append(f"{path}: invalid Zstandard header")
            except OSError as exc:
                problems.append(f"{path}: {exc}")
    if any(archive for _, archive in plan.values()) and not shutil.which("zstd"):
        problems.append("Install zstd to unpack the missing dataset directories.")
    if problems:
        raise ValueError("Input checks failed before extraction:\n" + "\n".join(problems))
    if required:
        print(f"Checked sizes and Zstandard headers for {len(required)} full archives.")
    if plan:
        print(f"Checked {len(plan)} training input sources.")
    return plan


def _prepare(dataset: str, dest: Path, archive: Path) -> None:
    """Unpack a checked input without replacing user files."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=f".prepare-{dataset}-") as tmp:
        if dataset == "xrf55":
            from xrf55_paired_inputs import _extract_archive

            root = Path(tmp) / "xrf55"
            _extract_archive(archive, root, lambda _, msg, **kw: print(msg))
            _check_root(dataset, root)
        else:
            root = _extract(archive, dataset, Path(tmp))
        if dest.exists() or dest.is_symlink():
            raise FileExistsError(dest)
        root.rename(dest)


def prepare_inputs(
    data: Path,
    archives: Path | None,
    datasets=(),
    *,
    check_downloads=False,
    training=True,
    hupr_source="raw_adc",
):
    """Check the shared download. Return the session's HuPR map cache only in Colab."""
    plan = _check_downloads(
        archives,
        data,
        datasets,
        check_all=check_downloads or not training,
        training=training,
        hupr_source=hupr_source,
    )
    hupr = plan.pop("hupr", None)
    if hupr and hupr_source == "raw_adc":
        dest, _ = hupr
        if not dest.exists():
            from hupr_adc import prepare_adc

            prepare_adc(dest, archives, _hupr_capture_ids())
            _check_root("hupr", dest)
        print(f"HuPR input layout OK · raw ADC · {dest}")
    for name, (dest, archive) in plan.items():
        if archive is not None:
            _prepare(name, dest, archive)
        print(f"{name} input layout OK · {dest}")
    if hupr and hupr_source == "radar_map":
        from hupr_colab_inputs import prepare_hupr_archive

        def progress(kind, message, **_):
            print(message, end="\r" if kind == "progress" else "\n", flush=True)

        _, archive = hupr
        print(f"HuPR · precomputed radar maps · {archive}", flush=True)
        return prepare_hupr_archive(
            archive,
            cache_parent=os.getenv("OCTOSENSE_LOCAL_CACHE_DIR") or tempfile.gettempdir(),
            capture_ids=_hupr_capture_ids(),
            frame_count=sum(SPLITS["hupr"][0].values()),
            emit=progress,
        )
    return None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare the full evaluation inputs on CPU.")
    parser.add_argument("--data", required=True, type=Path, help="Parent of dataset directories")
    parser.add_argument("--archives", type=Path, help="Directory of downloaded full archives")
    parser.add_argument("datasets", nargs="*", help="Dataset names (default: all)")
    args = parser.parse_args()
    data = args.data.expanduser().resolve()
    archives = args.archives.expanduser().resolve() if args.archives else None
    unknown = set(args.datasets) - _MARKERS.keys()
    if unknown:
        parser.error(f"Unknown datasets: {sorted(unknown)}")
    try:
        prepare_inputs(
            data,
            archives,
            args.datasets,
            check_downloads=not args.datasets and archives is not None,
        )
    except (OSError, RuntimeError, ValueError, tarfile.TarError) as exc:
        parser.exit(1, f"{exc}\n")
