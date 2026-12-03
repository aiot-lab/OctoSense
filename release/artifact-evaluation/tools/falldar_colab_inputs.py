"""Prepare the raw FallDar archive layouts used by the Colab release."""

from pathlib import Path


def _validate_capture(root: Path) -> None:
    import octosense as octo

    dataset = octo.datasets.load(
        "falldar", modalities=["wifi"], variant="full",
        representation="raw_csi", task="fall-detection", path=root,
    )
    signal, _ = dataset[0]
    signal.validate()


def resolve_falldar_root(base_dir: Path, root_marker: str = "dat") -> Path:
    """Normalize a local extraction and verify a labeled raw CSI recording.

    The released archive uses raw_data/<date>/*.dat. The dataset reader expects
    dat/<date>/*.dat. Renaming the extracted directory preserves capture bytes,
    filenames, collection dates and the adjacent metadata files.
    """
    if root_marker != "dat":
        raise ValueError(f"Unexpected FallDar root marker: {root_marker!r}")
    base_dir = Path(base_dir)
    candidates = sorted({
        path.parent
        for name in ("dat", "raw_data")
        for path in base_dir.rglob(name)
        if path.is_dir() and any(path.rglob("*.dat"))
    })
    if len(candidates) != 1:
        found = ", ".join(str(path) for path in candidates) or "none"
        raise FileNotFoundError(
            f"Expected one FallDar raw recording root under {base_dir}; found {found}. "
            "Provide the authorized raw archive with dat/<date>/*.dat or "
            "raw_data/<date>/*.dat. Prepared arrays do not contain these recordings."
        )
    root = candidates[0]
    raw = root / "raw_data"
    canonical = root / "dat"
    renamed = False
    if not canonical.exists():
        raw.rename(canonical)
        renamed = True
    try:
        _validate_capture(root)
    except Exception as exc:
        if renamed:
            canonical.rename(raw)
        raise ValueError(
            f"FallDar raw input preflight failed at {root}: {exc}. "
            "Check that DAT files retain the author's date directories and filenames "
            "and can be decoded by the Intel 5300 reader."
        ) from exc
    if renamed:
        print(f"[DATA] FallDar local layout normalized: {raw} -> {canonical}")
    print(f"[DATA] FallDar raw CSI and published activity label verified at {root}")
    return root
