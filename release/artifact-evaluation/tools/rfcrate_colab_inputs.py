"""Prepare the shared UWB2 input using the pinned RF-CRATE author notebook."""

import ast
import errno
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

from colab_events import run_setup_logged

COMMIT = "8713663abd8578683544c0cf9c40c61064e8f06e"
REPOSITORY = "https://github.com/aiot-lab/RF-CRATE.git"
NOTEBOOK = "Open_Datasets/OPERAnet/README.ipynb"
PICKLE_NAME = "OPERAnet_UWB2_Activity_Recognition_Database.pkl"


def _git(root, *args):
    return subprocess.check_output(["git", "--no-replace-objects", "-C", str(root), *args])


def verify_official(official):
    """Require a pinned Git checkout whose study files match the author commit."""
    official = Path(official)
    if official.is_symlink() or not (official / ".git").exists():
        raise ValueError(f"Expected a Git checkout of RF-CRATE at {official}")
    official = official.resolve()
    root, head = _git(official, "rev-parse", "--show-toplevel", "HEAD").decode().splitlines()
    if Path(root).resolve() != official or head != COMMIT:
        raise ValueError(f"Expected RF-CRATE commit {COMMIT} at {official}")

    status = _git(official, "status", "--porcelain", "--untracked-files=all", "--ignored", "-z")
    for entry in filter(None, status.decode().split("\0")):
        path = Path(entry[3:])
        if entry[:2] in ("??", "!!") and "__pycache__" in path.parts and path.suffix == ".pyc":
            continue
        raise ValueError(f"RF-CRATE checkout has unexpected files or changes: {entry}")

    # Git status ignores changes in explicitly hidden index entries.
    index = _git(official, "ls-files", "-v", "-z")
    if any(entry and entry[:1] != b"H" for entry in index.split(b"\0")):
        raise ValueError("RF-CRATE checkout has hidden index entries")
    return official


def fetch_official(cache_dir):
    """Fetch or reuse the author's pinned RF-CRATE Git checkout."""
    cache_dir = Path(cache_dir).expanduser().resolve()
    target = cache_dir / f"RF-CRATE-git-{COMMIT}"
    if target.exists() or target.is_symlink():
        return verify_official(target)

    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=cache_dir) as directory:
        stage = Path(directory) / "source"
        stage.mkdir()
        _git(stage, "init", "-q")
        _git(stage, "fetch", "--depth", "1", REPOSITORY, COMMIT)
        _git(stage, "checkout", "--detach", "FETCH_HEAD")
        try:
            stage.rename(target)
        except OSError as error:
            if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                raise
    return verify_official(target)


def _author_preparation(notebook):
    cells = json.loads(notebook.read_text(encoding="utf-8"))["cells"]
    sources = ["".join(cell["source"]) for cell in cells if cell["cell_type"] == "code"]
    matching = [code for code in sources if f"pickle.dump({Path(PICKLE_NAME).stem}," in code]
    if len(matching) != 1:
        raise ValueError("Expected one UWB2 preparation cell in the RF-CRATE notebook")
    code = matching[0]
    assignments = [
        node
        for node in ast.parse(code).body
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "act_recognition_exp_indexes"
            for target in node.targets
        )
    ]
    if len(assignments) != 1:
        raise ValueError("Expected one experiment index list in the UWB2 preparation cell")
    indices = ast.literal_eval(assignments[0].value)
    return code, {f"uwb2_exp{index:03d}.csv" for index in indices}


def _stage_csv(archive, target, expected):
    target.mkdir()
    sizes = {}
    with subprocess.Popen(["zstd", "-dc", str(archive)], stdout=subprocess.PIPE) as proc:
        try:
            with tarfile.open(fileobj=proc.stdout, mode="r|") as tar:
                for member in tar:
                    name = Path(member.name).name
                    if name not in expected or not member.isfile():
                        continue
                    if name in sizes:
                        raise ValueError(f"Duplicate UWB2 file in archive: {name}")
                    # Write only the known basenames into the staging directory.
                    with tar.extractfile(member) as source, (target / name).open("xb") as output:
                        shutil.copyfileobj(source, output)
                    sizes[name] = member.size
            # Some tar writers pad the stream beyond the end marker.
            while proc.stdout.read(1024 * 1024):
                pass
        finally:
            proc.stdout.close()
        if proc.wait():
            raise RuntimeError("Failed to decompress the OPERAnet archive")
    missing = sorted(name for name in expected if not sizes.get(name))
    if missing:
        raise ValueError(f"Missing or empty UWB2 source CSVs: {missing}")


def _file_identity(path):
    info = path.stat()
    return [info.st_size, info.st_mtime_ns]


def prepare_data(archive, official, data_root, reference_python, *, log_path=None):
    """Prepare the author's pickle once. Keep the extracted CSVs only until it exists."""
    archive, data_root = Path(archive).resolve(), Path(data_root).resolve()
    data_root.parent.mkdir(parents=True, exist_ok=True)
    target = data_root / PICKLE_NAME
    archive_identity = [str(archive), *_file_identity(archive)]
    if not data_root.exists():
        code, expected = _author_preparation(official / NOTEBOOK)
        with tempfile.TemporaryDirectory(dir=data_root.parent) as directory:
            stage = Path(directory)
            _stage_csv(archive, stage / "uwb2", expected)
            if _file_identity(archive) != archive_identity[1:]:
                raise ValueError(f"OPERAnet archive changed while being read: {archive}")
            run_setup_logged(
                [str(reference_python), "-I", "-u", "-"],
                log_path=log_path or data_root.parent / "preparation.log",
                input=code,
                text=True,
                cwd=stage,
                check=True,
            )
            prepared = stage / PICKLE_NAME
            if not prepared.is_file() or not prepared.stat().st_size:
                raise RuntimeError(f"Author preparation did not produce {PICKLE_NAME}")
            ready = stage / "ready"
            ready.mkdir()
            prepared.rename(ready / PICKLE_NAME)
            (ready / ".uwb2-inputs.json").write_text(
                json.dumps(
                    {
                        "archive": archive_identity,
                        "commit": COMMIT,
                        "pickle": _file_identity(ready / PICKLE_NAME),
                    }
                )
            )
            try:
                ready.rename(data_root)
            except OSError as error:
                if error.errno not in (errno.EEXIST, errno.ENOTEMPTY):
                    raise

    receipt = json.loads((data_root / ".uwb2-inputs.json").read_text())
    if (
        receipt["archive"] != archive_identity
        or receipt["commit"] != COMMIT
        or target.is_symlink()
        or not target.is_file()
        or receipt["pickle"] != _file_identity(target)
    ):
        raise ValueError(f"UWB2 inputs changed. Use a fresh data directory instead of {data_root}")
    return target
