"""Install the recorded RF-CRATE reference environment in an isolated Colab venv."""

import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

from colab_events import run_setup_logged

UV_VERSION = "0.9.13"
REFERENCE_PYTHON = "3.8.20"
FRAMEWORK_PYTHON = "3.12"
REFERENCE_PACKAGES = (
    "numpy==1.24.4",
    "pandas==2.0.3",
    "scipy==1.10.1",
    "matplotlib==3.7.2",
    "opencv-python-headless==4.8.1.78",
    "CSIKit==2.5",
    "einops==0.8.1",
    "lion-pytorch==0.2.2",
    "PyYAML==6.0.2",
    "timm==0.9.7",
    "torch-summary==1.4.5",
    "tqdm==4.65.0",
    "tensorboard==2.13.0",
    "h5py==3.11.0",
    "scikit-learn==1.3.0",
    "PyWavelets==1.4.1",
    "setuptools==75.3.4",
    "wheel==0.45.1",
    "pytorch-complex @ git+https://github.com/soumickmj/pytorch-complex.git@f5d0c3511a3f3c7cb7f138ee7f42a699d3f8209a",
)
REFERENCE_TORCH_PACKAGES = ("torch==2.1.0+cu121", "torchvision==0.16.0+cu121")
# The PyTorch index also lists an incomplete selection of general packages
# (including tqdm); combine both indexes while pinning the CUDA wheel builds.
REFERENCE_INDEX = (
    "--index",
    "https://download.pytorch.org/whl/cu121",
    "--default-index",
    "https://pypi.org/simple",
    "--index-strategy",
    "unsafe-best-match",
)
FRAMEWORK_INDEX = (
    "--index",
    "https://download.pytorch.org/whl/cpu",
    "--default-index",
    "https://pypi.org/simple",
)


def _python_env(work_dir, log_path=None):
    env = dict(
        os.environ, OCTOSENSE_RFCRATE_SETUP_LOG=str(log_path or work_dir / "setup.log"), UV_PYTHON_INSTALL_DIR=str(work_dir / "python"), PYTHONDONTWRITEBYTECODE="1"
    )
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    env.pop("VIRTUAL_ENV", None)
    return env



def _run_setup(command, *, env, **kwargs):
    return run_setup_logged(command, env=env, log_path=env["OCTOSENSE_RFCRATE_SETUP_LOG"],
                            runner=subprocess.run, **kwargs)


def _uv_usable(binary, env):
    if not binary.is_file():
        return False
    try:
        probe = subprocess.run([str(binary), "--version"], env=env, capture_output=True, text=True)
    except OSError:
        return False
    return probe.returncode == 0 and probe.stdout.split()[:2] == ["uv", UV_VERSION]


def _ensure_uv(work_dir, env):
    work_dir.mkdir(parents=True, exist_ok=True)
    target = work_dir / f"uv-{UV_VERSION}"
    binary = target / "bin/uv"
    if _uv_usable(binary, env):
        return str(binary)

    # The kernel already has pip. Install uv's native binary in a private directory
    # so Python's venv/ensurepip and the notebook's package environment stay out of setup.
    with TemporaryDirectory(prefix="uv-bootstrap-", dir=work_dir) as temp_dir:
        staged = Path(temp_dir) / "package"
        _run_setup(
            [
                sys.executable,
                "-m",
                "pip",
                "install",
                "--disable-pip-version-check",
                "--no-deps",
                "--only-binary=:all:",
                "--target",
                str(staged),
                f"uv=={UV_VERSION}",
            ],
            env=env,
            check=True,
        )
        if not _uv_usable(staged / "bin/uv", env):
            raise RuntimeError(f"The uv {UV_VERSION} wheel did not provide a usable uv binary.")
        if target.is_dir() and not target.is_symlink():
            shutil.rmtree(target)
        else:
            target.unlink(missing_ok=True)
        staged.rename(target)
    return str(binary)


def _venv_usable(root, python, version, env):
    if not python.is_file() or not (root / "pyvenv.cfg").is_file():
        return False
    check = (
        "import sys; from pathlib import Path; "
        "expected = tuple(map(int, sys.argv[2].split('.'))); "
        "valid = Path(sys.prefix).resolve() == Path(sys.argv[1]).resolve() "
        "and sys.version_info[:len(expected)] == expected; "
        "sys.exit(0 if valid else 1)"
    )
    try:
        probe = subprocess.run(
            [str(python), "-I", "-c", check, str(root), version], env=env, capture_output=True
        )
    except OSError:
        return False
    return probe.returncode == 0


def _ensure_venv(uv, root, version, env):
    python = root / "bin/python"
    if _venv_usable(root, python, version, env):
        return python
    _run_setup([uv, "python", "install", "--no-bin", version], env=env, check=True)
    _run_setup(
        [
            uv,
            "venv",
            "--clear",
            "--no-project",
            "--managed-python",
            "--no-python-downloads",
            "--python",
            version,
            str(root),
        ],
        env=env,
        check=True,
    )
    if not _venv_usable(root, python, version, env):
        raise RuntimeError(f"Unable to create the Python {version} environment at {root}.")
    return python


def ensure_reference_python(work_dir, official_root, *, log_path=None):
    """Return the reference Python, installing or repairing its dependencies."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The reference environment requires a Linux x86_64 Colab runtime.")
    work_dir = Path(work_dir).expanduser().resolve()
    env = _python_env(work_dir, log_path)
    uv = _ensure_uv(work_dir, env)
    python = _ensure_venv(uv, work_dir / "reference", REFERENCE_PYTHON, env)
    _run_setup(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            *REFERENCE_INDEX,
            *REFERENCE_TORCH_PACKAGES,
            *REFERENCE_PACKAGES,
        ],
        env=env,
        check=True,
    )
    checks = (
        "import sys, torch, torchvision, numpy; "
        "assert sys.version_info[:3] == (3, 8, 20); "
        "assert torch.__version__ == '2.1.0+cu121'; "
        "assert torchvision.__version__ == '0.16.0+cu121'; "
        "assert numpy.__version__ == '1.24.4'; "
        "import torchcomplex, timm, cv2, h5py, sklearn, pywt; "
        "from torch.utils.tensorboard import SummaryWriter; "
        "sys.path.insert(0, sys.argv[1]); import Datasets, Models, func_utils"
    )
    _run_setup([str(python), "-c", checks, str(official_root)], env=env, check=True)
    _run_setup([uv, "pip", "check", "--python", str(python)], env=env, check=True)
    return python


def ensure_framework_python(work_dir, repo, wheel, *, log_path=None):
    """Use the notebook's OctoSense or install the same candidate for Python 3.12."""
    work_dir = Path(work_dir).expanduser().resolve()
    env = _python_env(work_dir, log_path)
    env["CUDA_VISIBLE_DEVICES"] = ""
    probe_env = env.copy()
    if wheel is None:
        probe_env["PYTHONPATH"] = str(repo / "src")
    check = "from octosense.datasets.builtin.operanet.rfcrate_reproduction import export"
    probe = subprocess.run([sys.executable, "-c", check], env=probe_env, capture_output=True)
    if probe.returncode == 0:
        return Path(sys.executable)

    uv = _ensure_uv(work_dir, env)
    python = _ensure_venv(uv, work_dir / "framework", FRAMEWORK_PYTHON, env)
    _run_setup(
        [
            uv,
            "pip",
            "install",
            "--python",
            str(python),
            *FRAMEWORK_INDEX,
            "--index-strategy",
            "unsafe-best-match",
            "--reinstall-package",
            "octosense",
            str(wheel or repo),
        ],
        env=env,
        check=True,
    )
    _run_setup([str(python), "-c", check], env=env, check=True)
    return python
