"""Install the recorded RF-CRATE reference environment in an isolated Colab venv."""

import os
import platform
import subprocess
import sys
from pathlib import Path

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


def ensure_reference_python(work_dir, official_root):
    """Return the reference Python, installing or repairing its dependencies."""
    if platform.system() != "Linux" or platform.machine() != "x86_64":
        raise RuntimeError("The reference environment requires a Linux x86_64 Colab runtime.")
    work_dir = Path(work_dir).expanduser().resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    # Keep the installer and reference dependencies outside the notebook kernel.
    installer = work_dir / "installer"
    installer_python = installer / "bin" / "python"
    if not installer_python.is_file():
        subprocess.run([sys.executable, "-m", "venv", str(installer)], check=True)
    subprocess.run(
        [
            str(installer_python),
            "-m",
            "pip",
            "install",
            "--disable-pip-version-check",
            "uv==0.9.13",
        ],
        check=True,
    )
    uv = [str(installer_python), "-m", "uv"]
    env = dict(
        os.environ, UV_PYTHON_INSTALL_DIR=str(work_dir / "python"), PYTHONDONTWRITEBYTECODE="1"
    )
    env.pop("PYTHONPATH", None)
    env.pop("PYTHONHOME", None)
    subprocess.run([*uv, "python", "install", "3.8.20"], env=env, check=True)
    reference = work_dir / "reference"
    python = reference / "bin" / "python"
    if not python.is_file():
        subprocess.run([*uv, "venv", "--python", "3.8.20", str(reference)], env=env, check=True)
    subprocess.run(
        [
            *uv,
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
    subprocess.run([str(python), "-c", checks, str(official_root)], env=env, check=True)
    subprocess.run([*uv, "pip", "check", "--python", str(python)], env=env, check=True)
    return python


def ensure_framework_python(work_dir, repo, wheel):
    """Use the notebook's OctoSense or install the same candidate for Python 3.12."""
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="")
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    if wheel is None:
        env["PYTHONPATH"] = str(repo / "src")
    check = "from octosense.datasets.builtin.operanet.rfcrate_reproduction import export"
    probe = subprocess.run([sys.executable, "-c", check], env=env, capture_output=True)
    if probe.returncode == 0:
        return Path(sys.executable)

    # The reference environment setup already installed uv in this directory.
    uv = [str(work_dir / "installer/bin/python"), "-m", "uv"]
    env["UV_PYTHON_INSTALL_DIR"] = str(work_dir / "python")
    python = work_dir / "framework/bin/python"
    if not python.is_file():
        subprocess.run(
            [*uv, "venv", "--python", "3.12", str(python.parent.parent)], env=env, check=True
        )
    subprocess.run(
        [
            *uv,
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
    subprocess.run([str(python), "-c", check], env=env, check=True)
    return python
