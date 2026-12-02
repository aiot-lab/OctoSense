"""Private environment probing helpers."""

from __future__ import annotations

import importlib.metadata
import platform
import sys
from typing import Any, Literal, Protocol

DisplayMode = Literal["terminal", "notebook", "plain"]

__all__ = ["collect_runtime_env", "detect_display_mode"]


class _SupportsIsatty(Protocol):
    def isatty(self) -> bool: ...


def _safe_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "not_installed"
    except Exception as exc:
        return f"error:{type(exc).__name__}"


def _torch_mps_available(torch_module: Any) -> bool:
    backends = getattr(torch_module, "backends", None)
    mps_backend = getattr(backends, "mps", None)
    is_available = getattr(mps_backend, "is_available", None)
    return bool(is_available()) if callable(is_available) else False


def _probe_value(probe: Any) -> str:
    try:
        return str(probe())
    except Exception as exc:
        return f"error:{type(exc).__name__}"


def detect_display_mode(stream: _SupportsIsatty | None = None) -> DisplayMode:
    """Classify the current display environment for internal console rendering."""

    if stream is not None and bool(getattr(stream, "isatty", lambda: False)()):
        return "terminal"
    try:
        import IPython
    except ImportError:
        return "plain"
    get_shell = getattr(IPython, "get_ipython", None)
    shell = get_shell() if callable(get_shell) else None
    if shell is not None and getattr(shell, "kernel", None) is not None:
        return "notebook"
    return "plain"


def collect_runtime_env(*, extra: dict[str, Any] | None = None) -> dict[str, str]:
    """Collect software versions and query available Torch accelerator backends.

    Args:
        extra (dict, optional): Additional fields overriding automatically collected
            values with matching keys.

    Returns:
        dict[str, str]: Python/platform/NumPy/Torch versions, CUDA/cuDNN information,
            and CUDA/MPS availability. Missing Torch yields ``"unavailable"`` while
            unexpected probe errors record ``"error:<ExceptionType>"``; all keys and
            values are stringified. This does not run a model.
    """
    payload: dict[str, Any] = {
        "python": f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}",
        "platform": platform.platform(),
        "numpy": _safe_version("numpy"),
        "torch": _safe_version("torch"),
    }
    try:
        import torch
    except ImportError:
        payload["torch_cuda"] = "unavailable"
        payload["torch_cudnn"] = "unavailable"
        payload["cuda"] = "unavailable"
        payload["mps"] = "unavailable"
    except Exception as exc:
        error_tag = f"error:{type(exc).__name__}"
        payload["torch_cuda"] = error_tag
        payload["torch_cudnn"] = error_tag
        payload["cuda"] = error_tag
        payload["mps"] = error_tag
        payload["torch_probe_error"] = f"{type(exc).__name__}: {exc}"
    else:
        payload["torch_cuda"] = _probe_value(lambda: torch.version.cuda or "none")
        payload["torch_cudnn"] = _probe_value(
            lambda: (
                cudnn
                if (cudnn := torch.backends.cudnn.version()) is not None  # type: ignore[no-untyped-call]
                else "none"
            )
        )
        payload["cuda"] = _probe_value(torch.cuda.is_available)
        payload["mps"] = _probe_value(lambda: _torch_mps_available(torch))

    if extra:
        payload.update(dict(extra))
    return {str(key): str(value) for key, value in payload.items()}
