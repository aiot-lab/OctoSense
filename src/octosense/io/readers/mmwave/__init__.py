"""Lazy catalog-backed mmwave reader exports."""

from octosense.io.readers import _load_modality_member, _modality_exports

__all__ = _modality_exports("mmwave")


def __getattr__(name: str) -> object:
    """Load a public reader class when it is first requested."""
    value = _load_modality_member("mmwave", name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    """List the catalog-backed public reader classes."""
    return sorted(set(globals()) | set(__all__))
