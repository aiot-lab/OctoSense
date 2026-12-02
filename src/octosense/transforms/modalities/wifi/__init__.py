"""WiFi modality transform owners."""

# Import the FallDar owner once for direct package users. Registry bootstrap
# also discovers this module, but this keeps the task-specific public owner
# usable without importing the legacy flat compatibility surface.
from .falldar import FallDarCSIInput

__all__ = ["FallDarCSIInput"]
