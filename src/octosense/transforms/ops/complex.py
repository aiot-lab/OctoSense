"""Complex-value primitive transforms."""

import time

import numpy as np
import torch

from octosense.core import TransformRecord
from octosense.core.contracts import AxisContract
from octosense.core.errors import DimensionError
from octosense.io.semantics.metadata import CoordinateAxis
from octosense.io.semantics.schema import AxisMetadata, AxisSchema
from octosense.io.tensor import RadioTensor
from octosense.transforms.core.base import BaseTransform
from octosense.transforms.core.registry import registered_operator


@registered_operator(
    required_axes=[],
    description="Extract amplitude and phase channels from complex-valued tensors.",
)
class AmplitudePhase(BaseTransform):
    """Extract amplitude and phase from complex RadioTensor.

    Converts complex values to real-valued amplitude + phase channels.
    """

    def __init__(self) -> None:
        """Configure amplitude and wrapped-phase extraction."""
        super().__init__()

    @property
    def input_contract(self) -> AxisContract:
        """Requires complex input dtype."""
        return AxisContract(
            required_axes=[],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Output has new feature axis with 2 channels.

        Note: This transform adds a 'feature' axis rather than replacing one.
        """
        return AxisContract(
            add_axes=["feature"],
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Stack magnitude and wrapped phase into a trailing feature axis.

        Args:
            x (RadioTensor): Complex input without an existing conflicting feature axis.

        Returns:
            RadioTensor: Real data shaped ``(*x.shape, 2)`` with feature coordinates
                ``["amplitude", "phase"]``. Phase is in radians. Metadata is copied and
                a transform provenance record is always appended, including inside
                ``TrackMeta(False)``.

        Raises:
            DimensionError: If input is not complex.
            ValueError: If an existing ``feature`` axis conflicts with the appended axis.
        """
        # 1. Validate dtype
        if not x.dtype.is_complex:
            raise DimensionError(f"AmplitudePhase requires complex dtype, got {x.dtype}")

        # 2. Calculate amplitude and phase using internal tensor kernels
        data = x.as_tensor()
        amplitude = torch.abs(data)
        phase = torch.angle(data)

        # 3. Stack along new feature dimension
        amp_phase = torch.stack([amplitude, phase], dim=-1)

        # 4. Update axis schema
        new_axes = list(x.axis_schema.axes) + ["feature"]
        axis_metadata = dict(x.axis_schema.axis_metadata)
        axis_metadata["feature"] = AxisMetadata(
            "feature",
            None,
            "Amplitude/phase feature channels",
        )
        new_schema = AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

        # 5. Update metadata
        new_metadata = x.metadata.copy()

        # Add feature coordinate axis
        new_metadata.coords["feature"] = CoordinateAxis(
            axis_name="feature",
            values=np.array(["amplitude", "phase"]),
            unit=None,
        )

        # Append transform provenance
        new_metadata.transforms.append(
            TransformRecord(
                name="AmplitudePhase",
                params={},
                timestamp=time.time(),
            )
        )

        # 6. Create output
        return RadioTensor(
            data=amp_phase,
            axis_schema=new_schema,
            metadata=new_metadata,
        )


@registered_operator(
    required_axes=[],
    description="Convert complex-valued tensors to magnitude-only real tensors.",
)
class Magnitude(BaseTransform):
    """Convert complex RadioTensor to magnitude (real-valued)."""

    def __init__(self) -> None:
        """Configure magnitude extraction."""
        super().__init__()

    @property
    def input_contract(self) -> AxisContract:
        """Require complex-valued input without restricting axis names."""
        return AxisContract(
            required_axes=[],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Preserve all input axes after magnitude extraction."""
        return AxisContract()

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Return absolute complex magnitudes with copied metadata.

        Args:
            x (RadioTensor): Complex input of any shape.

        Returns:
            RadioTensor: Real-valued magnitudes with the input shape and schema.

        Raises:
            DimensionError: If input is not complex.
        """
        if not x.dtype.is_complex:
            raise DimensionError(f"Magnitude requires complex dtype, got {x.dtype}")

        data = x.as_tensor()
        magnitude = torch.abs(data)

        new_metadata = x.metadata.copy()
        new_metadata.transforms.append(
            TransformRecord(
                name="Magnitude",
                params={},
                timestamp=time.time(),
            )
        )

        return RadioTensor(
            data=magnitude,
            axis_schema=x.axis_schema,
            metadata=new_metadata,
        )


@registered_operator(
    required_axes=[],
    description="Extract real and imaginary channels from complex-valued tensors.",
)
class RealImag(BaseTransform):
    """Extract real and imaginary channels from a complex RadioTensor."""

    def __init__(self) -> None:
        super().__init__()

    @property
    def input_contract(self) -> AxisContract:
        """Require complex-valued input without restricting axis names."""
        return AxisContract(
            required_axes=[],
            dtype_constraint="complex",
        )

    @property
    def output_contract(self) -> AxisContract:
        """Append a trailing 2-channel ``feature`` axis."""
        return AxisContract(
            add_axes=["feature"],
        )

    def forward(self, x: RadioTensor) -> RadioTensor:
        """Stack real and imaginary parts into a trailing ``feature`` axis."""
        if not x.dtype.is_complex:
            raise DimensionError(f"RealImag requires complex dtype, got {x.dtype}")

        data = x.as_tensor()
        real_imag = torch.stack([data.real, data.imag], dim=-1)

        new_axes = list(x.axis_schema.axes) + ["feature"]
        axis_metadata = dict(x.axis_schema.axis_metadata)
        axis_metadata["feature"] = AxisMetadata(
            "feature",
            None,
            "Real/imaginary feature channels",
        )
        new_schema = AxisSchema(tuple(new_axes), axis_metadata=axis_metadata)

        new_metadata = x.metadata.copy()
        new_metadata.coords["feature"] = CoordinateAxis(
            axis_name="feature",
            values=np.array(["real", "imag"]),
            unit=None,
        )
        new_metadata.transforms.append(
            TransformRecord(
                name="RealImag",
                params={},
                timestamp=time.time(),
            )
        )

        return RadioTensor(
            data=real_imag,
            axis_schema=new_schema,
            metadata=new_metadata,
        )


__all__ = ["AmplitudePhase", "Magnitude", "RealImag"]
