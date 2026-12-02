"""Evidence-graded dataset capability manifests."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

DEFAULT_CAPABILITY_ADAPTER_OWNER = "octosense.datasets.catalog"

ViewMode = Literal["one_view_one_modality", "multi_modal_fusion", "unknown"]
FusionCapability = Literal["none", "true_multi_modal_fusion", "unknown"]
DeclarationEvidenceLevel = Literal["sidecar_declared", "unknown"]
CapabilityState = Literal["sidecar_declared", "unknown"]


@dataclass(frozen=True)
class DatasetCapabilityManifest:
    """One evidence-graded dataset capability row.

    A row describes a concrete materialized config variant. It intentionally keeps
    dataset-family modality declarations separate from current adapter view mode.
    """

    dataset_id: str
    declared_modalities: tuple[str, ...]
    materialized_modalities: tuple[str, ...]
    variant: str
    task: str
    adapter_owner: str
    build_owner: str
    view_mode: ViewMode
    fusion_capability: FusionCapability
    declaration_evidence_level: DeclarationEvidenceLevel
    registration_state: CapabilityState
    materialization_state: CapabilityState
    fusion_evidence_state: CapabilityState
    verification_state: CapabilityState
    comparability_state: CapabilityState
    evidence: tuple[str, ...] = field(default_factory=tuple)
    sample_limited: bool | None = None
    implementation_extra: tuple[str, ...] = field(default_factory=tuple)
    missing_modality: tuple[str, ...] = field(default_factory=tuple)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "dataset_id": self.dataset_id,
            "declared_modalities": list(self.declared_modalities),
            "materialized_modalities": list(self.materialized_modalities),
            "variant": self.variant,
            "task": self.task,
            "adapter_owner": self.adapter_owner,
            "build_owner": self.build_owner,
            "view_mode": self.view_mode,
            "fusion_capability": self.fusion_capability,
            "declaration_evidence_level": self.declaration_evidence_level,
            "registration_state": self.registration_state,
            "materialization_state": self.materialization_state,
            "fusion_evidence_state": self.fusion_evidence_state,
            "verification_state": self.verification_state,
            "comparability_state": self.comparability_state,
            "evidence": list(self.evidence),
            "sample_limited": self.sample_limited,
            "implementation_extra": list(self.implementation_extra),
            "missing_modality": list(self.missing_modality),
        }


__all__ = [
    "DEFAULT_CAPABILITY_ADAPTER_OWNER",
    "DatasetCapabilityManifest",
]
