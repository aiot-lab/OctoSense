"""Metadata-only indexing for the per-record OctoNet public release.

Filename fields identify source records, not physical subjects or synchronized
frames. This module never decodes pickle data or reconstructs legacy CSV cuts.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import asdict, dataclass
from pathlib import PurePosixPath
from typing import NotRequired, TypedDict

SCHEMA_VERSION = "octonet-record-files-v1"
FMCW_TOKENS = frozenset({"mmWave", "mmwave"})


class ManifestEntry(TypedDict):
    """Source identity and checksum fields in an OctoNet release manifest."""

    path: str
    node_id: int
    source_modality_token: str
    scene_id: str
    user_id: str
    activity: str
    trial_id: str
    timestamp: str
    size_bytes: int
    modality: str
    sha256: str
    sensor: NotRequired[str]


class OmittedEntry(TypedDict):
    path: str
    size_bytes: int
    sensor: str
    reason: NotRequired[str]


class ReleaseManifest(TypedDict):
    schema_version: str
    repository: str
    revision: str
    files: list[ManifestEntry]
    selection: NotRequired[ReleaseSelection]
    omitted: NotRequired[list[OmittedEntry]]
    license: NotRequired[str]
    attribution_url: NotRequired[str]
    evidence: NotRequired[dict[str, object]]


class ReleaseSelection(TypedDict):
    node_ids: list[int]
    activities: list[str]
    users: list[str | int]
    scenes: list[str | int]


@dataclass(frozen=True)
class ReleaseFile:
    """Describe a source file without asserting payload validity.

    Attributes:
        path (str): Relative POSIX path in the pinned source repository.
        node_id (int): Node identifier declared by the filename.
        source_modality_token (str): Original case-sensitive modality token.
        scene_id (str): Source scene identifier.
        user_id (str): Source user field; not verified physical identity.
        activity (str): Activity label declared by the filename.
        trial_id (str): Source trial identifier.
        timestamp (str): Uninterpreted filename timestamp.
        size_bytes (int): Declared size; zero remains visible as missing evidence.
    """

    path: str
    node_id: int
    source_modality_token: str
    scene_id: str
    user_id: str
    activity: str
    trial_id: str
    timestamp: str
    size_bytes: int

    @property
    def modality(self) -> str:
        """Return the representation family without merging Vayyar and FMCW."""
        return (
            "fmcw_point_cloud"
            if self.source_modality_token in FMCW_TOKENS
            else self.source_modality_token
        )

    def to_dict(self) -> dict[str, object]:
        """Return serializable source facts and the normalized representation."""
        return {**asdict(self), "modality": self.modality}


def parse_release_file(path: str, size_bytes: int) -> ReleaseFile:
    """Parse seven filename fields from an official release inventory entry.

    Args:
        path (str): Relative repository path; absolute and parent paths are rejected.
        size_bytes (int): Nonnegative declared file size in bytes.

    Returns:
        ReleaseFile: Source metadata without payload or synchronization claims.

    Raises:
        ValueError: If the path, filename, node identifier, or size is invalid.
    """
    posix = PurePosixPath(path)
    if not path or posix.is_absolute() or ".." in posix.parts or "\\" in path:
        raise ValueError("Release paths must be relative POSIX paths without parent traversal")
    if isinstance(size_bytes, bool) or not isinstance(size_bytes, int) or size_bytes < 0:
        raise ValueError("Release size_bytes must be a nonnegative integer")
    fields = posix.stem.split("_", 6)
    if len(fields) != 7 or not all(fields):
        raise ValueError(
            "Release filenames require node, modality, scene, user, activity, trial, timestamp"
        )
    node, modality, scene, user, activity, trial, timestamp = fields
    if not node.isdecimal() or int(node) < 1:
        raise ValueError("Release filename node must be a positive integer")
    return ReleaseFile(
        path, int(node), modality, scene, user, activity, trial, timestamp, size_bytes
    )


def select_fmcw_files(
    files: Iterable[ReleaseFile],
    *,
    node_ids: Iterable[int],
    activities: Iterable[str],
    users: Iterable[str],
    scenes: Iterable[str],
) -> tuple[ReleaseFile, ...]:
    """Select both official FMCW tokens while retaining zero-size entries.

    Args:
        files (Iterable[ReleaseFile]): Parsed inventory entries.
        node_ids (Iterable[int]): Required source nodes.
        activities (Iterable[str]): Selected activity names.
        users (Iterable[str]): Selected source user fields.
        scenes (Iterable[str]): Selected source scene fields.

    Returns:
        tuple[ReleaseFile, ...]: Path-sorted matching files. Missing nodes and
        zero-size files require later validation; this is not a sample builder.

    Raises:
        ValueError: If a selector is empty or selected paths are duplicated.
    """
    nodes, labels = set(node_ids), set(activities)
    user_ids, scene_ids = set(map(str, users)), set(map(str, scenes))
    if not all((nodes, labels, user_ids, scene_ids)):
        raise ValueError("Release selectors must be explicit and nonempty")
    selected = sorted(
        (
            f
            for f in files
            if f.source_modality_token in FMCW_TOKENS
            and f.node_id in nodes
            and f.activity in labels
            and f.user_id in user_ids
            and f.scene_id in scene_ids
        ),
        key=lambda f: f.path,
    )
    if len({f.path for f in selected}) != len(selected):
        raise ValueError("Release inventory contains duplicate selected paths")
    return tuple(selected)
