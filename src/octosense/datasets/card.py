"""Strict schema parser and source resolver for builtin dataset cards."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal, cast

SOURCE_KINDS: frozenset[str] = frozenset(
    {
        "http",
        "http_archive",
        "gdown",
        "kaggle",
        "ftp_archive",
        "huggingface_chunked_tar",
        "huggingface_files",
        "manual",
    }
)

_ACCESS_KINDS = frozenset({"public_download", "application_required", "manual_only"})
_CARD_CORE_KEYS = frozenset(
    {
        "schema_version",
        "dataset_id",
        "display_name",
        "paper",
        "license",
        "access",
        "storage",
        "modalities",
        "variants",
        "default",
    }
)
_TOP_LEVEL_KEYS = _CARD_CORE_KEYS | frozenset({"sources"})
_SOURCES_FILE_KEYS = frozenset({"schema_version", "dataset_id", "sources"})
_PAPER_KEYS = frozenset({"title", "url", "authors", "citation_text"})
_LICENSE_KEYS = frozenset({"name", "spdx_id", "source_url", "redistribution_allowed"})
_ACCESS_KEYS = frozenset({"kind", "release_url", "application_url"})
_STORAGE_KEYS = frozenset({"default_root_subdir"})
_MODALITY_KEYS = frozenset({"sensors", "representations"})
_REPRESENTATION_KEYS = frozenset({"reader_id", "params"})
_SOURCE_REQUIRED_KEYS = frozenset({"kind", "url", "filename"})
_SOURCE_KNOWN_KEYS = _SOURCE_REQUIRED_KEYS | frozenset({"size", "sha256", "md5", "sha1"})
_VARIANT_KEYS = frozenset({"description", "sources"})
_DEFAULT_REQUIRED_KEYS = frozenset({"variant", "modality", "representation", "task"})
_DEFAULT_ALLOWED_KEYS = _DEFAULT_REQUIRED_KEYS | frozenset({"sensor"})


def _require_mapping(value: object, field_name: str) -> dict[str, Any]:
    if not isinstance(value, Mapping):
        raise ValueError(f"card field '{field_name}' must be a mapping")
    return {str(k): v for k, v in value.items()}


def _require_nonempty_str(value: object, field_name: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"card field '{field_name}' must be a non-empty string")
    return value.strip()


def _optional_nonempty_str(value: object, field_name: str) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"card field '{field_name}' must be a non-empty string or null")
    return value.strip()


def _check_keys(
    mapping: Mapping[str, Any],
    *,
    required: frozenset[str],
    allowed: frozenset[str],
    owner: str,
) -> None:
    keys = set(mapping)
    unknown = sorted(keys - allowed)
    if unknown:
        raise ValueError(f"card {owner} contains unknown key(s): {', '.join(unknown)}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"card {owner} is missing required key(s): {', '.join(missing)}")


@dataclass(frozen=True)
class DatasetPaperInfo:
    """Paper citation metadata for a dataset card."""

    title: str
    url: str
    authors: tuple[str, ...]
    citation_text: str
    citation_bibtex: str = ""


@dataclass(frozen=True)
class DatasetLicenseInfo:
    """Objective 4-field data license record for a dataset card."""

    name: str = ""
    spdx_id: str | None = None
    source_url: str | None = None
    redistribution_allowed: bool = False

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "name": self.name,
            "spdx_id": self.spdx_id,
            "source_url": self.source_url,
            "redistribution_allowed": self.redistribution_allowed,
        }


@dataclass(frozen=True)
class DatasetAccessInfo:
    """Structured release access policy for a dataset card."""

    kind: Literal["public_download", "application_required", "manual_only"]
    release_url: str
    application_url: str | None = None
    note: str = ""

    @property
    def public_urls(self) -> tuple[str, ...]:
        """Return release URLs as a tuple for consumers expecting a sequence."""
        return (self.release_url,)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "kind": self.kind,
            "release_url": self.release_url,
            "public_urls": list(self.public_urls),
            "application_url": self.application_url,
            "note": self.note,
        }


@dataclass(frozen=True)
class DatasetStoragePolicy:
    """On-disk storage policy for a dataset card."""

    default_root_subdir: str
    canonical_display_name: str | None = None
    downloads_dirname: str = "_downloads"
    cache_dirname: str = "_octosense_cache"


@dataclass(frozen=True)
class DatasetDownloadPolicy:
    """Derived policy indicating whether OctoSense may automate dataset preparation."""

    allow_automated_download: bool = False
    requires_explicit_opt_in: bool = True
    supported_parts: tuple[str, ...] = field(default_factory=tuple)
    note: str = ""

    def to_dict(self) -> dict[str, Any]:
        """Serialize this record as a dictionary suitable for metadata consumers."""
        return {
            "allow_automated_download": self.allow_automated_download,
            "requires_explicit_opt_in": self.requires_explicit_opt_in,
            "supported_parts": list(self.supported_parts),
            "note": self.note,
        }


@dataclass(frozen=True)
class RepresentationSpec:
    """Declared signal representation under one modality."""

    name: str
    reader_id: str | None = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ModalitySpec:
    """Declared radio modality, optional sensors, and supported representations."""

    name: str
    representations: dict[str, RepresentationSpec]
    sensors: tuple[str, ...] = ()


@dataclass(frozen=True)
class SourceFile:
    """One publisher archive or file declared once in card.sources."""

    source_id: str
    kind: str
    url: str
    filename: str
    size: int | None = None
    sha256: str | None = None
    md5: str | None = None
    sha1: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_download_dict(self) -> dict[str, Any]:
        """Serialize to the flat mapping expected by verified download helpers."""
        payload: dict[str, Any] = {
            "source_id": self.source_id,
            "kind": self.kind,
            "url": self.url,
            "filename": self.filename,
        }
        if self.size is not None:
            payload["size"] = self.size
        if self.sha256 is not None:
            payload["sha256"] = self.sha256
        if self.md5 is not None:
            payload["md5"] = self.md5
        if self.sha1 is not None:
            payload["sha1"] = self.sha1
        payload.update(self.extra)
        return payload


@dataclass(frozen=True)
class VariantSpec:
    """One organization or scale form of the dataset release."""

    name: str
    description: str
    sources: dict[str, tuple[str, ...]]


@dataclass(frozen=True)
class DefaultSelection:
    """Default selectors applied when omitted from datasets.load()."""

    variant: str
    modality: str
    representation: str
    task: str
    sensor: str | None = None


@dataclass(frozen=True)
class DatasetCard:
    """Validated dataset card declared by a builtin ``card.yaml``."""

    schema_version: int
    dataset_id: str
    display_name: str
    paper: DatasetPaperInfo
    license: DatasetLicenseInfo
    access: DatasetAccessInfo
    storage: DatasetStoragePolicy
    modalities: dict[str, ModalitySpec]
    sources: dict[str, SourceFile]
    variants: dict[str, VariantSpec]
    default: DefaultSelection

    @property
    def default_root_subdir(self) -> str:
        """Return the dataset storage subdirectory declared by this card."""
        return self.storage.default_root_subdir

    @property
    def supported_variants(self) -> tuple[str, ...]:
        """Return the declared variant identifiers in card order."""
        return tuple(self.variants)

    @property
    def download(self) -> DatasetDownloadPolicy:
        """Return the derived automated-download policy for this dataset."""
        return DatasetDownloadPolicy(
            allow_automated_download=(self.access.kind == "public_download"),
            requires_explicit_opt_in=True,
            supported_parts=tuple(self.variants),
        )


def _parse_stream_key(
    stream_key: str,
    modalities: Mapping[str, ModalitySpec],
    *,
    owner: str,
) -> tuple[str, str | None, str]:
    parts = stream_key.split("/")
    if len(parts) == 2:
        mod_name, rep_name = parts
        sensor_name = None
    elif len(parts) == 3:
        mod_name, sensor_name, rep_name = parts
    else:
        raise ValueError(
            f"card {owner} has invalid stream key {stream_key!r}; "
            "expected '<modality>/<representation>' or '<modality>/<sensor>/<representation>'"
        )
    mod = modalities.get(mod_name)
    if mod is None:
        raise ValueError(
            f"card {owner} references undeclared modality {mod_name!r} in {stream_key!r}"
        )
    if mod.sensors:
        if sensor_name is None or sensor_name not in mod.sensors:
            raise ValueError(
                f"card {owner} stream key {stream_key!r} must specify a declared sensor "
                f"from {list(mod.sensors)}"
            )
    elif sensor_name is not None:
        raise ValueError(
            f"card {owner} stream key {stream_key!r} specifies sensor {sensor_name!r}, "
            f"but modality {mod_name!r} declares no sensors"
        )
    if rep_name not in mod.representations:
        raise ValueError(
            f"card {owner} references undeclared representation {rep_name!r} in {stream_key!r}"
        )
    return mod_name, sensor_name, rep_name


def _parse_sources_mapping(sources_raw_obj: object) -> dict[str, SourceFile]:
    sources_raw = _require_mapping(sources_raw_obj, "sources")
    sources: dict[str, SourceFile] = {}
    for source_id, src_val in sources_raw.items():
        src_map = _require_mapping(src_val, f"sources.{source_id}")
        missing = sorted(_SOURCE_REQUIRED_KEYS - set(src_map))
        if missing:
            raise ValueError(
                f"card sources.{source_id} is missing required key(s): {', '.join(missing)}"
            )
        kind = src_map["kind"]
        if not isinstance(kind, str) or kind not in SOURCE_KINDS:
            raise ValueError(
                f"card sources.{source_id}.kind must be one of {sorted(SOURCE_KINDS)}, got {kind!r}"
            )
        size = src_map.get("size")
        if kind == "manual":
            if size is not None and (type(size) is not int or size <= 0):
                raise ValueError(
                    f"card sources.{source_id}.size must be a "
                    f"positive integer or null, got {size!r}"
                )
        else:
            if type(size) is not int or size <= 0:
                raise ValueError(
                    f"card sources.{source_id}.size must be a positive integer, got {size!r}"
                )
        extra = {k: v for k, v in src_map.items() if k not in _SOURCE_KNOWN_KEYS}
        sources[source_id] = SourceFile(
            source_id=source_id,
            kind=kind,
            url=_require_nonempty_str(src_map["url"], f"sources.{source_id}.url"),
            filename=_require_nonempty_str(src_map["filename"], f"sources.{source_id}.filename"),
            size=size,
            sha256=_optional_nonempty_str(src_map.get("sha256"), f"sources.{source_id}.sha256"),
            md5=_optional_nonempty_str(src_map.get("md5"), f"sources.{source_id}.md5"),
            sha1=_optional_nonempty_str(src_map.get("sha1"), f"sources.{source_id}.sha1"),
            extra=extra,
        )
    return sources


def parse_sources(
    payload: Mapping[str, Any],
    *,
    expected_dataset_id: str | None = None,
) -> dict[str, SourceFile]:
    """Validate and parse a ``sources.yaml`` sidecar payload."""
    root = _require_mapping(payload, "sources_file")
    _check_keys(
        root,
        required=_SOURCES_FILE_KEYS,
        allowed=_SOURCES_FILE_KEYS,
        owner="sources.yaml",
    )
    schema_version = root["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(f"sources.yaml requires schema_version=1, got {schema_version!r}")
    declared_id = _require_nonempty_str(root["dataset_id"], "sources.yaml dataset_id")
    if expected_dataset_id is not None and declared_id != expected_dataset_id:
        raise ValueError(
            f"sources.yaml dataset_id {declared_id!r} does not match card dataset_id "
            f"{expected_dataset_id!r}"
        )
    return _parse_sources_mapping(root["sources"])


def parse_card(
    payload: Mapping[str, Any],
    *,
    sources_payload: Mapping[str, Any] | None = None,
    citation_bibtex: str = "",
) -> DatasetCard:
    """Validate and parse a schema_version=1 dataset card payload."""
    root = _require_mapping(payload, "card")
    if sources_payload is not None:
        if "sources" in root:
            raise ValueError(
                "card root must not declare inline 'sources' when dedicated sources.yaml is used"
            )
        _check_keys(root, required=_CARD_CORE_KEYS, allowed=_CARD_CORE_KEYS, owner="root")
    else:
        _check_keys(root, required=_TOP_LEVEL_KEYS, allowed=_TOP_LEVEL_KEYS, owner="root")

    schema_version = root["schema_version"]
    if type(schema_version) is not int or schema_version != 1:
        raise ValueError(f"card requires schema_version=1, got {schema_version!r}")

    dataset_id = _require_nonempty_str(root["dataset_id"], "dataset_id")
    display_name = _require_nonempty_str(root["display_name"], "display_name")

    # paper
    paper_raw = _require_mapping(root["paper"], "paper")
    _check_keys(paper_raw, required=_PAPER_KEYS, allowed=_PAPER_KEYS, owner="paper")
    authors_raw = paper_raw["authors"]
    if not isinstance(authors_raw, list) or not authors_raw:
        raise ValueError("card field 'paper.authors' must be a non-empty list")
    authors = tuple(_require_nonempty_str(a, "paper.authors[]") for a in authors_raw)
    paper = DatasetPaperInfo(
        title=_require_nonempty_str(paper_raw["title"], "paper.title"),
        url=_require_nonempty_str(paper_raw["url"], "paper.url"),
        authors=authors,
        citation_text=_require_nonempty_str(paper_raw["citation_text"], "paper.citation_text"),
        citation_bibtex=citation_bibtex,
    )

    # license
    lic_raw = _require_mapping(root["license"], "license")
    _check_keys(lic_raw, required=_LICENSE_KEYS, allowed=_LICENSE_KEYS, owner="license")
    if not isinstance(lic_raw["redistribution_allowed"], bool):
        raise ValueError("card field 'license.redistribution_allowed' must be a boolean")
    license_info = DatasetLicenseInfo(
        name=_require_nonempty_str(lic_raw["name"], "license.name"),
        spdx_id=_optional_nonempty_str(lic_raw["spdx_id"], "license.spdx_id"),
        source_url=_optional_nonempty_str(lic_raw["source_url"], "license.source_url"),
        redistribution_allowed=lic_raw["redistribution_allowed"],
    )

    # access
    acc_raw = _require_mapping(root["access"], "access")
    _check_keys(
        acc_raw,
        required=frozenset({"kind", "release_url"}),
        allowed=_ACCESS_KEYS,
        owner="access",
    )
    acc_kind = acc_raw["kind"]
    if not isinstance(acc_kind, str) or acc_kind not in _ACCESS_KINDS:
        raise ValueError(
            f"card access.kind must be one of {sorted(_ACCESS_KINDS)}, got {acc_kind!r}"
        )
    app_url = _optional_nonempty_str(acc_raw.get("application_url"), "access.application_url")
    if app_url is not None and acc_kind != "application_required":
        raise ValueError(
            "card access.application_url is only allowed when kind='application_required'"
        )
    access_info = DatasetAccessInfo(
        kind=cast(Literal["public_download", "application_required", "manual_only"], acc_kind),
        release_url=_require_nonempty_str(acc_raw["release_url"], "access.release_url"),
        application_url=app_url,
    )

    # storage
    sto_raw = _require_mapping(root["storage"], "storage")
    _check_keys(sto_raw, required=_STORAGE_KEYS, allowed=_STORAGE_KEYS, owner="storage")
    storage_policy = DatasetStoragePolicy(
        default_root_subdir=_require_nonempty_str(
            sto_raw["default_root_subdir"], "storage.default_root_subdir"
        )
    )

    # modalities
    from octosense.io.readers._catalog import reader_catalog_by_id

    known_readers = reader_catalog_by_id()
    mods_raw = _require_mapping(root["modalities"], "modalities")
    if not mods_raw:
        raise ValueError("card field 'modalities' must not be empty")
    modalities: dict[str, ModalitySpec] = {}
    for mod_name, mod_val in mods_raw.items():
        mod_map = _require_mapping(mod_val, f"modalities.{mod_name}")
        _check_keys(
            mod_map,
            required=frozenset({"representations"}),
            allowed=_MODALITY_KEYS,
            owner=f"modalities.{mod_name}",
        )
        sensors_raw = mod_map.get("sensors")
        sensors: tuple[str, ...] = ()
        if sensors_raw is not None:
            if not isinstance(sensors_raw, list) or not sensors_raw:
                raise ValueError(f"card modalities.{mod_name}.sensors must be a non-empty list")
            sensor_list = [
                _require_nonempty_str(s, f"modalities.{mod_name}.sensors[]") for s in sensors_raw
            ]
            if len(sensor_list) != len(set(sensor_list)):
                raise ValueError(f"card modalities.{mod_name}.sensors contains duplicates")
            sensors = tuple(sensor_list)
        reps_raw = _require_mapping(
            mod_map["representations"], f"modalities.{mod_name}.representations"
        )
        if not reps_raw:
            raise ValueError(f"card modalities.{mod_name}.representations must not be empty")
        reps: dict[str, RepresentationSpec] = {}
        for rep_name, rep_val in reps_raw.items():
            rep_map = (
                {}
                if rep_val is None
                else _require_mapping(rep_val, f"modalities.{mod_name}.representations.{rep_name}")
            )
            _check_keys(
                rep_map,
                required=frozenset(),
                allowed=_REPRESENTATION_KEYS,
                owner=f"modalities.{mod_name}.representations.{rep_name}",
            )
            reader_id = _optional_nonempty_str(
                rep_map.get("reader_id"),
                f"modalities.{mod_name}.representations.{rep_name}.reader_id",
            )
            if reader_id is not None and reader_id not in known_readers:
                raise ValueError(
                    f"card modalities.{mod_name}.representations.{rep_name}.reader_id "
                    f"references unknown reader {reader_id!r}"
                )
            params_raw = rep_map.get("params")
            params = (
                {}
                if params_raw is None
                else _require_mapping(
                    params_raw, f"modalities.{mod_name}.representations.{rep_name}.params"
                )
            )
            reps[rep_name] = RepresentationSpec(name=rep_name, reader_id=reader_id, params=params)
        modalities[mod_name] = ModalitySpec(name=mod_name, representations=reps, sensors=sensors)

    # sources
    if sources_payload is not None:
        sources = parse_sources(sources_payload, expected_dataset_id=dataset_id)
    else:
        sources = _parse_sources_mapping(root["sources"])

    # variants
    variants_raw = _require_mapping(root["variants"], "variants")
    if not variants_raw:
        raise ValueError("card field 'variants' must not be empty")
    variants: dict[str, VariantSpec] = {}
    referenced_sources: set[str] = set()
    for var_name, var_val in variants_raw.items():
        var_map = _require_mapping(var_val, f"variants.{var_name}")
        _check_keys(
            var_map, required=_VARIANT_KEYS, allowed=_VARIANT_KEYS, owner=f"variants.{var_name}"
        )
        desc = _require_nonempty_str(var_map["description"], f"variants.{var_name}.description")
        var_sources_raw = _require_mapping(var_map["sources"], f"variants.{var_name}.sources")
        if not var_sources_raw:
            raise ValueError(f"card variants.{var_name}.sources must not be empty")
        var_sources: dict[str, tuple[str, ...]] = {}
        for stream_key, sid_list in var_sources_raw.items():
            _parse_stream_key(stream_key, modalities, owner=f"variants.{var_name}.sources")
            if not isinstance(sid_list, list):
                raise ValueError(
                    f"card variants.{var_name}.sources.{stream_key} must be a list of source ids"
                )
            resolved_ids: list[str] = []
            for sid in sid_list:
                sid_str = _require_nonempty_str(sid, f"variants.{var_name}.sources.{stream_key}[]")
                if sid_str not in sources:
                    raise ValueError(
                        f"card variants.{var_name}.sources.{stream_key} "
                        f"references unknown source {sid_str!r}"
                    )
                resolved_ids.append(sid_str)
                referenced_sources.add(sid_str)
            var_sources[stream_key] = tuple(resolved_ids)
        variants[var_name] = VariantSpec(name=var_name, description=desc, sources=var_sources)

    unreferenced = sorted(set(sources) - referenced_sources)
    if unreferenced:
        raise ValueError(f"card declares unreferenced source(s): {', '.join(unreferenced)}")

    if access_info.kind == "public_download":
        manual_refs = sorted(sid for sid in referenced_sources if sources[sid].kind == "manual")
        if manual_refs:
            raise ValueError(
                "card with access.kind='public_download' cannot reference manual source(s): "
                f"{', '.join(manual_refs)}"
            )
    else:
        non_manual = sorted(sid for sid, src in sources.items() if src.kind != "manual")
        if non_manual:
            raise ValueError(
                f"card with access.kind={access_info.kind!r} only allows manual sources; "
                f"got non-manual source(s): {', '.join(non_manual)}"
            )

    # default
    def_raw = _require_mapping(root["default"], "default")
    _check_keys(
        def_raw,
        required=_DEFAULT_REQUIRED_KEYS,
        allowed=_DEFAULT_ALLOWED_KEYS,
        owner="default",
    )
    def_variant = _require_nonempty_str(def_raw["variant"], "default.variant")
    if def_variant not in variants:
        raise ValueError(f"card default.variant {def_variant!r} is not declared in variants")
    def_modality = _require_nonempty_str(def_raw["modality"], "default.modality")
    if def_modality not in modalities:
        raise ValueError(f"card default.modality {def_modality!r} is not declared in modalities")
    def_rep = _require_nonempty_str(def_raw["representation"], "default.representation")
    if def_rep not in modalities[def_modality].representations:
        raise ValueError(
            f"card default.representation {def_rep!r} is "
            f"not declared under modalities.{def_modality}"
        )
    def_sensor = _optional_nonempty_str(def_raw.get("sensor"), "default.sensor")
    def_stream = (
        f"{def_modality}/{def_sensor}/{def_rep}"
        if def_sensor is not None
        else f"{def_modality}/{def_rep}"
    )
    _parse_stream_key(def_stream, modalities, owner="default")
    if def_stream not in variants[def_variant].sources:
        raise ValueError(
            f"card default stream {def_stream!r} is not available under variants.{def_variant}"
        )
    if not variants[def_variant].sources[def_stream]:
        raise ValueError(
            f"card default stream {def_stream!r} under "
            f"variants.{def_variant} must reference at least one source"
        )
    def_task = _require_nonempty_str(def_raw["task"], "default.task")
    default_sel = DefaultSelection(
        variant=def_variant,
        modality=def_modality,
        representation=def_rep,
        task=def_task,
        sensor=def_sensor,
    )

    return DatasetCard(
        schema_version=schema_version,
        dataset_id=dataset_id,
        display_name=display_name,
        paper=paper,
        license=license_info,
        access=access_info,
        storage=storage_policy,
        modalities=modalities,
        sources=sources,
        variants=variants,
        default=default_sel,
    )


def resolve_sources(
    card: DatasetCard,
    *,
    variant: str,
    modality: str,
    representation: str,
    sensor: str | None = None,
) -> tuple[SourceFile, ...]:
    """Return the ordered source files required for one (variant,
    modality, [sensor,] representation).
    """
    var = card.variants.get(variant)
    if var is None:
        raise ValueError(
            f"Unknown variant {variant!r} for dataset {card.dataset_id!r}. "
            f"Available: {sorted(card.variants)}"
        )
    stream_key = (
        f"{modality}/{sensor}/{representation}"
        if sensor is not None
        else f"{modality}/{representation}"
    )
    source_ids = var.sources.get(stream_key)
    if source_ids is None:
        raise ValueError(
            f"Stream {stream_key!r} is not declared for {card.dataset_id!r} variant {variant!r}. "
            f"Available streams: {sorted(var.sources)}"
        )
    return tuple(card.sources[sid] for sid in source_ids)


__all__ = [
    "DatasetAccessInfo",
    "DatasetCard",
    "DatasetDownloadPolicy",
    "DatasetLicenseInfo",
    "DatasetPaperInfo",
    "DatasetStoragePolicy",
    "DefaultSelection",
    "ModalitySpec",
    "RepresentationSpec",
    "SOURCE_KINDS",
    "SourceFile",
    "VariantSpec",
    "parse_card",
    "parse_sources",
    "resolve_sources",
]
