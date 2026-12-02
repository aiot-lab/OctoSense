"""Canonical transform operator registry."""

from __future__ import annotations

import inspect
import sys
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from importlib import import_module
from pkgutil import iter_modules
from threading import Condition, RLock, get_ident
from types import MappingProxyType
from typing import Any, Literal, TypeVar

_T = TypeVar("_T", bound=type)


@dataclass(frozen=True)
class OperatorInfo:
    """Registration record for a transform operator."""

    name: str
    required_axes: tuple[str, ...] = ()
    required_meta: tuple[str, ...] = ()
    description: str = ""
    runtime_only: bool = False
    owner: str = ""
    public: bool = True

    def to_manifest_entry(self) -> dict[str, object]:
        """Return a JSON-friendly registry manifest entry."""
        return {
            "name": self.name,
            "owner": self.owner,
            "required_axes": list(self.required_axes),
            "required_meta": list(self.required_meta),
            "runtime_only": self.runtime_only,
            "public": self.public,
            "description": self.description,
        }


@dataclass(frozen=True)
class RegistrySnapshot:
    """Read-only operator metadata and class maps captured at one stable instant."""

    operators: Mapping[str, OperatorInfo]
    classes: Mapping[str, type[object]]


@dataclass
class _BootstrapTransaction:
    """Registry writes staged during one builtin discovery attempt."""

    generation: int
    owner_thread_id: int
    preloaded_modules: dict[str, object]
    operators: dict[str, OperatorInfo] = field(default_factory=dict)
    classes: dict[str, type[object]] = field(default_factory=dict)
    loaded_modules: dict[str, object] = field(default_factory=dict)
    external_modules: dict[str, object] = field(default_factory=dict)
    canonical_modules: dict[str, object] = field(default_factory=dict)
    waiter_count: int = 0


_BootstrapState = Literal["idle", "running", "complete"]


@dataclass(frozen=True)
class _RegistryTestSnapshot:
    """Atomic registry/bootstrap snapshot for tests that isolate global state."""

    operators: dict[str, OperatorInfo]
    classes: dict[str, type[object]]
    bootstrap_complete: bool
    bootstrap_state: _BootstrapState
    bootstrap_generation: int
    bootstrap_failures: dict[int, BaseException]
    pending_stages: dict[str, _PendingCanonicalStage]


@dataclass
class _PendingCanonicalStage:
    """Canonical class registrations awaiting a public bootstrap transaction."""

    module: object
    operators: dict[str, OperatorInfo] = field(default_factory=dict)
    classes: dict[str, type[object]] = field(default_factory=dict)


_TRANSFORM_REGISTRY: dict[str, OperatorInfo] = {}
_TRANSFORM_CLASS_REGISTRY: dict[str, type[object]] = {}
_DISCOVERY_PACKAGE_NAMES = (
    "octosense.transforms.ops",
    "octosense.transforms.adapters",
    "octosense.transforms.modalities",
)
_BOOTSTRAP_COMPLETE = False
_BOOTSTRAP_LOCK = RLock()
_BOOTSTRAP_CONDITION = Condition(_BOOTSTRAP_LOCK)
# ``running`` owns one shared staging transaction. Its owner performs imports
# without this lock; canonical definition threads only stage, while public
# extension/read paths wait for the transaction's publish or failure signal.
_BOOTSTRAP_STATE: _BootstrapState = "idle"
_BOOTSTRAP_GENERATION = 0
_BOOTSTRAP_TRANSACTION: _BootstrapTransaction | None = None
_BOOTSTRAP_FAILURES: dict[int, BaseException] = {}
_PENDING_CANONICAL_STAGES: dict[str, _PendingCanonicalStage] = {}


def _is_discovery_module(module_name: str) -> bool:
    return any(
        module_name == package_name or module_name.startswith(f"{package_name}.")
        for package_name in _DISCOVERY_PACKAGE_NAMES
    )


def _capture_definition_module() -> tuple[str, object | None]:
    """Capture the exact module object that evaluated a public decorator factory."""
    frame = inspect.currentframe()
    try:
        factory_frame = frame.f_back if frame is not None else None
        definition_frame = factory_frame.f_back if factory_frame is not None else None
        module_name = (
            definition_frame.f_globals.get("__name__") if definition_frame is not None else None
        )
        if not isinstance(module_name, str):
            return "", None
        return module_name, sys.modules.get(module_name)
    finally:
        del frame


def _duplicate_registration_error(name: str, owner: str, existing_owner: str) -> ValueError:
    return ValueError(
        f"Operator '{name}' is already registered by owner '{existing_owner}'; "
        f"cannot register it for owner '{owner}'."
    )


def _integrity_error(name: str, *, has_info: bool, has_class: bool) -> RuntimeError:
    return RuntimeError(
        f"Operator registry integrity failure for '{name}': "
        f"metadata present={has_info}, class present={has_class}."
    )


def _owner_integrity_error(name: str, owner: str, class_module: str) -> RuntimeError:
    return RuntimeError(
        f"Operator registry integrity failure for '{name}': metadata owner '{owner}' "
        f"does not match class module '{class_module}'."
    )


def _validate_registry_pair(
    operators: dict[str, OperatorInfo], classes: dict[str, type[object]]
) -> None:
    class_only_names = set(classes) - set(operators)
    if class_only_names:
        name = min(class_only_names)
        raise _integrity_error(name, has_info=False, has_class=True)
    for name, cls in classes.items():
        info = operators[name]
        if info.owner != cls.__module__:
            raise _owner_integrity_error(name, info.owner, cls.__module__)


def _validate_live_registry_locked() -> None:
    _validate_registry_pair(_TRANSFORM_REGISTRY, _TRANSFORM_CLASS_REGISTRY)


def _check_class_registration_available(
    name: str,
    owner: str,
    operators: dict[str, OperatorInfo],
    classes: dict[str, type[object]],
) -> None:
    _validate_registry_pair(operators, classes)
    has_info = name in operators
    has_class = name in classes
    if has_info != has_class:
        raise _integrity_error(name, has_info=has_info, has_class=has_class)
    if has_info:
        raise _duplicate_registration_error(name, owner, operators[name].owner)


def _check_metadata_registration_available(
    name: str,
    owner: str,
    operators: dict[str, OperatorInfo],
    classes: dict[str, type[object]],
) -> None:
    _validate_registry_pair(operators, classes)
    has_info = name in operators
    has_class = name in classes
    if has_class and not has_info:
        raise _integrity_error(name, has_info=has_info, has_class=has_class)
    if has_info:
        raise _duplicate_registration_error(name, owner, operators[name].owner)


def _stage_class_registration_locked(
    transaction: _BootstrapTransaction,
    info: OperatorInfo,
    cls: type[object],
    module: object,
) -> None:
    _check_class_registration_available(
        info.name,
        info.owner,
        transaction.operators,
        transaction.classes,
    )

    current_module = sys.modules.get(info.owner)
    if current_module is not None:
        if get_ident() != transaction.owner_thread_id:
            module_name = info.owner
            while _is_discovery_module(module_name):
                external_module = sys.modules.get(module_name)
                if external_module is not None:
                    transaction.external_modules[module_name] = external_module
                    transaction.loaded_modules.pop(module_name, None)
                module_name = module_name.rpartition(".")[0]
        elif info.owner not in transaction.preloaded_modules:
            transaction.loaded_modules[info.owner] = current_module

    try:
        transaction.operators[info.name] = info
        transaction.classes[info.name] = cls
        transaction.canonical_modules[info.owner] = module
    except BaseException:
        transaction.operators.pop(info.name, None)
        transaction.classes.pop(info.name, None)
        if not any(item.owner == info.owner for item in transaction.operators.values()):
            transaction.canonical_modules.pop(info.owner, None)
        raise


def _clone_pending_stages(
    stages: dict[str, _PendingCanonicalStage],
) -> dict[str, _PendingCanonicalStage]:
    return {
        module_name: _PendingCanonicalStage(
            module=stage.module,
            operators=dict(stage.operators),
            classes=dict(stage.classes),
        )
        for module_name, stage in stages.items()
    }


def _purge_stale_pending_locked() -> None:
    """Drop pending pairs whose original module object is no longer import-current."""
    for module_name, stage in tuple(_PENDING_CANONICAL_STAGES.items()):
        if sys.modules.get(module_name) is not stage.module:
            _PENDING_CANONICAL_STAGES.pop(module_name, None)
            continue
        _validate_registry_pair(stage.operators, stage.classes)


def _stage_pending_canonical_locked(
    info: OperatorInfo,
    cls: type[object],
    module: object,
) -> None:
    _purge_stale_pending_locked()
    _check_class_registration_available(
        info.name,
        info.owner,
        _TRANSFORM_REGISTRY,
        _TRANSFORM_CLASS_REGISTRY,
    )
    stage = _PENDING_CANONICAL_STAGES.get(info.owner)
    if stage is None:
        stage = _PendingCanonicalStage(module=module)
        _PENDING_CANONICAL_STAGES[info.owner] = stage
    elif stage.module is not module:
        raise RuntimeError("Stale canonical pending stage survived identity cleanup.")
    _check_class_registration_available(info.name, info.owner, stage.operators, stage.classes)
    stage.operators[info.name] = info
    stage.classes[info.name] = cls


def _merge_pending_stages_into_transaction_locked(transaction: _BootstrapTransaction) -> None:
    _purge_stale_pending_locked()
    for module_name, stage in _PENDING_CANONICAL_STAGES.items():
        for name, info in stage.operators.items():
            _stage_class_registration_locked(
                transaction,
                info,
                stage.classes[name],
                stage.module,
            )
        transaction.canonical_modules[module_name] = stage.module


def _commit_metadata_registration_locked(info: OperatorInfo) -> None:
    _check_metadata_registration_available(
        info.name,
        info.owner,
        _TRANSFORM_REGISTRY,
        _TRANSFORM_CLASS_REGISTRY,
    )
    _TRANSFORM_REGISTRY[info.name] = info


def _commit_class_registration_locked(info: OperatorInfo, cls: type[object]) -> None:
    _check_class_registration_available(
        info.name,
        info.owner,
        _TRANSFORM_REGISTRY,
        _TRANSFORM_CLASS_REGISTRY,
    )
    try:
        _TRANSFORM_REGISTRY[info.name] = info
        _TRANSFORM_CLASS_REGISTRY[info.name] = cls
    except BaseException:
        _TRANSFORM_REGISTRY.pop(info.name, None)
        _TRANSFORM_CLASS_REGISTRY.pop(info.name, None)
        raise


def _publish_bootstrap_transaction_locked(transaction: _BootstrapTransaction) -> None:
    for module_name, module in transaction.canonical_modules.items():
        if sys.modules.get(module_name) is not module:
            raise RuntimeError(
                "Canonical operator registration became stale before bootstrap publish: "
                f"'{module_name}' no longer refers to its staged module object."
            )
    _validate_registry_pair(transaction.operators, transaction.classes)
    class_names = set(transaction.classes)
    operator_names = set(transaction.operators)
    if not class_names.issubset(operator_names):
        missing_info_name = min(class_names - operator_names)
        raise _integrity_error(missing_info_name, has_info=False, has_class=True)

    for name, info in transaction.operators.items():
        if name in transaction.classes:
            _check_class_registration_available(
                name,
                info.owner,
                _TRANSFORM_REGISTRY,
                _TRANSFORM_CLASS_REGISTRY,
            )
        else:
            _check_metadata_registration_available(
                name,
                info.owner,
                _TRANSFORM_REGISTRY,
                _TRANSFORM_CLASS_REGISTRY,
            )

    operators_before = dict(_TRANSFORM_REGISTRY)
    classes_before = dict(_TRANSFORM_CLASS_REGISTRY)
    try:
        _TRANSFORM_REGISTRY.update(transaction.operators)
        _TRANSFORM_CLASS_REGISTRY.update(transaction.classes)
        _validate_live_registry_locked()
    except BaseException:
        _TRANSFORM_REGISTRY.clear()
        _TRANSFORM_REGISTRY.update(operators_before)
        _TRANSFORM_CLASS_REGISTRY.clear()
        _TRANSFORM_CLASS_REGISTRY.update(classes_before)
        raise


def _record_loaded_module(transaction: _BootstrapTransaction, module_name: str) -> None:
    module = sys.modules.get(module_name)
    if module is None:
        return
    with _BOOTSTRAP_CONDITION:
        if _BOOTSTRAP_TRANSACTION is not transaction:
            return
        if module_name in transaction.preloaded_modules:
            return
        if module_name not in transaction.external_modules:
            transaction.loaded_modules[module_name] = module


def _import_discovery_module(transaction: _BootstrapTransaction, module_name: str) -> object:
    module_existed = module_name in sys.modules
    try:
        return import_module(module_name)
    finally:
        if not module_existed:
            _record_loaded_module(transaction, module_name)


def _discover_package(transaction: _BootstrapTransaction, package_name: str) -> None:
    package = _import_discovery_module(transaction, package_name)
    package_paths = getattr(package, "__path__", None)
    if package_paths is None:
        return
    for module_info in iter_modules(package_paths, prefix=f"{package_name}."):
        if module_info.name.rsplit(".", 1)[-1].startswith("_"):
            continue
        _import_discovery_module(transaction, module_info.name)
        if module_info.ispkg:
            _discover_package(transaction, module_info.name)


def _discover_builtin_operators(transaction: _BootstrapTransaction) -> None:
    for package_name in _DISCOVERY_PACKAGE_NAMES:
        _discover_package(transaction, package_name)


def _cleanup_bootstrap_modules(transaction: _BootstrapTransaction) -> None:
    with _BOOTSTRAP_CONDITION:
        loaded_modules = sorted(
            transaction.loaded_modules.items(), key=lambda item: len(item[0]), reverse=True
        )

    for module_name, module in loaded_modules:
        with _BOOTSTRAP_CONDITION:
            if module_name in transaction.preloaded_modules:
                continue
            if module_name in transaction.external_modules:
                continue
            if sys.modules.get(module_name) is module:
                sys.modules.pop(module_name, None)


def _finish_bootstrap_failure(transaction: _BootstrapTransaction, error: BaseException) -> None:
    global _BOOTSTRAP_COMPLETE, _BOOTSTRAP_STATE, _BOOTSTRAP_TRANSACTION

    try:
        _cleanup_bootstrap_modules(transaction)
    except BaseException as cleanup_error:
        error.add_note(f"Bootstrap module cleanup also failed: {cleanup_error!r}")
    finally:
        with _BOOTSTRAP_CONDITION:
            if _BOOTSTRAP_TRANSACTION is transaction:
                _purge_stale_pending_locked()
                for name, info in transaction.operators.items():
                    external_module = transaction.external_modules.get(info.owner)
                    if (
                        external_module is not None
                        and sys.modules.get(info.owner) is external_module
                        and name in transaction.classes
                    ):
                        stage = _PENDING_CANONICAL_STAGES.setdefault(
                            info.owner,
                            _PendingCanonicalStage(module=external_module),
                        )
                        if stage.module is external_module:
                            stage.operators[name] = info
                            stage.classes[name] = transaction.classes[name]
                _BOOTSTRAP_FAILURES[transaction.generation] = error
                _BOOTSTRAP_TRANSACTION = None
                _BOOTSTRAP_COMPLETE = False
                _BOOTSTRAP_STATE = "idle"
                _BOOTSTRAP_CONDITION.notify_all()


def _finish_bootstrap_success(transaction: _BootstrapTransaction) -> None:
    global _BOOTSTRAP_COMPLETE, _BOOTSTRAP_STATE, _BOOTSTRAP_TRANSACTION

    with _BOOTSTRAP_CONDITION:
        if _BOOTSTRAP_TRANSACTION is not transaction:
            raise RuntimeError("Operator registry bootstrap transaction was replaced unexpectedly.")
        _validate_live_registry_locked()
        operators_before = dict(_TRANSFORM_REGISTRY)
        classes_before = dict(_TRANSFORM_CLASS_REGISTRY)
        pending_stages_before = _clone_pending_stages(_PENDING_CANONICAL_STAGES)
        try:
            _publish_bootstrap_transaction_locked(transaction)
            _PENDING_CANONICAL_STAGES.clear()
            _BOOTSTRAP_TRANSACTION = None
            _BOOTSTRAP_COMPLETE = True
            _BOOTSTRAP_STATE = "complete"
            _BOOTSTRAP_CONDITION.notify_all()
        except BaseException:
            _TRANSFORM_REGISTRY.clear()
            _TRANSFORM_REGISTRY.update(operators_before)
            _TRANSFORM_CLASS_REGISTRY.clear()
            _TRANSFORM_CLASS_REGISTRY.update(classes_before)
            _PENDING_CANONICAL_STAGES.clear()
            _PENDING_CANONICAL_STAGES.update(pending_stages_before)
            _BOOTSTRAP_TRANSACTION = transaction
            _BOOTSTRAP_COMPLETE = False
            _BOOTSTRAP_STATE = "running"
            raise


def _begin_bootstrap_or_wait(
    owner_started: list[_BootstrapTransaction],
) -> _BootstrapTransaction | None:
    global _BOOTSTRAP_COMPLETE, _BOOTSTRAP_GENERATION, _BOOTSTRAP_STATE
    global _BOOTSTRAP_TRANSACTION

    while True:
        with _BOOTSTRAP_CONDITION:
            _validate_live_registry_locked()
            _purge_stale_pending_locked()
            transaction = _BOOTSTRAP_TRANSACTION
            if _BOOTSTRAP_STATE == "running" and transaction is not None:
                if transaction.owner_thread_id == get_ident():
                    raise RuntimeError(
                        "Public operator registry access cannot run reentrantly during "
                        "builtin discovery."
                    )
                generation = transaction.generation
                transaction.waiter_count += 1
                _BOOTSTRAP_CONDITION.notify_all()
                try:
                    while _BOOTSTRAP_TRANSACTION is transaction:
                        _BOOTSTRAP_CONDITION.wait()
                finally:
                    transaction.waiter_count -= 1
                failure = _BOOTSTRAP_FAILURES.get(generation)
                if failure is not None:
                    raise failure
                continue
            if _BOOTSTRAP_COMPLETE and not _PENDING_CANONICAL_STAGES:
                return None

            _BOOTSTRAP_GENERATION += 1
            preloaded_modules: dict[str, object] = {
                name: module for name, module in sys.modules.items() if _is_discovery_module(name)
            }
            transaction = _BootstrapTransaction(
                generation=_BOOTSTRAP_GENERATION,
                owner_thread_id=get_ident(),
                preloaded_modules=preloaded_modules,
            )
            _merge_pending_stages_into_transaction_locked(transaction)
            owner_started.append(transaction)
            _BOOTSTRAP_TRANSACTION = transaction
            _BOOTSTRAP_COMPLETE = False
            _BOOTSTRAP_STATE = "running"
            return transaction


def _ensure_operator_registry_bootstrapped() -> None:
    owner_started: list[_BootstrapTransaction] = []
    transaction: _BootstrapTransaction | None = None
    try:
        transaction = _begin_bootstrap_or_wait(owner_started)
        if transaction is None:
            return
        _discover_builtin_operators(transaction)
        _finish_bootstrap_success(transaction)
    except BaseException as error:
        owned_transaction = transaction or (owner_started[0] if owner_started else None)
        if owned_transaction is not None:
            _finish_bootstrap_failure(owned_transaction, error)
        raise


def _registry_is_stable_locked() -> bool:
    return (
        _BOOTSTRAP_TRANSACTION is None
        and _BOOTSTRAP_STATE == "complete"
        and _BOOTSTRAP_COMPLETE
        and not _PENDING_CANONICAL_STAGES
    )


def _run_with_stable_registry_locked[ResultT](operation: Callable[[], ResultT]) -> ResultT:
    """Run one non-importing operation at the registry's stable linearization point."""
    while True:
        _ensure_operator_registry_bootstrapped()
        with _BOOTSTRAP_CONDITION:
            _validate_live_registry_locked()
            _purge_stale_pending_locked()
            if not _registry_is_stable_locked():
                continue
            return operation()


def ensure_operator_registry_bootstrapped() -> None:
    """Discover canonical owners and publish every current pending definition."""

    _run_with_stable_registry_locked(lambda: None)


def register_operator(
    name: str,
    *,
    required_axes: list[str] | tuple[str, ...] = (),
    required_meta: list[str] | tuple[str, ...] = (),
    description: str = "",
    owner: str = "",
    public: bool = True,
    runtime_only: bool = False,
) -> None:
    """Register an operator in the transforms-local registry.

    Public registration always establishes canonical builtin ownership before
    accepting an extension. Metadata-only registrations remain supported, but
    duplicate validation and the write are committed under the registry lock.
    """
    info = OperatorInfo(
        name,
        required_axes=tuple(required_axes),
        required_meta=tuple(required_meta),
        description=description,
        owner=owner,
        public=public,
        runtime_only=runtime_only,
    )

    _run_with_stable_registry_locked(lambda: _commit_metadata_registration_locked(info))


def _register_operator_class(
    cls: type[object],
    *,
    definition_module: str,
    definition_module_object: object | None,
    required_axes: list[str] | tuple[str, ...] = (),
    required_meta: list[str] | tuple[str, ...] = (),
    description: str = "",
    runtime_only: bool = False,
) -> None:
    """Atomically register one operator's metadata and implementation class."""
    info = OperatorInfo(
        name=cls.__name__,
        required_axes=tuple(required_axes),
        required_meta=tuple(required_meta),
        description=description,
        owner=cls.__module__,
        runtime_only=runtime_only,
    )

    is_canonical_definition = (
        definition_module == cls.__module__
        and definition_module_object is not None
        and sys.modules.get(definition_module) is definition_module_object
        and _is_discovery_module(definition_module)
    )
    if is_canonical_definition:
        with _BOOTSTRAP_CONDITION:
            _validate_live_registry_locked()
            transaction = _BOOTSTRAP_TRANSACTION
            if transaction is not None:
                _stage_class_registration_locked(transaction, info, cls, definition_module_object)
            else:
                _stage_pending_canonical_locked(info, cls, definition_module_object)
        return

    _run_with_stable_registry_locked(lambda: _commit_class_registration_locked(info, cls))


def get_operator_info(name: str) -> OperatorInfo:
    """Get operator registration info by name."""

    def read() -> OperatorInfo:
        if name not in _TRANSFORM_REGISTRY:
            raise KeyError(
                f"Operator '{name}' not registered. Available: {list(_TRANSFORM_REGISTRY)}"
            )
        return _TRANSFORM_REGISTRY[name]

    return _run_with_stable_registry_locked(read)


def list_operators() -> list[str]:
    """List all registered operator names."""

    return _run_with_stable_registry_locked(lambda: list(_TRANSFORM_REGISTRY))


def list_operator_manifest() -> list[dict[str, object]]:
    """List registered operators with owner and contract metadata."""

    def read() -> list[dict[str, object]]:
        return [
            _TRANSFORM_REGISTRY[name].to_manifest_entry() for name in sorted(_TRANSFORM_REGISTRY)
        ]

    return _run_with_stable_registry_locked(read)


def get_operator_class(name: str) -> type[object]:
    """Resolve a registered operator class by name."""

    def read() -> type[object]:
        if name in _TRANSFORM_REGISTRY and name not in _TRANSFORM_CLASS_REGISTRY:
            raise KeyError(
                f"Operator '{name}' has a metadata-only registration; "
                "no implementation class is registered."
            )
        if name not in _TRANSFORM_CLASS_REGISTRY:
            raise KeyError(
                f"Operator class '{name}' not registered. Available: {list(_TRANSFORM_REGISTRY)}"
            )
        return _TRANSFORM_CLASS_REGISTRY[name]

    return _run_with_stable_registry_locked(read)


def get_registry_snapshot() -> RegistrySnapshot:
    """Return one stable, read-only copy of both operator registry maps."""

    def read() -> RegistrySnapshot:
        return RegistrySnapshot(
            operators=MappingProxyType(dict(_TRANSFORM_REGISTRY)),
            classes=MappingProxyType(dict(_TRANSFORM_CLASS_REGISTRY)),
        )

    return _run_with_stable_registry_locked(read)


def registered_operator(
    *,
    required_axes: list[str] | tuple[str, ...] = (),
    required_meta: list[str] | tuple[str, ...] = (),
    description: str = "",
) -> Any:
    """Class decorator to register a transform in the transforms-local registry."""
    definition_module, definition_module_object = _capture_definition_module()

    def decorator(cls: _T) -> _T:
        _register_operator_class(
            cls,
            definition_module=definition_module,
            definition_module_object=definition_module_object,
            required_axes=required_axes,
            required_meta=required_meta,
            description=description or cls.__doc__ or "",
        )
        return cls

    return decorator


def registered_runtime_operator(*, description: str = "") -> Any:
    """Class decorator for runtime-serializable operators without AxisContract surface."""
    definition_module, definition_module_object = _capture_definition_module()

    def decorator(cls: _T) -> _T:
        _register_operator_class(
            cls,
            definition_module=definition_module,
            definition_module_object=definition_module_object,
            description=description or cls.__doc__ or "",
            runtime_only=True,
        )
        return cls

    return decorator


def _snapshot_registry_for_testing() -> _RegistryTestSnapshot:
    """Return an atomic stable-state snapshot for registry-isolating tests."""
    with _BOOTSTRAP_CONDITION:
        if _BOOTSTRAP_TRANSACTION is not None:
            raise RuntimeError("Cannot snapshot the operator registry during bootstrap.")
        _validate_live_registry_locked()
        _purge_stale_pending_locked()
        return _RegistryTestSnapshot(
            operators=dict(_TRANSFORM_REGISTRY),
            classes=dict(_TRANSFORM_CLASS_REGISTRY),
            bootstrap_complete=_BOOTSTRAP_COMPLETE,
            bootstrap_state=_BOOTSTRAP_STATE,
            bootstrap_generation=_BOOTSTRAP_GENERATION,
            bootstrap_failures=dict(_BOOTSTRAP_FAILURES),
            pending_stages=_clone_pending_stages(_PENDING_CANONICAL_STAGES),
        )


def _set_registry_for_testing(
    *,
    operators: dict[str, OperatorInfo],
    classes: dict[str, type[object]],
    bootstrap_complete: bool,
    validate: bool = True,
) -> None:
    """Atomically replace registry state for a bounded test fixture."""
    global _BOOTSTRAP_COMPLETE, _BOOTSTRAP_GENERATION, _BOOTSTRAP_STATE
    global _BOOTSTRAP_TRANSACTION

    with _BOOTSTRAP_CONDITION:
        if _BOOTSTRAP_TRANSACTION is not None:
            raise RuntimeError("Cannot replace the operator registry during bootstrap.")
        if validate:
            _validate_registry_pair(operators, classes)
        _TRANSFORM_REGISTRY.clear()
        _TRANSFORM_REGISTRY.update(operators)
        _TRANSFORM_CLASS_REGISTRY.clear()
        _TRANSFORM_CLASS_REGISTRY.update(classes)
        _BOOTSTRAP_COMPLETE = bootstrap_complete
        _BOOTSTRAP_STATE = "complete" if bootstrap_complete else "idle"
        _BOOTSTRAP_GENERATION = 0
        _BOOTSTRAP_TRANSACTION = None
        _BOOTSTRAP_FAILURES.clear()
        _PENDING_CANONICAL_STAGES.clear()
        _BOOTSTRAP_CONDITION.notify_all()


def _reset_registry_for_testing() -> None:
    """Atomically reset both registries and bootstrap state for a test."""
    _set_registry_for_testing(operators={}, classes={}, bootstrap_complete=False)


def _restore_registry_for_testing(snapshot: _RegistryTestSnapshot) -> None:
    """Atomically restore a snapshot produced by ``_snapshot_registry_for_testing``."""
    global _BOOTSTRAP_COMPLETE, _BOOTSTRAP_GENERATION, _BOOTSTRAP_STATE
    global _BOOTSTRAP_TRANSACTION

    with _BOOTSTRAP_CONDITION:
        if _BOOTSTRAP_TRANSACTION is not None:
            raise RuntimeError("Cannot restore the operator registry during bootstrap.")
        _validate_registry_pair(snapshot.operators, snapshot.classes)
        for stage in snapshot.pending_stages.values():
            _validate_registry_pair(stage.operators, stage.classes)
        _TRANSFORM_REGISTRY.clear()
        _TRANSFORM_REGISTRY.update(snapshot.operators)
        _TRANSFORM_CLASS_REGISTRY.clear()
        _TRANSFORM_CLASS_REGISTRY.update(snapshot.classes)
        _BOOTSTRAP_COMPLETE = snapshot.bootstrap_complete
        _BOOTSTRAP_STATE = snapshot.bootstrap_state
        _BOOTSTRAP_GENERATION = snapshot.bootstrap_generation
        _BOOTSTRAP_TRANSACTION = None
        _BOOTSTRAP_FAILURES.clear()
        _BOOTSTRAP_FAILURES.update(snapshot.bootstrap_failures)
        _PENDING_CANONICAL_STAGES.clear()
        _PENDING_CANONICAL_STAGES.update(_clone_pending_stages(snapshot.pending_stages))
        _BOOTSTRAP_CONDITION.notify_all()


__all__ = [
    "OperatorInfo",
    "RegistrySnapshot",
    "ensure_operator_registry_bootstrapped",
    "get_operator_class",
    "get_operator_info",
    "get_registry_snapshot",
    "list_operator_manifest",
    "list_operators",
    "register_operator",
    "registered_operator",
    "registered_runtime_operator",
]
