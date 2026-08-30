"""FastAPI application factory for the local ArcadeRL Studio control plane.

This module owns transport concerns only.  Registry and job implementations
are injected at application construction time.  A small compatibility gateway
accepts the method names used by the SQLite registry/subprocess runner while
keeping the API useful in an empty checkout and in focused tests.

The service is intentionally local-only: the CLI defaults to ``127.0.0.1`` and
this app does not implement authentication, remote CORS, or arbitrary command
execution.
"""

from __future__ import annotations

import inspect
import re
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import asdict, dataclass, is_dataclass, replace
from pathlib import Path
from typing import Any

try:  # FastAPI is an application dependency, but keep package imports useful without it.
    from fastapi import Body, FastAPI, HTTPException, Query
    from fastapi.middleware.trustedhost import TrustedHostMiddleware
    from fastapi.responses import Response
except ImportError:  # pragma: no cover - exercised only in dependency-free tooling.
    Body = FastAPI = HTTPException = Query = TrustedHostMiddleware = None  # type: ignore[assignment]
    Response = None  # type: ignore[assignment]

from ..comparison import ComparisonError, ComparisonNotFound, compare_checkpoint_evaluations
from ..jobs import (
    InvalidCheckpointIdError,
    InvalidRunIdError,
    JobError,
    validate_checkpoint_id,
    validate_run_id,
)
from ..playback import PlaybackGated, PlaybackNotFound, PlaybackService
from ..registry import RegistryError, validate_id
from ..version import __version__

_PROFILE_RE = re.compile(r"^[a-z][a-z0-9_-]{1,63}$")
_ALLOWED_PROFILES = frozenset(
    {
        "preflight",
        "smoke_train",
        "random_evaluate",
        "smoke_pipeline",
        "pixel_catch_pipeline",
        "checkpoint_evaluate",
    }
)
_FORBIDDEN_JOB_KEYS = frozenset(
    {
        "command",
        "cmd",
        "shell",
        "argv",
        "executable",
        "script",
    }
)


def _invalid_identifier(field: str, exc: Exception) -> Any:
    """Turn fail-closed identifier validation into a client-visible 422."""

    return HTTPException(status_code=422, detail=f"invalid {field}: {exc}")


def _validate_registry_identifier(identifier: str, *, field: str) -> str:
    """Validate an API identifier before dispatching to a registry adapter."""

    try:
        return validate_id(identifier, field=field)
    except RegistryError as exc:
        raise _invalid_identifier(field, exc) from exc


def _validate_job_identifier(identifier: str) -> str:
    """Validate a job/run path component before dispatching to a job adapter."""

    try:
        return validate_run_id(identifier)
    except InvalidRunIdError as exc:
        raise _invalid_identifier("job_id", exc) from exc


class _EmptyRegistry:
    """Read-only empty registry used until a concrete registry is injected."""

    def list_runs(self, **_kwargs: Any) -> list[Any]:
        return []

    def list_checkpoints(self, **_kwargs: Any) -> list[Any]:
        return []

    def list_models(self, **_kwargs: Any) -> list[Any]:
        return []

    def list_evaluations(self, **_kwargs: Any) -> list[Any]:
        return []


class _UnavailableJobManager:
    """Job seam that makes the API truthful when execution is not configured."""

    def list_jobs(self, **_kwargs: Any) -> list[Any]:
        return []


class _ThreadLocalRegistryProxy:
    """Keep a SQLite connection valid when TestClient/server threads differ.

    The production Uvicorn path normally constructs and serves on one thread,
    but Starlette's TestClient (and some embedding hosts) run handlers in a
    portal thread.  SQLite's default thread check is useful protection, so use
    one connection per serving thread rather than disabling that protection.
    """

    def __init__(self, prototype: Any) -> None:
        self._prototype = prototype
        self._prototype_thread = threading.get_ident()
        self._path = Path(prototype.path)
        self._project_root = getattr(prototype, "project_root", None)
        self._local = threading.local()

    def _current(self) -> Any:
        if threading.get_ident() == self._prototype_thread:
            return self._prototype
        current = getattr(self._local, "registry", None)
        if current is None:
            from ..registry import Registry  # type: ignore[import-not-found]

            current = Registry(self._path, project_root=self._project_root)
            self._local.registry = current
        return current

    def __getattr__(self, name: str) -> Any:
        return getattr(self._current(), name)

    def close_current(self) -> None:
        """Close the registry owned by the calling server thread."""

        if threading.get_ident() == self._prototype_thread:
            self._prototype.close()
            return
        current = getattr(self._local, "registry", None)
        if current is not None:
            current.close()
            del self._local.registry


def _thread_safe_registry(registry: Any) -> Any:
    """Wrap concrete SQLite registries, leaving test doubles untouched."""

    if isinstance(registry, _ThreadLocalRegistryProxy):
        return registry
    if hasattr(registry, "connection") and hasattr(registry, "path"):
        return _ThreadLocalRegistryProxy(registry)
    return registry


@dataclass(frozen=True, slots=True)
class AppSettings:
    """Local service settings that are safe to expose through health."""

    service_name: str = "ArcadeRL Studio"
    version: str = __version__
    host: str = "127.0.0.1"
    port: int = 8000
    static_dir: Path | None = None
    # Registry artifact paths are project-relative (for example
    # ``data/runs/<run_id>/...``), so the verifier roots itself at the project
    # directory rather than accidentally resolving to ``data/data/...``.
    artifact_root: Path = Path(".")
    allowed_profiles: frozenset[str] = _ALLOWED_PROFILES
    allowed_hosts: tuple[str, ...] = ("127.0.0.1", "localhost", "testserver")


@dataclass(slots=True)
class AppDependencies:
    """Concrete runtime seams used by the route handlers."""

    registry: Any
    jobs: Any
    playback: PlaybackService


def _jsonable(value: Any) -> Any:
    """Convert registry dataclasses and path/date values to JSON-safe data."""

    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, Path):
        return str(value)
    if is_dataclass(value):
        return _jsonable(asdict(value))
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    if hasattr(value, "to_dict"):
        return _jsonable(value.to_dict())
    if isinstance(value, Mapping):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set, frozenset)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except (AttributeError, TypeError, ValueError):
            pass
    if hasattr(value, "item"):
        try:
            return _jsonable(value.item())
        except (AttributeError, TypeError, ValueError):
            pass
    return str(value)


def _method(target: Any, names: Sequence[str]) -> Callable[..., Any] | None:
    """Find the first callable method from a compatibility name list."""

    for name in names:
        candidate = getattr(target, name, None)
        if callable(candidate):
            return candidate
    return None


async def _invoke(
    target: Any,
    names: Sequence[str],
    *args: Any,
    default: Any = None,
    **kwargs: Any,
) -> Any:
    """Invoke a compatible sync/async method without leaking transport details."""

    method = _method(target, names)
    if method is None:
        return default
    call_kwargs = kwargs
    if kwargs:
        # Keep filters that the concrete seam actually accepts.  The flat
        # SQLite Registry intentionally has narrow methods such as
        # ``list_checkpoints(run_id=None)`` while fakes and future adapters may
        # expose ``**kwargs``.
        try:
            signature = inspect.signature(method)
            parameters = signature.parameters.values()
            accepts_any = any(parameter.kind == parameter.VAR_KEYWORD for parameter in parameters)
            if not accepts_any:
                accepted = {
                    parameter.name
                    for parameter in parameters
                    if parameter.kind in {parameter.POSITIONAL_OR_KEYWORD, parameter.KEYWORD_ONLY}
                }
                call_kwargs = {key: value for key, value in kwargs.items() if key in accepted}
        except (TypeError, ValueError):
            call_kwargs = kwargs
    try:
        result = method(*args, **call_kwargs)
    except TypeError:
        # A few early registry adapters expose positional-only methods.  Retry
        # without optional filters, but do not hide exceptions from the method's
        # actual body on a successful signature match.
        if call_kwargs:
            result = method(*args)
        else:
            raise
    if inspect.isawaitable(result):
        return await result
    return result


def _as_records(value: Any) -> list[dict[str, Any]]:
    """Normalize registry list results while preserving source fields."""

    if value is None:
        return []
    if isinstance(value, Mapping):
        # Registries commonly return ``{"items": [...]}``; a single record is
        # otherwise treated as one item.
        for key in ("items", "records", "runs", "checkpoints", "models", "evaluations"):
            if key in value and isinstance(value[key], (list, tuple)):
                return _as_records(value[key])
        return [_jsonable(value)]
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, bytearray)):
        return [_jsonable(item) for item in value]
    return [_jsonable(value)]


def _record_id(record: Mapping[str, Any]) -> str | None:
    for key in ("run_id", "job_id", "checkpoint_id", "model_id", "evaluation_id", "id"):
        value = record.get(key)
        if value is not None:
            return str(value)
    return None


def _filter_record(records: list[dict[str, Any]], identifier: str) -> dict[str, Any] | None:
    for record in records:
        if _record_id(record) == identifier:
            return record
    return None


def _with_collection(records: list[dict[str, Any]], key: str) -> dict[str, Any]:
    """Return a stable envelope plus ``items`` for clients and simple tests."""

    return {key: records, "items": records, "total": len(records)}


async def _list_registry(
    registry: Any,
    *,
    kind: str,
    **filters: Any,
) -> list[dict[str, Any]]:
    names: dict[str, tuple[str, ...]] = {
        "runs": ("list_runs", "runs", "get_runs"),
        "checkpoints": ("list_checkpoints", "checkpoints", "get_checkpoints"),
        "models": ("list_models", "models", "get_models"),
        "evaluations": ("list_evaluations", "evaluations", "get_evaluations"),
        "metrics": ("list_metrics", "metrics", "get_metrics"),
    }
    for field in ("run_id", "checkpoint_id"):
        value = filters.get(field)
        if value is not None:
            _validate_registry_identifier(value, field=field)
    filtered = {key: value for key, value in filters.items() if value is not None}
    try:
        value = await _invoke(registry, names[kind], default=[], **filtered)
    except RegistryError as exc:
        field = next(
            (
                candidate
                for candidate in ("run_id", "checkpoint_id")
                if filters.get(candidate) is not None
            ),
            "identifier",
        )
        raise _invalid_identifier(field, exc) from exc
    records = _as_records(value)
    # Compatibility fallback for simple fake registries storing collections as
    # attributes rather than methods.
    if not records and isinstance(getattr(registry, kind, None), (list, tuple, dict)):
        records = _as_records(getattr(registry, kind))
    return records


async def _get_registry_record(registry: Any, kind: str, identifier: str) -> dict[str, Any] | None:
    singular = {
        "runs": ("get_run", "run", "find_run"),
        "checkpoints": ("get_checkpoint", "checkpoint", "find_checkpoint"),
        "models": ("get_model", "model", "find_model"),
        "evaluations": ("get_evaluation", "evaluation", "find_evaluation"),
        "jobs": ("get_job", "job", "find_job"),
    }
    field = {
        "runs": "run_id",
        "checkpoints": "checkpoint_id",
        "models": "model_id",
        "evaluations": "evaluation_id",
        "jobs": "job_id",
    }.get(kind, "identifier")
    if kind == "jobs":
        _validate_job_identifier(identifier)
    else:
        _validate_registry_identifier(identifier, field=field)
    try:
        value = await _invoke(registry, singular[kind], identifier, default=None)
    except RegistryError as exc:
        raise _invalid_identifier(field, exc) from exc
    if value is not None:
        return _jsonable(value)
    return _filter_record(await _list_registry(registry, kind=kind), identifier)


async def _get_job(jobs: Any, job_id: str) -> dict[str, Any] | None:
    _validate_job_identifier(job_id)
    try:
        value = await _invoke(
            jobs,
            ("get_job", "get_run", "poll", "poll_run", "get", "status", "find_job"),
            job_id,
            default=None,
        )
    except FileNotFoundError:
        value = None
    except (InvalidRunIdError, RegistryError) as exc:
        raise _invalid_identifier("job_id", exc) from exc
    if value is not None:
        return _jsonable(value)
    records = await _invoke(jobs, ("list_jobs", "list_runs", "jobs", "get_jobs"), default=[])
    return _filter_record(_as_records(records), job_id)


def _normalise_job_payload(payload: Mapping[str, Any], settings: AppSettings) -> dict[str, Any]:
    unknown_execution = _FORBIDDEN_JOB_KEYS.intersection(payload)
    if unknown_execution:
        raise HTTPException(
            status_code=422,
            detail="arbitrary command execution is not accepted; choose a named profile",
        )
    profile = str(payload.get("profile", "smoke_pipeline"))
    if not _PROFILE_RE.fullmatch(profile) or profile not in settings.allowed_profiles:
        raise HTTPException(
            status_code=422,
            detail={
                "message": "profile is not an allowed named execution profile",
                "allowed_profiles": sorted(settings.allowed_profiles),
            },
        )
    allowed_keys = {"profile", "checkpoint_id"} if profile == "checkpoint_evaluate" else {"profile"}
    unsupported = set(payload) - allowed_keys
    if unsupported:
        raise HTTPException(
            status_code=422,
            detail=(
                "job profiles own config, device, seed, step, and episode limits; "
                f"unsupported override(s): {', '.join(sorted(unsupported))}"
            ),
        )
    checkpoint_id = payload.get("checkpoint_id")
    if profile == "checkpoint_evaluate":
        if not isinstance(checkpoint_id, str):
            raise HTTPException(
                status_code=422,
                detail="checkpoint_evaluate requires one registered checkpoint_id",
            )
        try:
            checkpoint_id = validate_checkpoint_id(checkpoint_id)
        except InvalidCheckpointIdError as exc:
            raise _invalid_identifier("checkpoint_id", exc) from exc
        return {"profile": profile, "checkpoint_id": checkpoint_id}
    if checkpoint_id is not None:
        raise HTTPException(
            status_code=422,
            detail="checkpoint_id is accepted only for checkpoint_evaluate",
        )
    return {"profile": profile}


def _default_registry(project_root: Path) -> Any:
    """Construct the canonical registry and import verified public evidence.

    The import stays local so API docs and focused frontend tests remain usable
    before the registry module is installed.  Once the canonical module exists,
    constructor and bootstrap failures intentionally fail app startup closed.
    """

    try:
        from ..registry import Registry  # type: ignore[import-not-found]
    except ModuleNotFoundError as exc:
        # Keep source-only API imports useful if optional runtime dependencies
        # are absent, but never hide errors once the canonical registry exists.
        if exc.name != "arcade_rl.registry":
            raise
        return _EmptyRegistry()
    database_path = project_root / "data" / "arcade_rl.sqlite3"
    registry = Registry(database_path, project_root=project_root)
    manifest_path = project_root / "evidence" / "manifest.json"
    if manifest_path.is_file():
        try:
            from ..evidence import bootstrap_verified_evidence

            bootstrap_verified_evidence(project_root, registry_path=database_path)
        except Exception as exc:
            registry.close()
            raise RuntimeError(
                f"verified evidence bootstrap failed for {manifest_path}: {exc}"
            ) from exc
    return registry


def _default_jobs(project_root: Path, *, registry: Any | None = None) -> Any:
    """Best-effort construction of the project's local subprocess runner."""

    try:
        from ..jobs import JobManager  # type: ignore[import-not-found]
    except ImportError:
        return _UnavailableJobManager()
    for constructor in (
        lambda: JobManager(project_root, registry=registry),
        lambda: JobManager(project_root=project_root, registry=registry),
        lambda: JobManager(),
    ):
        try:
            return constructor()
        except (TypeError, FileNotFoundError):
            continue
    return _UnavailableJobManager()


def create_app(
    *,
    registry: Any | None = None,
    job_manager: Any | None = None,
    playback_service: PlaybackService | None = None,
    settings: AppSettings | None = None,
) -> Any:
    """Create the local API and same-process dashboard application.

    ``registry``, ``job_manager`` and ``playback_service`` are intentionally
    injectable.  This makes the transport independently testable and lets a
    future registry implementation retain append-only semantics without API
    rewrites.
    """

    if FastAPI is None:  # pragma: no cover - import guard for minimal tooling.
        raise RuntimeError("FastAPI is required to create the ArcadeRL Studio app")
    resolved_settings = settings or AppSettings()
    project_root = Path(resolved_settings.artifact_root).expanduser().resolve()
    resolved_settings = replace(resolved_settings, artifact_root=project_root)
    resolved_registry = _thread_safe_registry(registry or _default_registry(project_root))
    resolved_jobs = job_manager or _default_jobs(project_root, registry=resolved_registry)
    # JobManager keeps a small optional registry adapter for lifecycle sync.
    # Route that adapter through the same thread-safe proxy when present.
    job_registry_adapter = getattr(resolved_jobs, "_registry", None)
    if (
        job_registry_adapter is not None
        and getattr(job_registry_adapter, "registry", None) is not None
    ):
        adapter_registry = job_registry_adapter.registry
        if (
            isinstance(resolved_registry, _ThreadLocalRegistryProxy)
            and adapter_registry is resolved_registry._prototype
        ):
            job_registry_adapter.registry = resolved_registry
        else:
            job_registry_adapter.registry = _thread_safe_registry(adapter_registry)
    resolved_playback = playback_service or PlaybackService(
        registry=resolved_registry,
        artifact_root=resolved_settings.artifact_root,
    )
    dependencies = AppDependencies(resolved_registry, resolved_jobs, resolved_playback)

    @asynccontextmanager
    async def lifespan(_app: Any):
        yield
        candidates = [dependencies.registry]
        adapter = getattr(dependencies.jobs, "_registry", None)
        if adapter is not None:
            candidates.append(getattr(adapter, "registry", None))
        closed: set[int] = set()
        for candidate in candidates:
            if candidate is None or id(candidate) in closed:
                continue
            closed.add(id(candidate))
            close_current = getattr(candidate, "close_current", None)
            if callable(close_current):
                close_current()
        close_jobs = getattr(dependencies.jobs, "close", None)
        if callable(close_jobs):
            close_jobs()

    app = FastAPI(
        title=resolved_settings.service_name,
        version=resolved_settings.version,
        docs_url="/api/docs",
        redoc_url=None,
        lifespan=lifespan,
    )
    app.add_middleware(
        TrustedHostMiddleware,
        allowed_hosts=list(resolved_settings.allowed_hosts),
    )
    app.state.arcade = dependencies
    app.state.settings = resolved_settings

    @app.get("/api/health")
    async def health() -> dict[str, Any]:
        registry_ready = not isinstance(dependencies.registry, _EmptyRegistry)
        jobs_ready = not isinstance(dependencies.jobs, _UnavailableJobManager)
        return {
            "status": "ok",
            "service": resolved_settings.service_name,
            "version": resolved_settings.version,
            "local_only": resolved_settings.host == "127.0.0.1",
            "bind": resolved_settings.host,
            "registry": "ready" if registry_ready else "empty",
            "jobs": "ready" if jobs_ready else "unconfigured",
            "playback": "ready_registered_artifacts_only",
        }

    @app.get("/api/runs")
    async def list_runs(
        status: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        records = await _list_registry(
            dependencies.registry,
            kind="runs",
            status=status,
            limit=limit,
        )
        # JobManager state is the source of truth during a live local run.  A
        # registry may be intentionally append-only and receive its final
        # record only after worker completion, so expose active job records too.
        job_records = _as_records(
            await _invoke(
                dependencies.jobs,
                ("list_jobs", "list_runs", "jobs", "get_jobs"),
                default=[],
            )
        )
        known_ids = {_record_id(record) for record in records}
        records.extend(record for record in job_records if _record_id(record) not in known_ids)
        if status:
            records = [record for record in records if str(record.get("status")) == status]
        records = records[:limit]
        return _with_collection(records, "runs")

    @app.get("/api/runs/{run_id}")
    async def run_detail(run_id: str) -> dict[str, Any]:
        record = await _get_registry_record(dependencies.registry, "runs", run_id)
        if record is None:
            record = await _get_job(dependencies.jobs, run_id)
        if record is None:
            raise HTTPException(status_code=404, detail="run not found")
        metrics = await _list_registry(dependencies.registry, kind="metrics", run_id=run_id)
        # Worker result JSON is not forced into the registry transport schema;
        # surface its embedded metrics when available so the chart remains real
        # during/after bounded smoke runs.
        if not metrics and isinstance(record.get("result"), Mapping):
            metrics = _as_records(record["result"].get("metrics"))
        checkpoints = await _list_registry(dependencies.registry, kind="checkpoints", run_id=run_id)
        evaluations = await _list_registry(dependencies.registry, kind="evaluations", run_id=run_id)
        return {
            "run": record,
            "metrics": metrics,
            "checkpoints": checkpoints,
            "evaluations": evaluations,
        }

    @app.get("/api/runs/{run_id}/metrics")
    async def run_metrics(run_id: str) -> dict[str, Any]:
        if await _get_registry_record(dependencies.registry, "runs", run_id) is None:
            raise HTTPException(status_code=404, detail="run not found")
        metrics = await _list_registry(dependencies.registry, kind="metrics", run_id=run_id)
        return _with_collection(metrics, "metrics")

    @app.post("/api/jobs", status_code=202)
    async def create_job(
        payload: dict[str, Any] = Body(default_factory=dict),  # noqa: B008
    ) -> dict[str, Any]:
        clean = _normalise_job_payload(payload, resolved_settings)
        try:
            created = await _invoke(
                dependencies.jobs,
                ("create_job", "submit", "enqueue", "create"),
                clean,
                default=None,
            )
            if created is None:
                # Accommodate runners exposing keyword parameters rather than
                # one payload mapping.
                created = await _invoke(
                    dependencies.jobs,
                    ("create_job", "submit", "enqueue", "create"),
                    default=None,
                    **clean,
                )
            if created is None:
                created = await _invoke(
                    dependencies.jobs,
                    ("start", "create_run"),
                    clean["profile"],
                    default=None,
                    **{key: value for key, value in clean.items() if key != "profile"},
                )
        except JobError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc
        if created is None:
            raise HTTPException(status_code=503, detail="job execution is not configured")
        job = _jsonable(created)
        if isinstance(job, Mapping) and "job" in job:
            return dict(job)
        return {"job": job}

    @app.get("/api/jobs/{job_id}")
    async def job_status(job_id: str) -> dict[str, Any]:
        job = await _get_job(dependencies.jobs, job_id)
        if job is None:
            raise HTTPException(status_code=404, detail="job not found")
        return {"job": job}

    @app.post("/api/jobs/{job_id}/cancel")
    async def cancel_job(job_id: str) -> dict[str, Any]:
        existing = await _get_job(dependencies.jobs, job_id)
        if existing is None:
            raise HTTPException(status_code=404, detail="job not found")
        try:
            result = await _invoke(
                dependencies.jobs,
                ("cancel_job", "cancel", "terminate", "stop"),
                job_id,
                default=None,
            )
        except (InvalidRunIdError, RegistryError) as exc:
            raise _invalid_identifier("job_id", exc) from exc
        if result is None:
            raise HTTPException(status_code=409, detail="job manager cannot cancel this job")
        return {"job": _jsonable(result)}

    @app.delete("/api/jobs/{job_id}", include_in_schema=False)
    async def cancel_job_delete(job_id: str) -> dict[str, Any]:
        return await cancel_job(job_id)

    @app.post("/api/runs", status_code=202, include_in_schema=False)
    async def create_run(
        payload: dict[str, Any] = Body(default_factory=dict),  # noqa: B008
    ) -> dict[str, Any]:
        return await create_job(payload)

    @app.get("/api/checkpoints")
    async def list_checkpoints(
        run_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        records = await _list_registry(
            dependencies.registry,
            kind="checkpoints",
            run_id=run_id,
            limit=limit,
        )
        return _with_collection(records[:limit], "checkpoints")

    @app.get("/api/checkpoints/{checkpoint_id}")
    async def checkpoint_detail(checkpoint_id: str) -> dict[str, Any]:
        record = await _get_registry_record(dependencies.registry, "checkpoints", checkpoint_id)
        if record is None:
            raise HTTPException(status_code=404, detail="checkpoint not found")
        return {"checkpoint": record}

    @app.get("/api/models")
    async def list_models(limit: int = Query(default=100, ge=1, le=500)) -> dict[str, Any]:
        records = await _list_registry(dependencies.registry, kind="models", limit=limit)
        if not records:
            # A checkpoint is a model artifact in the first product slice; the
            # alias keeps the dashboard useful before a distinct model table is
            # introduced.
            records = await _list_registry(dependencies.registry, kind="checkpoints", limit=limit)
        return _with_collection(records[:limit], "models")

    @app.get("/api/models/{model_id}")
    async def model_detail(model_id: str) -> dict[str, Any]:
        record = await _get_registry_record(dependencies.registry, "models", model_id)
        if record is None:
            record = await _get_registry_record(dependencies.registry, "checkpoints", model_id)
        if record is None:
            raise HTTPException(status_code=404, detail="model not found")
        return {"model": record}

    @app.get("/api/evaluations")
    async def list_evaluations(
        run_id: str | None = Query(default=None),
        checkpoint_id: str | None = Query(default=None),
        limit: int = Query(default=100, ge=1, le=500),
    ) -> dict[str, Any]:
        records = await _list_registry(
            dependencies.registry,
            kind="evaluations",
            run_id=run_id,
            checkpoint_id=checkpoint_id,
            limit=limit,
        )
        return _with_collection(records[:limit], "evaluations")

    @app.get("/api/evaluations/{evaluation_id}")
    async def evaluation_detail(evaluation_id: str) -> dict[str, Any]:
        record = await _get_registry_record(dependencies.registry, "evaluations", evaluation_id)
        if record is None:
            raise HTTPException(status_code=404, detail="evaluation not found")
        return {"evaluation": record}

    @app.get("/api/comparisons/checkpoints")
    async def checkpoint_comparison(
        left_evaluation_id: str = Query(..., min_length=3, max_length=128),
        right_evaluation_id: str = Query(..., min_length=3, max_length=128),
    ) -> dict[str, Any]:
        """Compare two explicit registry evaluation records.

        The IDs are intentionally required query parameters.  This prevents a
        dashboard from silently choosing a latest evaluation or mixing runs;
        the comparison service also validates every provenance edge before it
        computes any delta.
        """

        try:
            result = compare_checkpoint_evaluations(
                dependencies.registry,
                left_evaluation_id,
                right_evaluation_id,
            )
        except ComparisonNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ComparisonError as exc:
            raise _invalid_identifier("evaluation_id", exc) from exc
        return _jsonable(result)

    async def playback_manifest(model_id: str) -> dict[str, Any]:
        _validate_registry_identifier(model_id, field="model_id")
        try:
            manifest = dependencies.playback.manifest(model_id)
            if inspect.isawaitable(manifest):
                manifest = await manifest
            return _jsonable(manifest)
        except (InvalidRunIdError, RegistryError) as exc:
            raise _invalid_identifier("model_id", exc) from exc
        except PlaybackNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PlaybackGated as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    async def playback_frame(model_id: str, frame_index: int) -> Any:
        if frame_index < 0:
            raise HTTPException(status_code=422, detail="frame_index must be non-negative")
        _validate_registry_identifier(model_id, field="model_id")
        try:
            frame = dependencies.playback.frame(model_id, frame_index)
            if inspect.isawaitable(frame):
                frame = await frame
            headers = {"Cache-Control": "no-store"}
            if getattr(frame, "sha256", None):
                headers["X-Artifact-SHA256"] = str(frame.sha256)
            return Response(
                content=frame.content,
                media_type=getattr(frame, "media_type", "application/octet-stream"),
                headers=headers,
            )
        except (InvalidRunIdError, RegistryError) as exc:
            raise _invalid_identifier("model_id", exc) from exc
        except PlaybackNotFound as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except PlaybackGated as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

    @app.get("/api/playback/{model_id}/manifest")
    async def get_playback_manifest(model_id: str) -> dict[str, Any]:
        return await playback_manifest(model_id)

    @app.get("/api/playback/{model_id}/frame/{frame_index}")
    async def get_playback_frame(model_id: str, frame_index: int) -> Any:
        return await playback_frame(model_id, frame_index)

    @app.get("/api/playback/{model_id}/frames/{frame_index}", include_in_schema=False)
    async def get_playback_frame_plural(model_id: str, frame_index: int) -> Any:
        return await playback_frame(model_id, frame_index)

    @app.get("/api/runs/{run_id}/playback/manifest", include_in_schema=False)
    async def get_run_playback_manifest(run_id: str) -> dict[str, Any]:
        return await playback_manifest(run_id)

    @app.get("/api/runs/{run_id}/playback/frame/{frame_index}", include_in_schema=False)
    async def get_run_playback_frame(run_id: str, frame_index: int) -> Any:
        return await playback_frame(run_id, frame_index)

    return app


__all__ = ["AppDependencies", "AppSettings", "create_app"]
