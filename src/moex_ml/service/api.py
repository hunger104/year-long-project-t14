"""HTTP application; storage and JWT are provided by the DB/auth adapter."""

from __future__ import annotations

import importlib
import logging
import os
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from datetime import UTC, date, datetime
from time import perf_counter
from typing import Annotated, Literal, Protocol, cast
from uuid import uuid4

from fastapi import Depends, FastAPI, Form, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from fastapi.security import OAuth2PasswordBearer
from pydantic import Field
from sqlalchemy.orm import Session
from starlette.concurrency import run_in_threadpool
from starlette.middleware.base import RequestResponseEndpoint
from starlette.responses import Response

from moex_ml.forecasting import (
    ForecastError,
    InvalidFeaturesError,
    ModelRegistry,
    UnknownModelError,
    load_models,
)
from moex_ml.service.contracts import (
    Asset,
    Backend,
    Event,
    History,
    HistoryQuery,
    Prediction,
    PredictionInput,
    Schema,
    ServiceError,
    Stats,
    User,
)

logger = logging.getLogger(__name__)
oauth = OAuth2PasswordBearer(tokenUrl="auth/token", auto_error=False)


class ErrorBody(Schema):
    code: str
    message: str
    request_id: str


class Token(Schema):
    access_token: str
    token_type: Literal["bearer"] = "bearer"


class Info(Schema):
    name: str = "MOEX Risk Service"
    mode: str = "historical"
    target_definition: str = "ln(RMS of daily returns over next 21 observations)"
    units: str = "daily RMS fraction; 0.02 = 2%; not cumulative 21-day risk"
    horizon_observations: int = 21
    limitations: str = (
        "Historical snapshot; no live quotes. Outside training dates does not "
        "guarantee independent evaluation: validation was used for selection."
    )


class Health(Schema):
    status: Literal["ready", "not_ready"]


class Score(Schema):
    split: str
    qlike: float
    rmse_log: float


class Model(Schema):
    model_id: str
    model_version: str
    description: str
    dataset_version: str
    feature_schema_version: str
    training_last_as_of: date
    metrics: list[Score]


class Deleted(Schema):
    deleted_count: int = Field(ge=0)


def base_backend(request: Request) -> Backend:
    backend = cast(Backend | None, request.app.state.backend)
    if backend is None:
        raise ServiceError(
            503, "backend_unavailable", "DB/auth adapter is not configured"
        )
    return backend


class SessionBindable(Protocol):
    def bind_session(self, session: Session) -> Backend: ...


def get_db_session(request: Request) -> Iterator[Session | None]:
    backend = request.app.state.backend
    if backend is not None and callable(getattr(backend, "bind_session", None)):
        from moex_ml.db.session import SessionLocal

        with SessionLocal() as session:
            yield session
    else:
        yield None


def get_backend(
    request: Request,
    session: Annotated[Session | None, Depends(get_db_session)],
) -> Backend:
    backend = base_backend(request)
    if session is not None:
        return cast(SessionBindable, backend).bind_session(session)
    return backend


def get_registry(request: Request) -> ModelRegistry:
    return cast(ModelRegistry, request.app.state.registry)


def current_user(
    token: Annotated[str | None, Depends(oauth)],
    request: Request,
    session: Annotated[Session | None, Depends(get_db_session)],
) -> User:
    if not token:
        raise ServiceError(401, "unauthorized", "Bearer token required")
    return get_backend(request, session).current_user(token)


DB = Annotated[Backend, Depends(get_backend)]
Models = Annotated[ModelRegistry, Depends(get_registry)]
Identity = Annotated[User, Depends(current_user)]


def require_admin(user: User) -> None:
    if user.role != "admin":
        raise ServiceError(403, "forbidden", "Administrator role required")


def configured_backend() -> Backend | None:
    path = os.getenv("MOEX_BACKEND_FACTORY")
    if not path:
        return None
    module, factory = path.split(":", 1)
    return cast(
        Callable[[], Backend], getattr(importlib.import_module(module), factory)
    )()


def create_app(
    backend: Backend | None = None,
    registry_loader: Callable[[], ModelRegistry] = load_models,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.registry = registry_loader()
        app.state.backend = backend if backend is not None else configured_backend()
        yield

    app = FastAPI(
        title="MOEX Risk Service",
        version="0.1.0",
        lifespan=lifespan,
        responses={
            code: {"model": ErrorBody} for code in (400, 401, 403, 404, 422, 500, 503)
        },
    )

    @app.middleware("http")
    async def observe(request: Request, call_next: RequestResponseEndpoint) -> Response:
        request.state.request_id = str(uuid4())
        started = perf_counter()
        status = 500
        try:
            response = await call_next(request)
            status = response.status_code
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        except Exception:
            logger.exception("Request failed request_id=%s", request.state.request_id)
            response = error_response(
                request, 500, "internal_error", "Internal server error"
            )
            response.headers["X-Request-ID"] = request.state.request_id
            return response
        finally:
            if request.method == "POST" and request.url.path == "/forward":
                event = Event(
                    request_id=request.state.request_id,
                    status_code=status,
                    duration_ms=(perf_counter() - started) * 1000,
                    created_at=datetime.now(UTC),
                )
                try:
                    await run_in_threadpool(base_backend(request).record_event, event)
                except Exception:
                    logger.warning(
                        "Telemetry unavailable request_id=%s", event.request_id
                    )

    def error_response(
        request: Request, status: int, code: str, message: str
    ) -> JSONResponse:
        body = ErrorBody(
            code=code, message=message, request_id=request.state.request_id
        )
        return JSONResponse(
            status_code=status,
            content=body.model_dump(),
            headers={"WWW-Authenticate": "Bearer"} if status == 401 else None,
        )

    @app.exception_handler(ServiceError)
    async def expected(request: Request, exc: ServiceError) -> JSONResponse:
        return error_response(request, exc.status, exc.code, exc.message)

    @app.exception_handler(RequestValidationError)
    async def validation(request: Request, exc: RequestValidationError) -> JSONResponse:
        # Do not echo raw inputs: token form errors can contain credentials.
        fields = ", ".join(".".join(map(str, e["loc"])) for e in exc.errors())
        return error_response(
            request, 422, "validation_error", f"Invalid fields: {fields}"
        )

    @app.get("/info")
    def info() -> Info:
        return Info()

    @app.get("/health", response_model=Health, responses={503: {"model": Health}})
    def health(request: Request) -> Health | JSONResponse:
        try:
            ready = base_backend(request).ready()
        except Exception:
            ready = False
        if not ready:
            return JSONResponse(status_code=503, content={"status": "not_ready"})
        return Health(status="ready")

    @app.post("/auth/token")
    def login(
        db: DB,
        username: Annotated[str, Form(min_length=1, max_length=50)],
        password: Annotated[str, Form(min_length=1, max_length=1024)],
    ) -> Token:
        return Token(access_token=db.login(username, password))

    @app.get("/models")
    def models(registry: Models) -> list[Model]:
        return [
            Model(
                model_id=m.model_id,
                model_version=m.model_version,
                description=m.description,
                dataset_version=m.dataset_version,
                feature_schema_version=m.feature_schema_version,
                training_last_as_of=m.training_last_as_of,
                metrics=[
                    Score(split=s, qlike=v["qlike"], rmse_log=v["rmse_log"])
                    for s, v in m.metrics.items()
                ],
            )
            for m in registry.list_models()
        ]

    @app.get("/assets")
    def assets(db: DB) -> list[Asset]:
        return db.assets()

    @app.post("/forward", status_code=201)
    def forward(
        data: PredictionInput, user: Identity, db: DB, registry: Models
    ) -> Prediction:
        try:
            model = registry.get_info(data.model_id)
            row = db.features(data.secid, data.as_of)
            if (
                row.dataset_version != model.dataset_version
                or row.feature_schema_version != model.feature_schema_version
            ):
                raise ServiceError(
                    503, "version_mismatch", "Feature/model versions differ"
                )
            result = registry.predict(data.model_id, row.features)
        except UnknownModelError as exc:
            raise ServiceError(404, exc.code, str(exc)) from exc
        except InvalidFeaturesError as exc:
            raise ServiceError(400, exc.code, str(exc)) from exc
        except ForecastError as exc:
            raise ServiceError(503, exc.code, "Prediction unavailable") from exc
        return db.save(
            user,
            data,
            row,
            result.model_version,
            result.log_rms,
            result.daily_rms,
            model.is_out_of_training_period(data.as_of),
        )

    @app.get("/history")
    def history(
        user: Identity, db: DB, query: Annotated[HistoryQuery, Query()]
    ) -> History:
        if query.date_from and query.date_to and query.date_from > query.date_to:
            raise ServiceError(
                400, "invalid_range", "date_from must not exceed date_to"
            )
        return db.history(user, query)

    @app.delete("/history")
    def delete(
        user: Identity,
        db: DB,
        confirm: bool = False,
        scope: Literal["own", "all"] = "own",
    ) -> Deleted:
        if scope == "all":
            require_admin(user)
        if not confirm:
            raise ServiceError(400, "confirmation_required", "Set confirm=true")
        return Deleted(deleted_count=db.delete(user, scope == "all"))

    @app.get("/stats")
    def stats(
        user: Identity,
        db: DB,
        date_from: datetime | None = None,
        date_to: datetime | None = None,
    ) -> Stats:
        require_admin(user)
        for value in (date_from, date_to):
            if value is not None and value.utcoffset() is None:
                raise ServiceError(
                    422, "timezone_required", "Use timezone-aware timestamps"
                )
        if date_from and date_to and date_from > date_to:
            raise ServiceError(
                400, "invalid_range", "date_from must not exceed date_to"
            )
        return db.stats(date_from, date_to)

    return app
