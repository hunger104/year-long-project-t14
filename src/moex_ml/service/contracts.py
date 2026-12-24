"""Typed boundary between HTTP and the team's persistence/authentication layer."""

from datetime import date, datetime
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from moex_ml.forecasting import ForecastFeatures


class Schema(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class User(Schema):
    id: int
    role: Literal["user", "admin"]


class PredictionInput(Schema):
    secid: str = Field(pattern=r"^[A-Z0-9]{1,32}$", examples=["SBER"])
    as_of: date
    model_id: str = Field(min_length=1, max_length=100, examples=["linear-v1"])


class Prediction(PredictionInput):
    prediction_id: int
    model_version: str
    dataset_version: str
    feature_schema_version: str
    created_at: datetime
    horizon_observations: Literal[21] = 21
    target_definition: Literal["ln_future_daily_rms"] = "ln_future_daily_rms"
    log_rms: float
    daily_rms: float = Field(gt=0)
    out_of_training_period: bool


class HistoryQuery(Schema):
    secid: str | None = None
    model_id: str | None = None
    date_from: date | None = None
    date_to: date | None = None
    limit: int = Field(default=20, ge=1, le=100)
    offset: int = Field(default=0, ge=0)


class History(Schema):
    items: list[Prediction]
    total: int = Field(ge=0)
    limit: int
    offset: int


class Asset(Schema):
    secid: str
    first_as_of: date
    last_as_of: date
    dataset_version: str


class FeatureRow(Schema):
    features: ForecastFeatures
    dataset_version: str
    feature_schema_version: str


class Event(Schema):
    request_id: str
    route: Literal["/forward"] = "/forward"
    method: Literal["POST"] = "POST"
    status_code: int
    duration_ms: float = Field(ge=0)
    created_at: datetime


class Stats(Schema):
    date_from: datetime | None
    date_to: datetime | None
    total: int = Field(ge=0)
    success: int = Field(ge=0)
    errors: int = Field(ge=0)
    success_rate: float | None = Field(ge=0, le=1)
    p50_ms: float | None = Field(ge=0)
    p95_ms: float | None = Field(ge=0)
    p99_ms: float | None = Field(ge=0)


class ServiceError(Exception):
    def __init__(self, status: int, code: str, message: str) -> None:
        super().__init__(message)
        self.status, self.code, self.message = status, code, message


class Backend(Protocol):
    """Methods must enforce ownership, close sessions and commit before return.

    Raise ServiceError for expected failures. Never return tokens without verifying
    credentials; never use the test backend in a deployed application.
    """

    def ready(self) -> bool: ...
    def login(self, username: str, password: str) -> str: ...
    def current_user(self, token: str) -> User: ...
    def features(self, secid: str, as_of: date) -> FeatureRow: ...
    def save(
        self,
        user: User,
        prediction: PredictionInput,
        row: FeatureRow,
        model_version: str,
        log_rms: float,
        daily_rms: float,
        out_of_training_period: bool,
    ) -> Prediction: ...
    def history(self, user: User, query: HistoryQuery) -> History: ...
    def delete(self, user: User, all_users: bool) -> int: ...
    def assets(self) -> list[Asset]: ...
    def record_event(self, event: Event) -> None: ...
    def stats(self, date_from: datetime | None, date_to: datetime | None) -> Stats: ...
