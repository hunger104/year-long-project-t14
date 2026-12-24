"""Загрузка сохраненных моделей и получение прогноза."""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from datetime import date
from functools import lru_cache
from pathlib import Path
from typing import Any, Final

import joblib
import numpy as np
import pandas as pd
import sklearn

from moex_ml.forecasting.errors import (
    ForecastError,
    InvalidFeaturesError,
    ModelLoadError,
    UnknownModelError,
)
from moex_ml.forecasting.schema import (
    FEATURE_FIELDS,
    FEATURE_SCHEMA_VERSION,
    ForecastFeatures,
)

ARTIFACTS_ENV_VAR: Final = "MOEX_ARTIFACTS_DIR"
MANIFEST_NAME: Final = "manifest.json"
SMOKE_TOLERANCE: Final = 1e-8
_SUPPORTED_MANIFEST_VERSION: Final = 1


@dataclass(frozen=True, slots=True)
class Forecast:
    """Результат ``predict``.

    ``log_rms`` это ln(RMS дневных доходностей за следующие 21 наблюдение),
    ``daily_rms`` = exp(log_rms), доля в дневной шкале (0.02 = 2%).
    """

    model_id: str
    model_version: str
    log_rms: float
    daily_rms: float


@dataclass(frozen=True, slots=True)
class ModelInfo:
    """Описание модели из манифеста."""

    model_id: str
    model_version: str
    description: str
    estimator: str
    feature_schema_version: str
    dataset_version: str
    input_features: tuple[str, ...]
    used_features: tuple[str, ...]
    training_first_as_of: date
    training_last_as_of: date
    training_rows: int
    target: str
    metrics: Mapping[str, Mapping[str, float]]
    libraries: Mapping[str, str]
    sha256: str

    def is_out_of_training_period(self, as_of: date) -> bool:
        """True, если дата позже последней даты, использованной при обучении."""
        return as_of > self.training_last_as_of


@dataclass(frozen=True, slots=True)
class _LoadedModel:
    info: ModelInfo
    pipeline: Any


def default_artifacts_dir() -> Path:
    """Папка артефактов: MOEX_ARTIFACTS_DIR или ``<корень проекта>/artifacts``."""
    from_env = os.environ.get(ARTIFACTS_ENV_VAR)
    if from_env:
        return Path(from_env)
    return Path(__file__).resolve().parents[3] / "artifacts"


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _frame(values: list[float]) -> pd.DataFrame:
    return pd.DataFrame([values], columns=list(FEATURE_FIELDS))


def _run_pipeline(pipeline: Any, values: list[float]) -> float:
    predicted = np.asarray(pipeline.predict(_frame(values)), dtype=float)
    if predicted.shape != (1,) or not math.isfinite(float(predicted[0])):
        raise ForecastError("Модель вернула неконечный или неверный по форме прогноз.")
    return float(predicted[0])


def _parse_info(entry: Mapping[str, Any], manifest: Mapping[str, Any]) -> ModelInfo:
    training = entry["training"]
    return ModelInfo(
        model_id=str(entry["model_id"]),
        model_version=str(entry["model_version"]),
        description=str(entry["description"]),
        estimator=str(entry["estimator"]),
        feature_schema_version=str(manifest["feature_schema_version"]),
        dataset_version=str(manifest["dataset"]["version"]),
        input_features=tuple(manifest["input_features"]),
        used_features=tuple(entry["used_features"]),
        training_first_as_of=date.fromisoformat(training["first_as_of"]),
        training_last_as_of=date.fromisoformat(training["last_as_of"]),
        training_rows=int(training["n_rows"]),
        target=str(training["target"]),
        metrics={
            split: {k: float(v) for k, v in scores.items()}
            for split, scores in entry["metrics"].items()
        },
        libraries={k: str(v) for k, v in entry["libraries"].items()},
        sha256=str(entry["sha256"]),
    )


class ModelRegistry:
    """Набор загруженных моделей. Обучение после загрузки не нужно."""

    def __init__(self, loaded: Mapping[str, _LoadedModel]) -> None:
        self._loaded = dict(loaded)

    @property
    def models(self) -> dict[str, ModelInfo]:
        return {model_id: item.info for model_id, item in self._loaded.items()}

    def list_models(self) -> list[ModelInfo]:
        return [item.info for item in self._loaded.values()]

    def get_info(self, model_id: str) -> ModelInfo:
        return self._get(model_id).info

    def _get(self, model_id: str) -> _LoadedModel:
        try:
            return self._loaded[model_id]
        except KeyError:
            raise UnknownModelError(model_id, sorted(self._loaded)) from None

    def predict(self, model_id: str, features: ForecastFeatures) -> Forecast:
        """Прогноз для одного набора признаков.

        Бросает ``UnknownModelError`` и ``InvalidFeaturesError``.
        """
        item = self._get(model_id)
        if not isinstance(features, ForecastFeatures):
            raise InvalidFeaturesError(
                "features должен быть объектом ForecastFeatures "
                "(см. ForecastFeatures.from_mapping)."
            )
        values = features.validated_values()
        log_rms = _run_pipeline(item.pipeline, values)
        try:
            daily_rms = math.exp(log_rms)
        except OverflowError:
            raise ForecastError(
                f"Прогноз log_rms={log_rms} вне допустимого диапазона."
            ) from None
        return Forecast(
            model_id=item.info.model_id,
            model_version=item.info.model_version,
            log_rms=log_rms,
            daily_rms=daily_rms,
        )


def _read_manifest(directory: Path) -> dict[str, Any]:
    path = directory / MANIFEST_NAME
    if not path.is_file():
        raise ModelLoadError(
            f"Не найден {path}. Артефакты берутся из репозитория (папка artifacts/) "
            "или создаются scripts/build_forecasting_artifacts.py."
        )
    manifest: dict[str, Any]
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ModelLoadError(f"Манифест {path} не читается как JSON.") from exc
    if manifest.get("manifest_version") != _SUPPORTED_MANIFEST_VERSION:
        raise ModelLoadError("Неподдерживаемая версия манифеста моделей.")
    if manifest.get("feature_schema_version") != FEATURE_SCHEMA_VERSION:
        raise ModelLoadError(
            "Версия схемы признаков в манифесте не совпадает с кодом: "
            f"{manifest.get('feature_schema_version')!r} и {FEATURE_SCHEMA_VERSION!r}."
        )
    if tuple(manifest.get("input_features", ())) != FEATURE_FIELDS:
        raise ModelLoadError("Порядок признаков в манифесте не совпадает с кодом.")
    return manifest


def _load_one(
    entry: Mapping[str, Any], manifest: Mapping[str, Any], directory: Path
) -> _LoadedModel:
    model_id = str(entry.get("model_id"))
    path = directory / "models" / str(entry["file"])
    if not path.is_file():
        raise ModelLoadError(f"{model_id}: нет файла модели {path}.")
    if file_sha256(path) != entry["sha256"]:
        raise ModelLoadError(
            f"{model_id}: контрольная сумма файла {path.name} не совпала."
        )
    expected_sklearn = entry["libraries"]["scikit-learn"]
    if sklearn.__version__ != expected_sklearn:
        raise ModelLoadError(
            f"{model_id}: модель сохранена в scikit-learn {expected_sklearn}, "
            f"а установлен {sklearn.__version__}."
        )
    # joblib использует pickle: грузим только артефакты команды (SHA-256 проверен).
    pipeline = joblib.load(path)
    loaded = _LoadedModel(info=_parse_info(entry, manifest), pipeline=pipeline)

    smoke = entry["smoke_example"]
    expected = float(smoke["log_rms"])
    values = ForecastFeatures.from_mapping(smoke["features"]).validated_values()
    actual = _run_pipeline(pipeline, values)
    if abs(actual - expected) > SMOKE_TOLERANCE:
        raise ModelLoadError(
            f"{model_id}: тестовый пример дал {actual}, ожидалось {expected}."
        )
    return loaded


def load_models(artifacts_dir: Path | str | None = None) -> ModelRegistry:
    """Загрузить все модели из манифеста и проверить их.

    Проверяются версия схемы, порядок признаков, SHA-256 файлов, версия
    scikit-learn и контрольный пример каждой модели.
    """
    directory = (
        Path(artifacts_dir) if artifacts_dir is not None else default_artifacts_dir()
    )
    manifest = _read_manifest(directory)
    loaded: dict[str, _LoadedModel] = {}
    try:
        for entry in manifest["models"]:
            item = _load_one(entry, manifest, directory)
            loaded[item.info.model_id] = item
    except (KeyError, TypeError, ValueError) as exc:
        raise ModelLoadError(
            f"Манифест моделей неполон или поврежден: {exc!r}."
        ) from exc
    if not loaded:
        raise ModelLoadError("В манифесте нет ни одной модели.")
    return ModelRegistry(loaded)


@lru_cache(maxsize=1)
def default_registry() -> ModelRegistry:
    """Реестр из папки по умолчанию; загружается один раз за процесс."""
    return load_models()


def predict(model_id: str, features: ForecastFeatures) -> Forecast:
    """Прогноз выбранной моделью из реестра по умолчанию."""
    return default_registry().predict(model_id, features)
