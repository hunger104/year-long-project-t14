"""Библиотека прогнозирования волатильности для сервиса MOEX Risk Service.

Прогнозируем ln(RMS дневных лог-доходностей за следующие 21 торговое
наблюдение). Признаки используют данные до закрытия даты ``as_of`` включительно.
Модуль не зависит от HTTP и базы данных.

Пример::

    from moex_ml.forecasting import ForecastFeatures, load_models

    registry = load_models()                  # проверяет файлы моделей
    for info in registry.list_models():
        print(info.model_id, info.model_version, info.metrics["test"])

    features = ForecastFeatures.from_mapping({...12 полей...})
    result = registry.predict("linear-v1", features)
    result.log_rms, result.daily_rms, result.model_version

Ошибки: ``UnknownModelError``, ``InvalidFeaturesError``, ``ModelLoadError``
(все наследуют ``ForecastError``; у каждой есть строковый атрибут ``code``).
"""

from moex_ml.forecasting.errors import (
    ForecastError,
    InvalidFeaturesError,
    ModelLoadError,
    UnknownModelError,
)
from moex_ml.forecasting.registry import (
    Forecast,
    ModelInfo,
    ModelRegistry,
    default_artifacts_dir,
    default_registry,
    load_models,
    predict,
)
from moex_ml.forecasting.schema import (
    FEATURE_DESCRIPTIONS,
    FEATURE_FIELDS,
    FEATURE_SCHEMA_VERSION,
    ForecastFeatures,
)

__all__ = [
    "FEATURE_DESCRIPTIONS",
    "FEATURE_FIELDS",
    "FEATURE_SCHEMA_VERSION",
    "Forecast",
    "ForecastError",
    "ForecastFeatures",
    "InvalidFeaturesError",
    "ModelInfo",
    "ModelLoadError",
    "ModelRegistry",
    "UnknownModelError",
    "default_artifacts_dir",
    "default_registry",
    "load_models",
    "predict",
]
