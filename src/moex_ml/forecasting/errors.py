"""Прикладные ошибки библиотеки прогнозирования.

Это обычные исключения Python, без привязки к HTTP. Атрибут ``code`` стабилен:
по нему приложение может выбрать свой ответ (например, 404 или 400).
"""

from __future__ import annotations


class ForecastError(Exception):
    """Базовая ошибка библиотеки прогнозирования."""

    code = "forecast_error"


class UnknownModelError(ForecastError):
    """Запрошена модель, которой нет в реестре."""

    code = "unknown_model"

    def __init__(self, model_id: str, available: list[str]) -> None:
        self.model_id = model_id
        self.available = available
        names = ", ".join(available)
        super().__init__(f"Неизвестная модель {model_id!r}. Доступные модели: {names}.")


class InvalidFeaturesError(ForecastError):
    """Признаки нельзя подать в модель (пропуск, NaN, недопустимое значение)."""

    code = "invalid_features"

    def __init__(self, message: str, fields: list[str] | None = None) -> None:
        self.fields = fields or []
        super().__init__(message)


class ModelLoadError(ForecastError):
    """Артефакт модели поврежден, не совпадает с манифестом или окружением."""

    code = "model_load_error"
