"""Фиксированная схема признаков для прогнозирующих моделей.

Все признаки считаются по данным до закрытия даты ``as_of`` включительно.
Таргет, ``split`` и любые флаги, зависящие от будущего окна
(``is_clean_window``, ``is_trainable``, ``halt_days_in_target_21d`` и т. п.),
в схему не входят.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields
from typing import Final

from moex_ml.forecasting.errors import InvalidFeaturesError
from moex_ml.knn_features import EXTENDED_FEATURES

FEATURE_SCHEMA_VERSION: Final = "1"

# Порядок важен: именно в нем признаки подаются в обе модели.
FEATURE_FIELDS: Final[tuple[str, ...]] = tuple(EXTENDED_FEATURES)

# Поля таблицы Андрея, которые нельзя передавать в модель или в файл признаков.
FORBIDDEN_FIELDS: Final[frozenset[str]] = frozenset(
    {
        "target_vol_21d",
        "target_vol_21d_std_ann",
        "split",
        "is_trainable",
        "is_clean_window",
        "halt_days_in_target_21d",
        "reopen_in_target_21d",
    }
)

# Единицы и смысл полей. Используется в документации и в метаданных файла.
FEATURE_DESCRIPTIONS: Final[dict[str, str]] = {
    "ret_1d": "лог-доходность за день с дивидендами, доля (0.01 = 1%)",
    "ret_5d": "сумма дневных лог-доходностей за 5 наблюдений, доля",
    "ret_21d": "сумма дневных лог-доходностей за 21 наблюдение, доля",
    "vol_5d": "RMS дневных лог-доходностей за 5 наблюдений, доля",
    "vol_21d": "RMS дневных лог-доходностей за 21 наблюдение, доля",
    "vol_63d": "RMS дневных лог-доходностей за 63 наблюдения, доля",
    "range_vol_21d": "волатильность Паркинсона (high, low) за 21 наблюдение, доля",
    "drawdown_21d": "close / максимум close за 21 наблюдение - 1, доля, не больше 0",
    "turnover_21d": "средний дневной оборот (value) за 21 наблюдение, рубли",
    "turnover_ratio_5_63": "оборот за 5 наблюдений / оборот за 63, без единиц",
    "imoex_ret_1d": "лог-доходность индекса IMOEX за день, доля",
    "imoex_vol_21d": "RMS дневных лог-доходностей IMOEX за 21 наблюдение, доля",
}

# Поля, у которых модель берет логарифм: нужны строго положительные значения.
POSITIVE_FIELDS: Final[tuple[str, ...]] = (
    "vol_5d",
    "vol_21d",
    "vol_63d",
    "range_vol_21d",
    "imoex_vol_21d",
)
# Поля под log1p: нужны неотрицательные значения.
NON_NEGATIVE_FIELDS: Final[tuple[str, ...]] = ("turnover_21d", "turnover_ratio_5_63")


@dataclass(frozen=True, slots=True)
class ForecastFeatures:
    """Признаки одной акции на одну дату ``as_of``.

    ``None`` означает, что значения нет (например, не накоплено окно в 63
    наблюдения). Пропуски не заменяются нулями: ``predict`` вернет ошибку.
    """

    ret_1d: float | None
    ret_5d: float | None
    ret_21d: float | None
    vol_5d: float | None
    vol_21d: float | None
    vol_63d: float | None
    range_vol_21d: float | None
    drawdown_21d: float | None
    turnover_21d: float | None
    turnover_ratio_5_63: float | None
    imoex_ret_1d: float | None
    imoex_vol_21d: float | None

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> ForecastFeatures:
        """Собрать признаки из словаря. Лишние и недостающие ключи считаются ошибкой."""
        unknown = sorted(set(values) - set(FEATURE_FIELDS))
        missing = sorted(set(FEATURE_FIELDS) - set(values))
        if unknown or missing:
            parts = []
            if unknown:
                parts.append(f"лишние поля: {', '.join(unknown)}")
            if missing:
                parts.append(f"нет полей: {', '.join(missing)}")
            raise InvalidFeaturesError(
                "Неверный набор признаков (" + "; ".join(parts) + ").",
                unknown + missing,
            )
        converted: dict[str, float | None] = {}
        bad: list[str] = []
        for name in FEATURE_FIELDS:
            raw = values[name]
            if raw is None:
                converted[name] = None
            elif isinstance(raw, bool) or not isinstance(raw, int | float):
                bad.append(name)
            else:
                converted[name] = float(raw)
        if bad:
            raise InvalidFeaturesError(
                f"Признаки должны быть числами или None: {', '.join(bad)}.", bad
            )
        return cls(**converted)

    def to_dict(self) -> dict[str, float | None]:
        """Значения в порядке FEATURE_FIELDS."""
        return {name: getattr(self, name) for name in FEATURE_FIELDS}

    def validated_values(self) -> list[float]:
        """Проверить значения и вернуть их в порядке FEATURE_FIELDS.

        Ошибка, если есть пропуск, NaN/inf или значение, для которого модель
        не может взять логарифм.
        """
        current = self.to_dict()
        missing = [n for n, v in current.items() if v is None]
        if missing:
            raise InvalidFeaturesError(
                f"Нет значений признаков: {', '.join(missing)}.", missing
            )
        numbers = {n: float(v) for n, v in current.items() if v is not None}
        not_finite = [n for n, v in numbers.items() if not math.isfinite(v)]
        if not_finite:
            raise InvalidFeaturesError(
                f"Признаки не конечны (NaN или inf): {', '.join(not_finite)}.",
                not_finite,
            )
        non_positive = [n for n in POSITIVE_FIELDS if numbers[n] <= 0.0]
        if non_positive:
            raise InvalidFeaturesError(
                "Волатильность должна быть строго положительной: "
                f"{', '.join(non_positive)}.",
                non_positive,
            )
        negative = [n for n in NON_NEGATIVE_FIELDS if numbers[n] < 0.0]
        if negative:
            raise InvalidFeaturesError(
                f"Оборот не может быть отрицательным: {', '.join(negative)}.",
                negative,
            )
        return [numbers[name] for name in FEATURE_FIELDS]


def _check_dataclass_matches_schema() -> None:
    declared = tuple(f.name for f in fields(ForecastFeatures))
    if declared != FEATURE_FIELDS:
        raise RuntimeError("Поля ForecastFeatures не совпадают с FEATURE_FIELDS.")


_check_dataclass_matches_schema()
