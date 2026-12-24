"""Преобразования признаков для сохраняемого KNN-пайплайна."""

import numpy as np
import pandas as pd

BASE_FEATURES = ["vol_5d", "vol_21d", "vol_63d"]
EXTENDED_FEATURES = [
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "vol_5d",
    "vol_21d",
    "vol_63d",
    "range_vol_21d",
    "drawdown_21d",
    "turnover_21d",
    "turnover_ratio_5_63",
    "imoex_ret_1d",
    "imoex_vol_21d",
]
FEATURE_MODES = {
    "volatility": "3 прошлые волатильности",
    "extended": "12 исходных признаков",
    "engineered": "Логарифмы и отношения волатильностей",
}
LOG_FLOOR = 1e-8


def build_features(frame: pd.DataFrame, mode: str = "volatility") -> pd.DataFrame:
    """Только доступные на дату прогноза признаки; никаких будущих флагов.

    Все преобразования заданы заранее и не оценивают статистики по val/test.
    Статистики StandardScaler обучаются отдельным шагом пайплайна на train.
    """
    if mode not in FEATURE_MODES:
        raise ValueError(f"Неизвестный набор признаков: {mode}")
    columns = BASE_FEATURES if mode == "volatility" else EXTENDED_FEATURES
    result = frame[columns].copy()
    if mode != "engineered":
        return result

    volatility_columns = [
        "vol_5d",
        "vol_21d",
        "vol_63d",
        "range_vol_21d",
        "imoex_vol_21d",
    ]
    for column in volatility_columns:
        result[column] = np.log(result[column].clip(lower=LOG_FLOOR))
    for column in ["turnover_21d", "turnover_ratio_5_63"]:
        if (result[column] < 0).any():
            raise ValueError(f"Отрицательные значения в {column}")
        result[column] = np.log1p(result[column])
    result["vol_ratio_5_21"] = frame["vol_5d"] / frame["vol_21d"].clip(lower=LOG_FLOOR)
    result["vol_ratio_21_63"] = frame["vol_21d"] / frame["vol_63d"].clip(
        lower=LOG_FLOOR
    )
    return result
