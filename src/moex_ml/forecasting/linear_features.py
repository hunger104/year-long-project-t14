"""Преобразования признаков для линейной модели «цена + IMOEX».

Формулы те же, что в ноутбуке ``notebooks/ML_linear.ipynb``: логарифм от
волатильностей, остальные признаки без изменений. Функция стоит первым шагом
сохраненного pipeline, поэтому ее путь импорта нельзя менять без переэкспорта
модели.
"""

from __future__ import annotations

from typing import Final

import numpy as np
import pandas as pd

# Порядок столбцов на входе модели (после преобразования).
LINEAR_COLUMNS: Final[tuple[str, ...]] = (
    "ret_1d",
    "ret_5d",
    "ret_21d",
    "drawdown_21d",
    "log_vol_5d",
    "log_vol_21d",
    "log_vol_63d",
    "log_range_vol_21d",
    "imoex_ret_1d",
    "log_imoex_vol_21d",
)


def build_linear_features(frame: pd.DataFrame) -> pd.DataFrame:
    """Из исходных 12 признаков получить 10 столбцов для линейной модели."""
    result = pd.DataFrame(index=frame.index)
    for name in ("ret_1d", "ret_5d", "ret_21d", "drawdown_21d"):
        result[name] = frame[name].astype(float)
    for name in ("vol_5d", "vol_21d", "vol_63d", "range_vol_21d"):
        result[f"log_{name}"] = np.log(frame[name].astype(float))
    result["imoex_ret_1d"] = frame["imoex_ret_1d"].astype(float)
    result["log_imoex_vol_21d"] = np.log(frame["imoex_vol_21d"].astype(float))
    return result[list(LINEAR_COLUMNS)]
