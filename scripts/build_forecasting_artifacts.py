"""Подготовка файла признаков и экспорт моделей для библиотеки прогнозирования.

Что делает скрипт:
1. берет подготовленные данные Андрея (Kaggle, версия 1) и проверяет SHA-256;
2. пишет файл признаков artifacts/features/features_v1.csv.gz (12 полей, без
   таргета и будущих флагов, пропуски остаются пустыми);
3. независимо пересчитывает признаки из prices_clean.csv и проверяет, что на
   дату t они не зависят от данных после t (аудит);
4. обучает LinearRegression «цена + IMOEX» и KNN так же, как ноутбуки
   ML_linear и ML_knn, и сохраняет pipeline целиком;
5. сверяет метрики с reports/ и прогнозы с ноутбуками (если файлы есть);
6. пишет manifest.json и examples/forecast_examples.json.

Запуск из корня проекта:
    python scripts/build_forecasting_artifacts.py
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import platform
import shutil
import subprocess
import sys
import tempfile
from functools import partial
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moex_ml.forecasting import feature_audit  # noqa: E402
from moex_ml.forecasting.linear_features import (  # noqa: E402
    LINEAR_COLUMNS,
    build_linear_features,
)
from moex_ml.forecasting.registry import file_sha256  # noqa: E402
from moex_ml.forecasting.schema import (  # noqa: E402
    FEATURE_DESCRIPTIONS,
    FEATURE_FIELDS,
    FEATURE_SCHEMA_VERSION,
    FORBIDDEN_FIELDS,
)
from moex_ml.knn_features import build_features  # noqa: E402
from moex_ml.metrics import evaluate_forecasts  # noqa: E402

DATASET_HANDLE = "andrejmaximov/moex-prepped/versions/1"
DATASET_VERSION = "moex-prepped-v1"
EXPECTED_SHA256 = {
    "model_dataset.csv": "2d4c460d428707ef9cefcbdee5cc8bf66c1af80de627ee19b1038596d794f777",  # noqa: E501
    "prices_clean.csv": "9e9479bb308b29b15dbd1dd55876146f61d145f4cb07afa8dd2bf8381b525858",  # noqa: E501
}
TARGET = "target_vol_21d"
SAMPLE_FLAG = "is_clean_window"
MODEL_VERSION = "1.0.0"
METRIC_TOLERANCE = 1e-6  # допуск при сверке метрик с отчетами команды
PREDICTION_TOLERANCE = 1e-8  # допуск по условию задания, лог-шкала
FEATURES_FILE = "features_v1.csv.gz"
TARGET_TEXT = "ln(RMS дневных лог-доходностей за следующие 21 торговое наблюдение)"

# Для проверки на реальных датах: (акция, желаемая дата, раздел). Берется ближайшая
# строка выборки не раньше желаемой даты.
EXAMPLE_REQUESTS = [
    ("SBER", "2024-06-17", "val"),
    ("SBER", "2025-06-16", "test"),
    ("SBER", "2026-06-15", "test"),
    ("GAZP", "2024-03-15", "val"),
    ("GAZP", "2025-09-15", "test"),
    ("LKOH", "2025-03-14", "test"),
    ("YDEX", "2025-12-15", "test"),
]
# Имя прогноза ноутбука -> (папка, префикс файла).
NOTEBOOK_PREDICTIONS = {
    "linear-v1": ("linear", "LinReg_cena_imoex"),
    "knn-v1": ("knn", "KNN_selected"),
}
# Имя модели в отчетах reports/*/metrics_*.csv.
REPORT_NAMES = {
    "linear-v1": ("linear", "LinReg_cena+imoex"),
    "knn-v1": ("knn", "KNN_selected"),
}


def log(message: str) -> None:
    print(message, flush=True)


# ---------------------------------------------------------------- данные


def ensure_data(data_dir: Path) -> dict[str, Path]:
    """Вернуть пути к двум CSV; при нужде скачать их и проверить SHA-256."""
    paths = {name: data_dir / name for name in EXPECTED_SHA256}

    def valid() -> bool:
        return all(
            p.exists() and file_sha256(p) == EXPECTED_SHA256[n]
            for n, p in paths.items()
        )

    if not valid():
        import kagglehub

        data_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as tmp:
            # kagglehub не пишет в непустую папку, поэтому качаем во временную
            got = Path(
                kagglehub.dataset_download(DATASET_HANDLE, output_dir=f"{tmp}/kaggle")
            )
            for name in paths:
                shutil.copy(got / name, paths[name])
        if not valid():
            raise SystemExit("SHA-256 скачанных файлов не совпал с ожидаемым.")
    log(f"Данные: {DATASET_HANDLE}, контрольные суммы совпали")
    return paths


# ---------------------------------------------------------------- признаки


def deterministic_gzip(payload: bytes) -> bytes:
    """gzip без времени в заголовке, чтобы контрольная сумма не зависела от запуска."""
    buffer = io.BytesIO()
    with gzip.GzipFile(
        filename="", mode="wb", fileobj=buffer, mtime=0, compresslevel=9
    ) as gz:
        gz.write(payload)
    return buffer.getvalue()


def build_features_table(model_dataset: pd.DataFrame) -> pd.DataFrame:
    table = model_dataset[["secid", "trade_date", *FEATURE_FIELDS]].copy()
    table.insert(2, "dataset_version", DATASET_VERSION)
    table.insert(3, "feature_schema_version", FEATURE_SCHEMA_VERSION)
    table = table.sort_values(["secid", "trade_date"]).reset_index(drop=True)
    forbidden = FORBIDDEN_FIELDS & set(table.columns)
    assert not forbidden, f"В файле признаков запрещенные поля: {forbidden}"
    assert not table.duplicated(["secid", "trade_date", "dataset_version"]).any()
    inf_mask = np.isinf(table[list(FEATURE_FIELDS)].to_numpy(dtype=float))
    assert not inf_mask.any(), "В признаках есть inf"
    return table


def audit_features(
    table: pd.DataFrame, model_dataset: pd.DataFrame, prices_path: Path, samples: int
) -> dict[str, Any]:
    prices = pd.read_csv(prices_path, parse_dates=["trade_date"])
    dividends = model_dataset[["secid", "trade_date", "div"]]
    prices = prices.merge(
        dividends, on=["secid", "trade_date"], how="left", validate="1:1"
    )
    assert prices["div"].notna().all(), "Не нашлись дивиденды для строк цен"
    log("Аудит: пересчет признаков из prices_clean.csv")
    recomputed = feature_audit.recompute_features(prices)
    full = feature_audit.compare_tables(table, recomputed)
    log(f"  полный пересчет, строк {full['rows']}: ok={full['ok']}")

    rng = np.random.default_rng(20261224)
    usable = table.dropna(subset=list(FEATURE_FIELDS))[["secid", "trade_date"]]
    chosen = usable.iloc[
        rng.choice(len(usable), size=min(samples, len(usable)), replace=False)
    ]
    points = [(str(r.secid), pd.Timestamp(r.trade_date)) for r in chosen.itertuples()]
    truncated = feature_audit.truncation_check(prices, table, points)
    log(
        f"  без будущих данных, точек {truncated['checked_points']}: "
        f"ok={truncated['ok']}"
    )
    if not (full["ok"] and truncated["ok"]):
        raise SystemExit(f"Аудит признаков не пройден: {full} {truncated}")
    return {
        "method": (
            "Признаки пересчитаны независимым кодом "
            "(moex_ml.forecasting.feature_audit) "
            "из prices_clean.csv и дивидендов; дополнительно для случайных "
            "(акция, дата) пересчитаны по строкам не позже этой даты."
        ),
        "seed": 20261224,
        "full_recompute": full,
        "truncation_check": truncated,
    }


def write_features(
    table: pd.DataFrame,
    out_dir: Path,
    audit: dict[str, Any] | None,
    sources: dict[str, Path],
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = table.to_csv(index=False, lineterminator="\n").encode("utf-8")
    target = out_dir / FEATURES_FILE
    target.write_bytes(deterministic_gzip(payload))
    meta = {
        "file": FEATURES_FILE,
        "sha256": file_sha256(target),
        "sha256_uncompressed_csv": hashlib.sha256(payload).hexdigest(),
        "rows": len(table),
        "secids": int(table["secid"].nunique()),
        "first_trade_date": str(table["trade_date"].min()),
        "last_trade_date": str(table["trade_date"].max()),
        "dataset_version": DATASET_VERSION,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "key": ["secid", "trade_date", "dataset_version"],
        "source": {
            "dataset": DATASET_HANDLE,
            "files_sha256": {n: EXPECTED_SHA256[n] for n in sources},
        },
        "columns": [
            {"name": "secid", "type": "str", "description": "тикер акции"},
            {
                "name": "trade_date",
                "type": "date",
                "description": "дата as_of (YYYY-MM-DD)",
            },
            {"name": "dataset_version", "type": "str", "description": "версия данных"},
            {
                "name": "feature_schema_version",
                "type": "str",
                "description": "версия схемы признаков",
            },
            *[
                {
                    "name": name,
                    "type": "float",
                    "description": FEATURE_DESCRIPTIONS[name],
                    "missing": int(table[name].isna().sum()),
                }
                for name in FEATURE_FIELDS
            ],
        ],
        "availability": (
            "Все признаки считаются по данным до закрытия trade_date включительно. "
            "Таргет, split и флаги, зависящие от будущего окна, в файл не входят."
        ),
        "missing_policy": (
            "Пустая ячейка означает, что значение нельзя посчитать (окно еще не "
            "накоплено). Нули вместо пропусков не подставляются; predict() для такой "
            "строки возвращает ошибку."
        ),
        "audit": audit,
    }
    (out_dir / "features_v1.meta.json").write_text(
        json.dumps(meta, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    log(
        f"Файл признаков: {target} ({target.stat().st_size / 1e6:.1f} МБ), "
        f"строк {len(table)}"
    )
    return meta


# ---------------------------------------------------------------- модели


def make_linear() -> Pipeline:
    return Pipeline(
        [
            ("features", FunctionTransformer(build_linear_features, validate=False)),
            ("scale", StandardScaler()),
            ("model", LinearRegression()),
        ]
    )


def make_knn() -> Pipeline:
    return Pipeline(
        [
            (
                "features",
                FunctionTransformer(
                    partial(build_features, mode="engineered"), validate=False
                ),
            ),
            ("scale", StandardScaler()),
            (
                "model",
                KNeighborsRegressor(
                    n_neighbors=50,
                    weights="distance",
                    metric="euclidean",
                    algorithm="kd_tree",
                    n_jobs=1,
                ),
            ),
        ]
    )


def split_sample(data: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Те же выборки, что в ноутбуках: is_clean_window == 1, порядок дата + акция."""
    data = data.sort_values(["secid", "trade_date"]).reset_index(drop=True)
    sample = data[data[SAMPLE_FLAG] == 1]
    return {
        name: sample[sample["split"] == name]
        .sort_values(["trade_date", "secid"])
        .reset_index(drop=True)
        for name in ("train", "val", "test")
    }


def report_metrics(report_dir: Path, split: str, name: str) -> dict[str, float]:
    table = pd.read_csv(
        ROOT
        / "reports"
        / report_dir
        / f"metrics_{'validation' if split == 'val' else 'test'}.csv"
    )
    row = table[table["model"] == name].iloc[0]
    return {"qlike": float(row["qlike"]), "rmse_log": float(row["rmse_log"])}


def read_notebook_predictions(
    directory: Path, prefix: str, split: str
) -> pd.DataFrame | None:
    path = directory / f"{prefix}_{split}_predictions.csv"
    if not path.exists():
        return None
    return pd.read_csv(path, parse_dates=["trade_date"])


def git_head() -> str:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            capture_output=True,
            text=True,
            check=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def build_models(
    parts: dict[str, pd.DataFrame],
    out_dir: Path,
    notebook_dirs: dict[str, Path],
    require_notebook: bool,
) -> tuple[list[dict[str, Any]], dict[str, dict[str, pd.Series]]]:
    train = parts["train"]
    descriptions = {
        "linear-v1": (
            "Линейная регрессия «цена + IMOEX»: 10 признаков, логарифмы "
            "волатильностей, "
            "StandardScaler. Выбрана по QLIKE на val среди линейных вариантов."
        ),
        "knn-v1": (
            "KNN: 50 соседей, веса по расстоянию, 14 преобразованных признаков "
            "(логарифмы, log1p оборота, отношения волатильностей), StandardScaler. "
            "Выбрана по QLIKE на val среди 18 конфигураций."
        ),
    }
    builders = {"linear-v1": make_linear, "knn-v1": make_knn}
    used = {
        "linear-v1": list(LINEAR_COLUMNS),
        "knn-v1": list(
            build_features(train[list(FEATURE_FIELDS)].head(1), "engineered").columns
        ),
    }
    entries: list[dict[str, Any]] = []
    predictions: dict[str, dict[str, pd.Series]] = {}
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    for model_id, builder in builders.items():
        log(f"Обучение {model_id}")
        pipeline = builder()
        pipeline.fit(train[list(FEATURE_FIELDS)], train[TARGET])
        file_name = f"{model_id}.joblib"
        path = out_dir / "models" / file_name
        joblib.dump(pipeline, path, compress=3)

        metrics: dict[str, dict[str, float]] = {}
        predictions[model_id] = {}
        notebook_check: dict[str, Any] = {}
        for split in ("val", "test"):
            part = parts[split]
            predicted = pd.Series(
                pipeline.predict(part[list(FEATURE_FIELDS)]), index=part.index
            )
            predictions[model_id][split] = predicted
            scores = evaluate_forecasts(part[TARGET].to_numpy(), predicted.to_numpy())
            metrics[split] = {**scores, "n_rows": float(len(part))}
            folder, name = REPORT_NAMES[model_id]
            expected = report_metrics(Path(folder), split, name)
            for key, value in expected.items():
                if abs(scores[key] - value) > METRIC_TOLERANCE:
                    raise SystemExit(
                        f"{model_id} {split} {key}: {scores[key]} "
                        f"не совпало с отчетом {value}"
                    )
            folder_key, prefix = NOTEBOOK_PREDICTIONS[model_id]
            nb = read_notebook_predictions(notebook_dirs[folder_key], prefix, split)
            if nb is None:
                if require_notebook:
                    raise SystemExit(
                        f"Нет прогнозов ноутбука {prefix}_{split}_predictions.csv в "
                        f"{notebook_dirs[folder_key]}. Запустите ноутбук или укажите "
                        "--skip-notebook-check."
                    )
                notebook_check[split] = None
                continue
            merged = (
                part[["trade_date", "secid"]]
                .assign(mine=predicted.to_numpy())
                .merge(nb, on=["trade_date", "secid"], how="inner", validate="1:1")
            )
            if len(merged) != len(part) or len(nb) != len(part):
                raise SystemExit(
                    f"{model_id} {split}: строки ноутбука и выборки не совпали"
                )
            diff = float(np.abs(merged["mine"] - merged["y_pred_log"]).max())
            if diff > PREDICTION_TOLERANCE:
                raise SystemExit(f"{model_id} {split}: расхождение с ноутбуком {diff}")
            notebook_check[split] = {"rows": len(merged), "max_abs_diff_log": diff}
            log(
                f"  {split}: совпадение с ноутбуком по {len(merged)} строкам, "
                f"max diff {diff:.2e}"
            )

        entries.append(
            {
                "model_id": model_id,
                "model_version": MODEL_VERSION,
                "description": descriptions[model_id],
                "estimator": type(pipeline.named_steps["model"]).__name__,
                "hyperparameters": {
                    k: v
                    for k, v in pipeline.named_steps["model"].get_params().items()
                    if isinstance(v, str | int | float | bool | type(None))
                },
                "file": file_name,
                "sha256": file_sha256(path),
                "used_features": used[model_id],
                "training": {
                    "first_as_of": str(train["trade_date"].min().date()),
                    "last_as_of": str(train["trade_date"].max().date()),
                    "n_rows": len(train),
                    "target": TARGET_TEXT + f", столбец {TARGET}",
                    "sample": (
                        "строки is_clean_window == 1 (без остановок торгов в прошлых и "
                        "будущих 21 днях). Фильтр применяется только при обучении и "
                        "оценке; при прогнозе по нему разрешенность не определяется."
                    ),
                    "tuning": "параметры выбраны на val; на test не подбирались",
                },
                "metrics": metrics,
                "metrics_note": (
                    "QLIKE и RMSE логарифмического таргета на строках "
                    "is_clean_window == 1; "
                    "меньше значит лучше. Совпадают с reports/*/metrics_*.csv."
                ),
                "verified_against_notebook": notebook_check,
                "libraries": {
                    "python": platform.python_version(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit-learn": sklearn.__version__,
                    "joblib": joblib.__version__,
                },
            }
        )
    return entries, predictions


# ---------------------------------------------------------------- примеры


def pick_examples(
    parts: dict[str, pd.DataFrame],
    predictions: dict[str, dict[str, pd.Series]],
    notebook_dirs: dict[str, Path],
) -> list[dict[str, Any]]:
    examples = []
    for secid, wanted, split in EXAMPLE_REQUESTS:
        part = parts[split]
        rows = part[
            (part["secid"] == secid) & (part["trade_date"] >= pd.Timestamp(wanted))
        ]
        if rows.empty:
            raise SystemExit(f"Нет строки для примера {secid} {wanted} {split}")
        idx = rows.index[0]
        row = part.loc[idx]
        expected: dict[str, Any] = {}
        for model_id, (folder, prefix) in NOTEBOOK_PREDICTIONS.items():
            nb = read_notebook_predictions(notebook_dirs[folder], prefix, split)
            nb_value = None
            if nb is not None:
                hit = nb[
                    (nb["secid"] == secid) & (nb["trade_date"] == row["trade_date"])
                ]
                nb_value = float(hit["y_pred_log"].iloc[0])
            expected[model_id] = {
                "pipeline_log_rms": float(predictions[model_id][split].loc[idx]),
                "notebook_log_rms": nb_value,
            }
        examples.append(
            {
                "secid": secid,
                "as_of": str(row["trade_date"].date()),
                "split": split,
                "features": {name: float(row[name]) for name in FEATURE_FIELDS},
                "actual_log_rms": float(row[TARGET]),
                "expected": expected,
            }
        )
    return examples


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data" / "processed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "artifacts")
    parser.add_argument("--examples-dir", type=Path, default=ROOT / "examples")
    parser.add_argument(
        "--linear-predictions-dir", type=Path, default=ROOT / "reports" / "linear"
    )
    parser.add_argument(
        "--knn-predictions-dir", type=Path, default=ROOT / "reports" / "knn"
    )
    parser.add_argument("--skip-notebook-check", action="store_true")
    parser.add_argument("--skip-audit", action="store_true")
    parser.add_argument("--audit-samples", type=int, default=400)
    args = parser.parse_args()
    notebook_dirs = {
        "linear": args.linear_predictions_dir,
        "knn": args.knn_predictions_dir,
    }

    sources = ensure_data(args.data_dir)
    model_dataset = pd.read_csv(
        sources["model_dataset.csv"], parse_dates=["trade_date"]
    )
    table = build_features_table(model_dataset)
    audit = (
        None
        if args.skip_audit
        else audit_features(
            table, model_dataset, sources["prices_clean.csv"], args.audit_samples
        )
    )
    table["trade_date"] = table["trade_date"].dt.strftime("%Y-%m-%d")
    features_meta = write_features(table, args.out_dir / "features", audit, sources)

    parts = split_sample(model_dataset)
    entries, predictions = build_models(
        parts,
        args.out_dir,
        notebook_dirs,
        require_notebook=not args.skip_notebook_check,
    )
    examples = pick_examples(parts, predictions, notebook_dirs)

    for entry in entries:
        sample = examples[0]
        entry["smoke_example"] = {
            "secid": sample["secid"],
            "as_of": sample["as_of"],
            "features": sample["features"],
            "log_rms": sample["expected"][entry["model_id"]]["pipeline_log_rms"],
        }
    manifest = {
        "manifest_version": 1,
        "feature_schema_version": FEATURE_SCHEMA_VERSION,
        "dataset": {
            "version": DATASET_VERSION,
            "handle": DATASET_HANDLE,
            "model_dataset_sha256": EXPECTED_SHA256["model_dataset.csv"],
            "prices_clean_sha256": EXPECTED_SHA256["prices_clean.csv"],
        },
        "features_file": {
            "path": f"features/{FEATURES_FILE}",
            "sha256": features_meta["sha256"],
            "rows": features_meta["rows"],
        },
        "input_features": list(FEATURE_FIELDS),
        "target": TARGET_TEXT,
        "horizon_observations": 21,
        "export_base_commit": git_head(),
        "export_script": "scripts/build_forecasting_artifacts.py",
        "models": entries,
    }
    (args.out_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    args.examples_dir.mkdir(parents=True, exist_ok=True)
    (args.examples_dir / "forecast_examples.json").write_text(
        json.dumps(
            {
                "description": (
                    "Реальные строки из файла признаков и ожидаемые прогнозы в "
                    "логарифмической шкале. notebook_log_rms взят из CSV, сохраненных "
                    "ноутбуками ML_linear и ML_knn; допуск сравнения 1e-8."
                ),
                "tolerance_log": PREDICTION_TOLERANCE,
                "dataset_version": DATASET_VERSION,
                "feature_schema_version": FEATURE_SCHEMA_VERSION,
                "examples": examples,
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    log("Готово: manifest.json и examples/forecast_examples.json записаны")


if __name__ == "__main__":
    main()
