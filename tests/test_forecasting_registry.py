"""Тесты библиотеки на настоящих артефактах из папки artifacts/."""

import json
import math
import shutil
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.neighbors import KNeighborsRegressor

import moex_ml.forecasting as forecasting
from moex_ml.forecasting import (
    FEATURE_FIELDS,
    ForecastFeatures,
    InvalidFeaturesError,
    ModelLoadError,
    ModelRegistry,
    UnknownModelError,
    default_artifacts_dir,
    load_models,
)

ROOT = Path(__file__).resolve().parents[1]
TOLERANCE = 1e-8


@pytest.fixture(scope="module")
def registry() -> ModelRegistry:
    return load_models()


@pytest.fixture(scope="module")
def examples() -> list[dict[str, Any]]:
    path = ROOT / "examples" / "forecast_examples.json"
    loaded: list[dict[str, Any]] = json.loads(path.read_text(encoding="utf-8"))[
        "examples"
    ]
    return loaded


def test_default_dir_is_project_artifacts() -> None:
    assert default_artifacts_dir() == ROOT / "artifacts"


def test_registry_describes_both_models(registry: ModelRegistry) -> None:
    infos = {info.model_id: info for info in registry.list_models()}
    assert set(infos) == {"linear-v1", "knn-v1"}
    assert registry.models.keys() == infos.keys()
    for info in infos.values():
        assert info.input_features == FEATURE_FIELDS
        assert info.feature_schema_version == "1"
        assert info.dataset_version == "moex-prepped-v1"
        assert set(info.metrics) == {"val", "test"}
        for scores in info.metrics.values():
            assert {"qlike", "rmse_log", "n_rows"} <= set(scores)
        assert info.training_first_as_of < info.training_last_as_of
        assert info.libraries["scikit-learn"]
        assert len(info.sha256) == 64
    assert infos["linear-v1"].estimator == "LinearRegression"
    assert infos["knn-v1"].estimator == "KNeighborsRegressor"
    assert len(infos["linear-v1"].used_features) == 10
    assert len(infos["knn-v1"].used_features) == 14


def test_metrics_in_manifest_match_team_reports(registry: ModelRegistry) -> None:
    linear = registry.get_info("linear-v1").metrics
    assert linear["val"]["qlike"] == pytest.approx(0.265956, abs=1e-6)
    assert linear["test"]["qlike"] == pytest.approx(0.369257, abs=1e-6)
    knn = registry.get_info("knn-v1").metrics
    assert knn["val"]["qlike"] == pytest.approx(0.275814, abs=1e-6)
    assert knn["test"]["qlike"] == pytest.approx(0.407663, abs=1e-6)


@pytest.mark.parametrize("model_id", ["linear-v1", "knn-v1"])
def test_predict_matches_pipeline_and_notebook(
    registry: ModelRegistry, examples: list[dict[str, Any]], model_id: str
) -> None:
    assert len(examples) >= 5
    for example in examples:
        features = ForecastFeatures.from_mapping(example["features"])
        result = registry.predict(model_id, features)
        expected = example["expected"][model_id]
        assert abs(result.log_rms - expected["pipeline_log_rms"]) < TOLERANCE
        assert expected["notebook_log_rms"] is not None
        assert abs(result.log_rms - expected["notebook_log_rms"]) < TOLERANCE
        assert result.daily_rms == pytest.approx(math.exp(result.log_rms), rel=1e-15)
        assert 0.0 < result.daily_rms < 1.0
        assert result.model_id == model_id
        assert result.model_version == registry.get_info(model_id).model_version


def test_linear_model_matches_manual_notebook_formula(
    registry: ModelRegistry, examples: list[dict[str, Any]]
) -> None:
    """Линейный прогноз пересчитан руками по формулам ноутбука ML_linear."""
    pipeline = registry._get("linear-v1").pipeline
    scaler, model = pipeline.named_steps["scale"], pipeline.named_steps["model"]
    for example in examples:
        f = example["features"]
        raw = np.array(
            [
                f["ret_1d"],
                f["ret_5d"],
                f["ret_21d"],
                f["drawdown_21d"],
                math.log(f["vol_5d"]),
                math.log(f["vol_21d"]),
                math.log(f["vol_63d"]),
                math.log(f["range_vol_21d"]),
                f["imoex_ret_1d"],
                math.log(f["imoex_vol_21d"]),
            ]
        )
        manual = float(
            model.intercept_ + ((raw - scaler.mean_) / scaler.scale_) @ model.coef_
        )
        got = registry.predict("linear-v1", ForecastFeatures.from_mapping(f)).log_rms
        assert abs(got - manual) < TOLERANCE


def test_feature_order_is_fixed_by_field_names(
    registry: ModelRegistry, examples: list[dict[str, Any]]
) -> None:
    raw = examples[0]["features"]
    shuffled = dict(reversed(list(raw.items())))
    swapped = {**raw, "vol_5d": raw["vol_63d"], "vol_63d": raw["vol_5d"]}
    for model_id in ("linear-v1", "knn-v1"):
        base = registry.predict(model_id, ForecastFeatures.from_mapping(raw)).log_rms
        same = registry.predict(
            model_id, ForecastFeatures.from_mapping(shuffled)
        ).log_rms
        other = registry.predict(
            model_id, ForecastFeatures.from_mapping(swapped)
        ).log_rms
        assert base == same
        assert (
            abs(base - other) > 1e-3
        )  # порядок признаков действительно имеет значение


def test_unknown_model_gives_application_error(registry: ModelRegistry) -> None:
    features = ForecastFeatures.from_mapping(
        json.loads((ROOT / "examples" / "forecast_examples.json").read_text())[
            "examples"
        ][0]["features"]
    )
    with pytest.raises(UnknownModelError) as info:
        registry.predict("ewma-v9", features)
    assert info.value.code == "unknown_model"
    assert "linear-v1" in str(info.value)
    with pytest.raises(UnknownModelError):
        registry.get_info("nope")


def test_missing_and_bad_values_are_errors(
    registry: ModelRegistry, examples: list[dict[str, Any]]
) -> None:
    raw = examples[0]["features"]
    for model_id in ("linear-v1", "knn-v1"):
        with pytest.raises(InvalidFeaturesError, match="vol_63d"):
            registry.predict(
                model_id, ForecastFeatures.from_mapping({**raw, "vol_63d": None})
            )
        with pytest.raises(InvalidFeaturesError, match="ret_1d"):
            registry.predict(
                model_id, ForecastFeatures.from_mapping({**raw, "ret_1d": math.nan})
            )
        with pytest.raises(InvalidFeaturesError, match="vol_5d"):
            registry.predict(
                model_id, ForecastFeatures.from_mapping({**raw, "vol_5d": 0.0})
            )
    with pytest.raises(InvalidFeaturesError):
        registry.predict("linear-v1", raw)  # type: ignore[arg-type]


def test_out_of_training_period_helper(registry: ModelRegistry) -> None:
    info = registry.get_info("linear-v1")
    assert info.training_last_as_of == date(2023, 11, 30)
    assert not info.is_out_of_training_period(date(2023, 11, 30))
    assert info.is_out_of_training_period(date(2023, 12, 1))


def test_no_training_is_needed_after_loading(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*args: object, **kwargs: object) -> None:
        raise AssertionError("fit вызван при загрузке или прогнозе")

    monkeypatch.setattr(LinearRegression, "fit", boom)
    monkeypatch.setattr(KNeighborsRegressor, "fit", boom)
    fresh = load_models()
    raw = json.loads((ROOT / "examples" / "forecast_examples.json").read_text())[
        "examples"
    ][0]
    for model_id in ("linear-v1", "knn-v1"):
        fresh.predict(model_id, ForecastFeatures.from_mapping(raw["features"]))


def test_module_level_predict_uses_default_registry(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MOEX_ARTIFACTS_DIR", str(ROOT / "artifacts"))
    forecasting.default_registry.cache_clear()
    raw = json.loads((ROOT / "examples" / "forecast_examples.json").read_text())[
        "examples"
    ][0]
    result = forecasting.predict(
        "linear-v1", ForecastFeatures.from_mapping(raw["features"])
    )
    expected = raw["expected"]["linear-v1"]["pipeline_log_rms"]
    assert abs(result.log_rms - expected) < TOLERANCE
    forecasting.default_registry.cache_clear()


# ---- повреждение артефактов -------------------------------------------------


@pytest.fixture
def artifacts_copy(tmp_path: Path) -> Path:
    target = tmp_path / "artifacts"
    (target / "models").mkdir(parents=True)
    shutil.copy(ROOT / "artifacts" / "manifest.json", target / "manifest.json")
    for name in ("linear-v1.joblib", "knn-v1.joblib"):
        shutil.copy(ROOT / "artifacts" / "models" / name, target / "models" / name)
    return target


def _edit_manifest(directory: Path, edit: Any) -> None:
    path = directory / "manifest.json"
    manifest = json.loads(path.read_text(encoding="utf-8"))
    edit(manifest)
    path.write_text(json.dumps(manifest), encoding="utf-8")


def test_copy_of_artifacts_loads(artifacts_copy: Path) -> None:
    assert len(load_models(artifacts_copy).list_models()) == 2


def test_changed_model_file_is_detected(artifacts_copy: Path) -> None:
    path = artifacts_copy / "models" / "linear-v1.joblib"
    path.write_bytes(path.read_bytes() + b"\x00")
    with pytest.raises(ModelLoadError, match="контрольная сумма"):
        load_models(artifacts_copy)


def test_missing_manifest_and_file(artifacts_copy: Path, tmp_path: Path) -> None:
    with pytest.raises(ModelLoadError, match="manifest.json"):
        load_models(tmp_path / "empty")
    (artifacts_copy / "models" / "knn-v1.joblib").unlink()
    with pytest.raises(ModelLoadError, match="нет файла"):
        load_models(artifacts_copy)


def test_schema_version_and_feature_order_are_checked(artifacts_copy: Path) -> None:
    _edit_manifest(artifacts_copy, lambda m: m.update(feature_schema_version="2"))
    with pytest.raises(ModelLoadError, match="схемы признаков"):
        load_models(artifacts_copy)
    _edit_manifest(artifacts_copy, lambda m: m.update(feature_schema_version="1"))
    _edit_manifest(artifacts_copy, lambda m: m["input_features"].reverse())
    with pytest.raises(ModelLoadError, match="Порядок признаков"):
        load_models(artifacts_copy)


def test_wrong_sklearn_version_is_reported(artifacts_copy: Path) -> None:
    _edit_manifest(
        artifacts_copy,
        lambda m: m["models"][0]["libraries"].update({"scikit-learn": "0.0.1"}),
    )
    with pytest.raises(ModelLoadError, match="scikit-learn"):
        load_models(artifacts_copy)


def test_wrong_smoke_example_is_reported(artifacts_copy: Path) -> None:
    _edit_manifest(
        artifacts_copy,
        lambda m: m["models"][0]["smoke_example"].update({"log_rms": -1.0}),
    )
    with pytest.raises(ModelLoadError, match="тестовый пример"):
        load_models(artifacts_copy)
