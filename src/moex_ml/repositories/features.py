"""Получение признаков и списка доступных акций из PostgreSQL."""

from datetime import date

# select формирует SQL-запросы.
# func позволяет использовать SQL-функции MIN, MAX и другие.
from sqlalchemy import func, select
from sqlalchemy.orm import Session

# Наша ORM-модель таблицы features
from moex_ml.db.models import Feature

# Класс признаков и список полей, разработанные Анной
from moex_ml.forecasting.schema import FEATURE_FIELDS, ForecastFeatures

# Форматы ответов, которые ожидает API Александра
from moex_ml.service.contracts import Asset, FeatureRow, ServiceError

# Текущая версия используемого датасета.
# Пока фиксируем версию согласно документации Анны.
DATASET_VERSION = "moex-prepped-v1"


def get_features(
    session: Session,
    secid: str,
    as_of: date,
) -> FeatureRow:
    """Получить признаки акции на указанную торговую дату."""

    # Формируем SQL-запрос для поиска конкретного наблюдения.
    # Несколько условий внутри where объединяются через AND.
    statement = select(Feature).where(
        Feature.secid == secid,
        Feature.trade_date == as_of,
        Feature.dataset_version == DATASET_VERSION,
    )

    # Выполняем запрос.
    # scalar_one_or_none() возвращает один ORM-объект или None.
    row = session.execute(statement).scalar_one_or_none()

    # Если акция или дата отсутствуют, передаём ошибку API.
    if row is None:
        raise ServiceError(
            404,
            "features_not_found",
            "Нет данных для указанной акции и даты",
        )

    # Собираем словарь из 12 признаков.
    # getattr получает значение атрибута объекта по его имени.
    values = {field: getattr(row, field) for field in FEATURE_FIELDS}

    # Преобразуем словарь в класс признаков Анны.
    # Пропуски сохраняются как None.
    features = ForecastFeatures.from_mapping(values)

    # Возвращаем результат в формате, который ожидает Александр.
    return FeatureRow(
        features=features,
        dataset_version=row.dataset_version,
        feature_schema_version=row.feature_schema_version,
    )


def get_assets(session: Session) -> list[Asset]:
    """Получить список акций и диапазоны доступных торговых дат."""

    # Группируем записи по тикеру и версии датасета.
    # Для каждой акции определяем первую и последнюю даты.
    statement = (
        select(
            Feature.secid,
            func.min(Feature.trade_date),
            func.max(Feature.trade_date),
            Feature.dataset_version,
        )
        .where(Feature.dataset_version == DATASET_VERSION)
        .group_by(
            Feature.secid,
            Feature.dataset_version,
        )
        .order_by(Feature.secid)
    )

    # Выполняем запрос и получаем все строки результата.
    rows = session.execute(statement).all()

    # Преобразуем каждую строку в объект Asset.
    return [
        Asset(
            secid=secid,
            first_as_of=first_date,
            last_as_of=last_date,
            dataset_version=version,
        )
        for secid, first_date, last_date, version in rows
    ]
