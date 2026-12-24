"""Сохранение, получение и удаление прогнозов пользователей."""

from dataclasses import asdict

# Инструменты формирования SQL-запросов
from sqlalchemy import delete, func, select
from sqlalchemy.orm import Session

# ORM-модель таблицы predictions.
# Используем другое имя, чтобы избежать конфликта
# с классом Prediction из API Александра.
from moex_ml.db.models import Prediction as PredictionDB

# Типы входных и выходных данных API
from moex_ml.service.contracts import (
    FeatureRow,
    History,
    HistoryQuery,
    Prediction,
    PredictionInput,
    ServiceError,
    User,
)


def _to_prediction(row: PredictionDB) -> Prediction:
    """Преобразовать запись из PostgreSQL в формат ответа API."""

    return Prediction(
        prediction_id=row.id,
        secid=row.secid,
        as_of=row.as_of,
        model_id=row.model_id,
        model_version=row.model_version,
        dataset_version=row.dataset_version,
        feature_schema_version=row.feature_schema_version,
        log_rms=row.log_rms,
        daily_rms=row.daily_rms,
        created_at=row.created_at,
        out_of_training_period=row.out_of_training_period,
    )


def save_prediction(
    session: Session,
    user: User,
    prediction: PredictionInput,
    row: FeatureRow,
    model_version: str,
    log_rms: float,
    daily_rms: float,
    out_of_training_period: bool,
) -> Prediction:
    """Сохранить прогноз пользователя в PostgreSQL."""

    # Создаём ORM-объект, соответствующий будущей строке таблицы.
    new_prediction = PredictionDB(
        user_id=user.id,
        secid=prediction.secid,
        as_of=prediction.as_of,
        model_id=prediction.model_id,
        model_version=model_version,
        dataset_version=row.dataset_version,
        feature_schema_version=row.feature_schema_version,
        # Преобразуем dataclass Анны в словарь
        # для сохранения снимка признаков в JSONB.
        features=asdict(row.features),
        log_rms=log_rms,
        daily_rms=daily_rms,
        out_of_training_period=out_of_training_period,
    )

    try:
        # Добавляем объект в текущую сессию.
        session.add(new_prediction)

        # Отправляем INSERT в PostgreSQL без завершения транзакции.
        # Получаем автоматически сформированные id и created_at.
        session.flush()

        # Подготавливаем и проверяем формат ответа.
        result = _to_prediction(new_prediction)

        # Подтверждаем сохранение записи в БД.
        session.commit()

        # Возвращаем результат только после успешного commit.
        return result

    except Exception:
        # При ошибке отменяем незавершённые изменения.
        session.rollback()

        # Передаём ошибку выше для дальнейшей обработки.
        raise


def get_history(
    session: Session,
    user: User,
    query: HistoryQuery,
) -> History:
    """Получить историю прогнозов текущего пользователя."""

    # Обязательный фильтр по идентификатору пользователя.
    # Пользователь может просматривать только свои прогнозы.
    filters = [
        PredictionDB.user_id == user.id,
    ]

    # Добавляем фильтр по акции, если она указана.
    if query.secid is not None:
        filters.append(PredictionDB.secid == query.secid)

    # Добавляем фильтр по модели.
    if query.model_id is not None:
        filters.append(PredictionDB.model_id == query.model_id)

    # Фильтруем по начальной дате прогноза включительно.
    if query.date_from is not None:
        filters.append(PredictionDB.as_of >= query.date_from)

    # Фильтруем по конечной дате прогноза включительно.
    if query.date_to is not None:
        filters.append(PredictionDB.as_of <= query.date_to)

    # Подсчитываем общее количество подходящих записей
    # до применения ограничения на количество строк.
    count_statement = select(func.count()).select_from(PredictionDB).where(*filters)

    # scalar_one() извлекает единственное значение COUNT(*).
    total = session.execute(count_statement).scalar_one()

    # Формируем запрос на получение истории.
    statement = (
        select(PredictionDB)
        .where(*filters)
        # Сначала выводим самые новые прогнозы.
        # Дополнительная сортировка по id обеспечивает
        # стабильный порядок при совпадении времени.
        .order_by(
            PredictionDB.created_at.desc(),
            PredictionDB.id.desc(),
        )
        # Количество возвращаемых записей.
        .limit(query.limit)
        # Количество пропускаемых записей.
        .offset(query.offset)
    )

    # Получаем список ORM-объектов.
    rows = session.execute(statement).scalars().all()

    # Преобразуем записи в формат ответа API.
    return History(
        items=[_to_prediction(row) for row in rows],
        total=total,
        limit=query.limit,
        offset=query.offset,
    )


def delete_history(
    session: Session,
    user: User,
    all_users: bool = False,
) -> int:
    """Удалить собственную историю или всю историю для администратора."""

    # Повторно проверяем права на уровне работы с БД.
    if all_users and user.role != "admin":
        raise ServiceError(
            403,
            "forbidden",
            "Удалять историю всех пользователей может только администратор",
        )

    # Формируем SQL-команду DELETE.
    statement = delete(PredictionDB)

    # По умолчанию удаляем только прогнозы текущего пользователя.
    if not all_users:
        statement = statement.where(PredictionDB.user_id == user.id)

    try:
        # RETURNING возвращает идентификаторы удалённых записей.
        deleted_ids = (
            session.execute(statement.returning(PredictionDB.id)).scalars().all()
        )

        # Подтверждаем удаление.
        session.commit()

        # Возвращаем количество удалённых прогнозов.
        return len(deleted_ids)

    except Exception:
        # Отменяем изменения при ошибке.
        session.rollback()
        raise
