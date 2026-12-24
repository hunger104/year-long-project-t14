"""Регистрация HTTP-событий и расчёт статистики сервиса."""

from datetime import datetime

# SQL-функции и инструмент формирования SELECT
from sqlalchemy import func, select
from sqlalchemy.orm import Session

# ORM-модель таблицы событий
from moex_ml.db.models import Event as EventDB

# Форматы данных, подготовленные Александром
from moex_ml.service.contracts import Event, ServiceError, Stats


def record_event(
    session: Session,
    event: Event,
) -> None:
    """Сохранить информацию об обработанном HTTP-запросе."""

    # Создаём ORM-объект события
    new_event = EventDB(
        request_id=event.request_id,
        route=event.route,
        method=event.method,
        status_code=event.status_code,
        duration_ms=event.duration_ms,
        created_at=event.created_at,
    )

    try:
        # Добавляем событие в сессию
        session.add(new_event)

        # Подтверждаем запись в PostgreSQL
        session.commit()

    except Exception:
        # При ошибке отменяем транзакцию
        session.rollback()
        raise


def get_stats(
    session: Session,
    date_from: datetime | None = None,
    date_to: datetime | None = None,
) -> Stats:
    """Рассчитать статистику запросов POST /forward за период."""

    # Проверяем наличие часового пояса у переданных дат
    for value in (date_from, date_to):
        if value is not None and value.utcoffset() is None:
            raise ServiceError(
                422,
                "invalid_datetime",
                "Необходимо указать часовой пояс",
            )

    # Проверяем корректность временного диапазона
    if date_from is not None and date_to is not None and date_from > date_to:
        raise ServiceError(
            422,
            "invalid_period",
            "Начальная дата позже конечной",
        )

    # Учитываем только запросы прогнозирования
    filters = [
        EventDB.route == "/forward",
        EventDB.method == "POST",
    ]

    # Добавляем нижнюю границу периода включительно
    if date_from is not None:
        filters.append(EventDB.created_at >= date_from)

    # Добавляем верхнюю границу периода включительно
    if date_to is not None:
        filters.append(EventDB.created_at <= date_to)

    # Успешные HTTP-ответы имеют код от 200 до 299
    success_condition = EventDB.status_code.between(200, 299)

    # Формируем один SQL-запрос для расчёта всех показателей.
    # Вычисления выполняет PostgreSQL.
    statement = select(
        # Общее количество событий
        func.count(EventDB.id).label("total"),
        # Количество успешных запросов
        func.count(EventDB.id).filter(success_condition).label("success"),
        # Медианное время обработки
        func.percentile_cont(0.50).within_group(EventDB.duration_ms).label("p50_ms"),
        # 95-й перцентиль
        func.percentile_cont(0.95).within_group(EventDB.duration_ms).label("p95_ms"),
        # 99-й перцентиль
        func.percentile_cont(0.99).within_group(EventDB.duration_ms).label("p99_ms"),
    ).where(*filters)

    # Получаем единственную строку с результатами агрегации
    result = session.execute(statement).one()

    # Извлекаем количество запросов
    total = int(result.total)
    success = int(result.success)

    # Все ответы за пределами диапазона 2xx считаем ошибками
    errors = total - success

    # Защищаемся от деления на ноль.
    # При отсутствии запросов возвращаем None.
    success_rate = success / total if total > 0 else None

    # Возвращаем результат в согласованном формате API
    return Stats(
        date_from=date_from,
        date_to=date_to,
        total=total,
        success=success,
        errors=errors,
        success_rate=success_rate,
        p50_ms=result.p50_ms,
        p95_ms=result.p95_ms,
        p99_ms=result.p99_ms,
    )
