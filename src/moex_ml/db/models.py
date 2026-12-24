"""ORM-модели таблиц базы данных проекта."""

# Стандартные типы Python для работы с датами
from datetime import date, datetime

from sqlalchemy import (
    CheckConstraint,  # Ограничение допустимых значений
    Date,  # Дата без времени
    DateTime,  # Дата и время
    Double,  # Число с плавающей точкой двойной точности
    ForeignKey,  # Внешний ключ
    Index,  # Индекс для ускорения поиска
    String,  # Строка ограниченной длины
    Text,  # Текст без заданного ограничения длины
    UniqueConstraint,
    func,  # Вызов SQL-функций
    true,  # Логическое значение TRUE в SQL
)

# Специальный тип PostgreSQL для хранения JSON
from sqlalchemy.dialects.postgresql import JSONB

# Инструменты описания ORM-моделей
from sqlalchemy.orm import Mapped, mapped_column

# Наш общий родительский класс
from moex_ml.db.base import Base


class User(Base):
    """Пользователь приложения MOEX Risk Service."""

    # Название таблицы в PostgreSQL
    __tablename__ = "users"

    # Ограничиваем допустимые роли на уровне базы данных
    __table_args__ = (
        CheckConstraint(
            "role IN ('user', 'admin')",
            name="ck_users_role",
        ),
    )

    # Уникальный идентификатор пользователя.
    # Значение генерируется автоматически при добавлении записи.
    id: Mapped[int] = mapped_column(primary_key=True)

    # Логин пользователя длиной до 50 символов.
    # unique=True запрещает повторяющиеся логины.
    username: Mapped[str] = mapped_column(
        String(50),
        unique=True,
        nullable=False,
    )

    # Хеш пароля. Исходный пароль в БД не сохраняем.
    password_hash: Mapped[str] = mapped_column(
        Text,
        nullable=False,
    )

    # Роль пользователя. По умолчанию обычный пользователь.
    role: Mapped[str] = mapped_column(
        String(10),
        nullable=False,
        server_default="user",
    )

    # Признак активности учётной записи.
    # PostgreSQL по умолчанию устанавливает TRUE.
    is_active: Mapped[bool] = mapped_column(
        nullable=False,
        server_default=true(),
    )


class Prediction(Base):
    """История прогнозов волатильности пользователей."""

    # Название таблицы в PostgreSQL
    __tablename__ = "predictions"

    # Составной индекс для ускорения поиска истории пользователя
    # и сортировки прогнозов по времени создания и идентификатору.
    __table_args__ = (
        Index(
            "ix_predictions_user_created_id",
            "user_id",
            "created_at",
            "id",
        ),
    )

    # Уникальный идентификатор прогноза
    id: Mapped[int] = mapped_column(primary_key=True)

    # Внешний ключ, который ссылается на столбец id таблицы users
    user_id: Mapped[int] = mapped_column(
        ForeignKey("users.id"),
        nullable=False,
    )

    # Тикер акции, например SBER, GAZP или LKOH
    secid: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    # Историческая дата, на которую строится прогноз
    as_of: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    # Идентификатор использованной ML-модели
    model_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Версия использованной ML-модели
    model_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Версия датасета, из которого были получены признаки
    dataset_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Версия схемы признаков, использованной при прогнозировании.
    # Необходима для воспроизводимости результатов.
    feature_schema_version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    # Сохраняем значения признаков, использованных при прогнозировании.
    # Python-словарь будет храниться в PostgreSQL в формате JSONB.
    features: Mapped[dict[str, float]] = mapped_column(
        JSONB,
        nullable=False,
    )

    # Прогноз волатильности в логарифмической шкале
    log_rms: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    # Прогноз дневной волатильности в исходной шкале
    # daily_rms = exp(log_rms)
    daily_rms: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    # Момент создания записи с поддержкой часового пояса.
    # PostgreSQL автоматически установит время начала транзакции.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )

    # Показывает, находится ли дата прогноза
    # за пределами периода обучения модели
    out_of_training_period: Mapped[bool] = mapped_column(
        nullable=False,
    )


class Event(Base):
    """События HTTP-запросов для расчёта статистики сервиса."""

    # Название таблицы в PostgreSQL
    __tablename__ = "events"

    # Индекс для поиска запросов по маршруту, методу
    # и временному диапазону при расчёте статистики.
    __table_args__ = (
        Index(
            "ix_events_route_method_created",
            "route",
            "method",
            "created_at",
        ),
    )

    # Уникальный идентификатор записи в таблице
    id: Mapped[int] = mapped_column(primary_key=True)

    # Идентификатор HTTP-запроса.
    # Позволяет сопоставить событие с логами приложения.
    request_id: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Шаблон маршрута, например /forward
    route: Mapped[str] = mapped_column(
        String(255),
        nullable=False,
    )

    # HTTP-метод запроса: GET, POST, DELETE и другие
    method: Mapped[str] = mapped_column(
        String(10),
        nullable=False,
    )

    # HTTP-код ответа сервера.
    # SQLAlchemy определит тип INTEGER по аннотации int.
    status_code: Mapped[int] = mapped_column(
        nullable=False,
    )

    # Продолжительность обработки запроса в миллисекундах
    duration_ms: Mapped[float] = mapped_column(
        Double,
        nullable=False,
    )

    # Время регистрации события.
    # PostgreSQL автоматически установит время начала транзакции.
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False,
    )


class Feature(Base):
    """Исторические признаки для прогнозирования волатильности."""

    # Название таблицы в PostgreSQL
    __tablename__ = "features"

    # Запрещаем дублирование наблюдений для одной акции,
    # одной даты и одной версии датасета.
    __table_args__ = (
        UniqueConstraint(
            "secid",
            "trade_date",
            "dataset_version",
            name="uq_features_secid_date_version",
        ),
    )

    # Внутренний уникальный идентификатор записи
    id: Mapped[int] = mapped_column(primary_key=True)

    # Тикер акции, например SBER
    secid: Mapped[str] = mapped_column(
        String(32),
        nullable=False,
    )

    # Торговая дата, на которую рассчитаны признаки.
    # Соответствует параметру as_of в API.
    trade_date: Mapped[date] = mapped_column(
        Date,
        nullable=False,
    )

    # Версия исходного датасета
    dataset_version: Mapped[str] = mapped_column(
        String(100),
        nullable=False,
    )

    # Версия структуры признаков
    feature_schema_version: Mapped[str] = mapped_column(
        String(50),
        nullable=False,
    )

    # Логарифмические доходности акции
    ret_1d: Mapped[float | None] = mapped_column(Double)
    ret_5d: Mapped[float | None] = mapped_column(Double)
    ret_21d: Mapped[float | None] = mapped_column(Double)

    # Историческая RMS-волатильность акции
    vol_5d: Mapped[float | None] = mapped_column(Double)
    vol_21d: Mapped[float | None] = mapped_column(Double)
    vol_63d: Mapped[float | None] = mapped_column(Double)

    # Волатильность Паркинсона на основе дневных high и low
    range_vol_21d: Mapped[float | None] = mapped_column(Double)

    # Просадка относительно максимальной цены за 21 день
    drawdown_21d: Mapped[float | None] = mapped_column(Double)

    # Средний дневной торговый оборот в рублях
    turnover_21d: Mapped[float | None] = mapped_column(Double)

    # Отношение среднего оборота за 5 дней
    # к среднему обороту за 63 дня
    turnover_ratio_5_63: Mapped[float | None] = mapped_column(Double)

    # Дневная логарифмическая доходность индекса IMOEX
    imoex_ret_1d: Mapped[float | None] = mapped_column(Double)

    # Волатильность индекса IMOEX за 21 день
    imoex_vol_21d: Mapped[float | None] = mapped_column(Double)
