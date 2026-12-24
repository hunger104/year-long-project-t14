"""Интерфейс взаимодействия FastAPI с PostgreSQL и авторизацией."""

from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime

from sqlalchemy import text
from sqlalchemy.exc import OperationalError, SQLAlchemyError
from sqlalchemy.orm import Session

# Фабрика сессий подключения к PostgreSQL
from moex_ml.db.session import SessionLocal

# Импортируем наши модули работы с базой данных
from moex_ml.repositories import events, features, predictions, users

# Импортируем согласованные с Александром типы данных
from moex_ml.service.contracts import (
    Asset,
    Backend,
    Event,
    FeatureRow,
    History,
    HistoryQuery,
    Prediction,
    PredictionInput,
    ServiceError,
    Stats,
    User,
)


@contextmanager
def db_session() -> Iterator[Session]:
    """Создать отдельную сессию для операции с БД."""

    try:
        # Создаём сессию и автоматически закрываем её
        # после завершения операции.
        with SessionLocal() as session:
            try:
                # Передаём сессию вызывающему методу
                yield session

            except Exception:
                # Отменяем незавершённую транзакцию при ошибке
                session.rollback()
                raise

    except OperationalError as error:
        # Преобразуем ошибку доступности PostgreSQL
        # в предусмотренную API ошибку 503.
        raise ServiceError(
            503,
            "database_unavailable",
            "База данных временно недоступна",
        ) from error


class DatabaseBackend:
    """Реализация интерфейса Backend для приложения MOEX Risk Service."""

    def __init__(self, session: Session | None = None) -> None:
        self.session = session

    def bind_session(self, session: Session) -> "DatabaseBackend":
        """Use the request-scoped session injected by FastAPI Depends."""
        return DatabaseBackend(session)

    @contextmanager
    def operation(self) -> Iterator[Session]:
        if self.session is None:
            with db_session() as session:
                yield session
        else:
            try:
                yield self.session
            except OperationalError as error:
                self.session.rollback()
                raise ServiceError(
                    503, "database_unavailable", "База данных временно недоступна"
                ) from error
            except Exception:
                self.session.rollback()
                raise

    def ready(self) -> bool:
        """Проверить подключение к БД и доступность основных таблиц."""

        try:
            with self.operation() as session:
                # Проверяем наличие таблиц и ожидаемых столбцов.
                # LIMIT 0 позволяет проверить структуру без чтения строк.
                session.execute(text("SELECT id FROM users LIMIT 0"))

                if (
                    session.execute(text("SELECT id FROM features LIMIT 1")).first()
                    is None
                ):
                    return False

                session.execute(
                    text("SELECT id, feature_schema_version FROM predictions LIMIT 0")
                )

                session.execute(text("SELECT id FROM events LIMIT 0"))

                return True

        except (ServiceError, SQLAlchemyError):
            return False

    def login(self, username: str, password: str) -> str:
        """Проверить логин и пароль и вернуть JWT."""

        with self.operation() as session:
            return users.login(
                session,
                username,
                password,
            )

    def current_user(self, token: str) -> User:
        """Получить активного пользователя по JWT."""

        with self.operation() as session:
            return users.current_user(
                session,
                token,
            )

    def features(
        self,
        secid: str,
        as_of: date,
    ) -> FeatureRow:
        """Получить признаки акции на указанную дату."""

        with self.operation() as session:
            return features.get_features(
                session,
                secid,
                as_of,
            )

    def assets(self) -> list[Asset]:
        """Получить список доступных акций и диапазонов дат."""

        with self.operation() as session:
            return features.get_assets(session)

    def save(
        self,
        user: User,
        prediction: PredictionInput,
        row: FeatureRow,
        model_version: str,
        log_rms: float,
        daily_rms: float,
        out_of_training_period: bool,
    ) -> Prediction:
        """Сохранить результат прогнозирования."""

        with self.operation() as session:
            return predictions.save_prediction(
                session=session,
                user=user,
                prediction=prediction,
                row=row,
                model_version=model_version,
                log_rms=log_rms,
                daily_rms=daily_rms,
                out_of_training_period=out_of_training_period,
            )

    def history(
        self,
        user: User,
        query: HistoryQuery,
    ) -> History:
        """Получить историю прогнозов текущего пользователя."""

        with self.operation() as session:
            return predictions.get_history(
                session,
                user,
                query,
            )

    def delete(
        self,
        user: User,
        all_users: bool,
    ) -> int:
        """Удалить историю с проверкой прав пользователя."""

        with self.operation() as session:
            return predictions.delete_history(
                session,
                user,
                all_users,
            )

    def record_event(self, event: Event) -> None:
        """Сохранить информацию об HTTP-запросе."""

        # Для события создаётся отдельная сессия.
        # Ошибка записи события не откатит сохранённый прогноз.
        with db_session() as session:
            events.record_event(session, event)

    def stats(
        self,
        date_from: datetime | None,
        date_to: datetime | None,
    ) -> Stats:
        """Получить статистику сервиса за указанный период."""

        # Права администратора проверяются в API Александра.
        with self.operation() as session:
            return events.get_stats(
                session,
                date_from,
                date_to,
            )


def create_backend() -> Backend:
    """Создать объект Backend для подключения к FastAPI."""

    return DatabaseBackend()
