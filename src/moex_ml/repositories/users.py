"""Работа с пользователями и авторизация через PostgreSQL."""

import secrets

from sqlalchemy import select
from sqlalchemy.orm import Session

# Импортируем функции безопасности
from moex_ml.auth.security import (
    create_access_token,
    decode_access_token,
    hash_password,
    verify_password,
)

# ORM-модель пользователя из PostgreSQL
from moex_ml.db.models import User as UserDB

# Формат пользователя и ошибок, ожидаемый API Александра
from moex_ml.service.contracts import ServiceError, User

# Вспомогательный хеш для проверки пароля,
# когда пользователь не найден в базе.
# Уменьшает различие во времени ответа при авторизации.
DUMMY_HASH = hash_password(secrets.token_urlsafe(32))


def get_user_by_username(
    session: Session,
    username: str,
) -> UserDB | None:
    """Найти пользователя по логину."""

    # Формируем SELECT с фильтрацией по логину
    statement = select(UserDB).where(UserDB.username == username)

    # Возвращаем пользователя или None
    return session.execute(statement).scalar_one_or_none()


def create_user(
    session: Session,
    username: str,
    password: str,
    role: str = "user",
) -> UserDB:
    """Создать пользователя без автоматического commit."""

    # Проверяем допустимость роли
    if role not in ("user", "admin"):
        raise ValueError("Недопустимая роль пользователя")

    # Проверяем логин и пароль
    if not username.strip() or len(username) > 50:
        raise ValueError("Некорректный логин")

    if not password.strip():
        raise ValueError("Пароль не может быть пустым")

    # Создаём ORM-объект пользователя.
    # В PostgreSQL передаём только хеш пароля.
    user = UserDB(
        username=username,
        password_hash=hash_password(password),
        role=role,
        is_active=True,
    )

    # Добавляем пользователя в сессию
    session.add(user)

    # Выполняем INSERT и получаем идентификатор пользователя.
    # Подтверждение транзакции выполняет вызывающий код.
    session.flush()

    return user


def login(
    session: Session,
    username: str,
    password: str,
) -> str:
    """Проверить логин и пароль и выдать JWT-токен."""

    # Ищем пользователя в PostgreSQL
    user = get_user_by_username(session, username)

    # Используем вспомогательный хеш для отсутствующего пользователя
    stored_hash = user.password_hash if user else DUMMY_HASH

    # Проверяем введённый пароль
    password_valid = verify_password(password, stored_hash)

    # Проверяем существование, пароль и активность пользователя
    if user is None or not password_valid or not user.is_active:
        raise ServiceError(
            401,
            "unauthorized",
            "Неверный логин или пароль",
        )

    # После успешной проверки выдаём JWT
    return create_access_token(user.id)


def current_user(
    session: Session,
    token: str,
) -> User:
    """Получить активного пользователя по JWT-токену."""

    # Проверяем подпись и срок действия токена
    user_id = decode_access_token(token)

    # session.get() ищет запись по первичному ключу
    user = session.get(UserDB, user_id)

    # Проверяем, что пользователь существует и не заблокирован
    if user is None or not user.is_active:
        raise ServiceError(
            401,
            "unauthorized",
            "Пользователь недоступен",
        )

    # Явно сопоставляем строковое значение из БД
    # с допустимыми ролями из контракта API.
    if user.role == "admin":
        return User(id=user.id, role="admin")

    if user.role == "user":
        return User(id=user.id, role="user")

    # Защита от некорректного значения роли в БД
    raise ServiceError(
        403,
        "forbidden",
        "Недопустимая роль пользователя",
    )
