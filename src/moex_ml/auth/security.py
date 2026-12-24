"""Хеширование паролей, создание и проверка JWT-токенов."""

import os
from datetime import UTC, datetime, timedelta

import jwt
from dotenv import load_dotenv
from pwdlib import PasswordHash

from moex_ml.service.contracts import ServiceError

# Загружаем переменные окружения из .env
load_dotenv()

# Получаем секретный ключ из окружения
JWT_SECRET = os.environ["JWT_SECRET"]

# Проверяем минимальную длину секретного ключа
if len(JWT_SECRET.encode("utf-8")) < 32:
    raise ValueError("JWT_SECRET должен содержать минимум 32 байта")

# Фиксированный алгоритм подписи JWT
JWT_ALGORITHM = "HS256"

# Время жизни токена согласно техническому заданию
TOKEN_EXPIRE_MINUTES = 30

# Создаём объект для хеширования и проверки паролей.
# Используем рекомендуемые настройки библиотеки pwdlib.
password_hasher = PasswordHash.recommended()


def hash_password(password: str) -> str:
    """Создать безопасный хеш пароля для сохранения в БД."""

    return password_hasher.hash(password)


def verify_password(password: str, password_hash: str) -> bool:
    """Проверить соответствие введённого пароля сохранённому хешу."""

    return password_hasher.verify(password, password_hash)


def create_access_token(user_id: int) -> str:
    """Создать JWT-токен пользователя со сроком действия 30 минут."""

    # Получаем текущее время в UTC
    now = datetime.now(UTC)

    # Рассчитываем время окончания действия токена
    expires_at = now + timedelta(minutes=TOKEN_EXPIRE_MINUTES)

    # Формируем полезную нагрузку токена
    payload = {
        "sub": str(user_id),  # Идентификатор пользователя
        "iat": now,  # Время выдачи токена
        "exp": expires_at,  # Время окончания действия
    }

    # Создаём и подписываем JWT секретным ключом
    return jwt.encode(
        payload,
        JWT_SECRET,
        algorithm=JWT_ALGORITHM,
    )


def decode_access_token(token: str) -> int:
    """Проверить JWT и вернуть идентификатор пользователя."""

    try:
        # Проверяем подпись, срок действия и обязательные поля.
        # Разрешаем только заранее установленный алгоритм.
        payload = jwt.decode(
            token,
            JWT_SECRET,
            algorithms=[JWT_ALGORITHM],
            options={"require": ["sub", "iat", "exp"]},
        )

        # Извлекаем идентификатор пользователя
        user_id = int(payload["sub"])

        # Проверяем корректность идентификатора
        if not 1 <= user_id <= 2_147_483_647:
            raise ValueError("Некорректный идентификатор")

        return user_id

    except (jwt.InvalidTokenError, ValueError, TypeError) as error:
        # Возвращаем единую ошибку для недействительных токенов
        raise ServiceError(
            401,
            "unauthorized",
            "Недействительный или просроченный токен",
        ) from error
