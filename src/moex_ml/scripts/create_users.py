"""Создание начальных пользователей приложения из окружения."""

import os

from dotenv import load_dotenv

from moex_ml.db.session import SessionLocal
from moex_ml.repositories.users import (
    create_user,
    get_user_by_username,
)


def main() -> None:
    """Создать администратора и обычного пользователя."""

    # Загружаем настройки из .env
    load_dotenv()

    # Формируем список начальных пользователей.
    # Каждый элемент содержит логин, пароль и роль.
    users = [
        (
            os.environ["APP_ADMIN_USERNAME"],
            os.environ["APP_ADMIN_PASSWORD"],
            "admin",
        ),
        (
            os.environ["APP_USER_USERNAME"],
            os.environ["APP_USER_PASSWORD"],
            "user",
        ),
    ]

    # Администратор и обычный пользователь
    # должны иметь разные логины.
    if users[0][0] == users[1][0]:
        raise ValueError("Логины пользователей должны различаться")

    # Создаём сессию и начинаем транзакцию.
    # При успехе begin() автоматически выполнит commit.
    # При исключении выполнит rollback.
    with SessionLocal.begin() as session:
        # Последовательно обрабатываем пользователей
        for username, password, role in users:
            # Проверяем, существует ли такой пользователь
            existing_user = get_user_by_username(
                session,
                username,
            )

            # Повторный запуск не должен создавать дубликаты
            if existing_user is not None:
                # Не допускаем случайного изменения роли
                if existing_user.role != role:
                    raise ValueError(f"Несовпадение роли пользователя {username}")

                print(f"Пользователь {username} уже существует")
                continue

            # Создаём нового пользователя
            create_user(
                session=session,
                username=username,
                password=password,
                role=role,
            )

            print(f"Добавлен пользователь {username}, роль: {role}")

    print("Транзакция успешно завершена")


# Выполняем main() только при непосредственном запуске модуля
if __name__ == "__main__":
    main()
