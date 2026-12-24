"""Настройка Alembic для управления миграциями PostgreSQL."""

# Настройка логирования
from logging.config import fileConfig

# Объект управления процессом миграций
from alembic import context

# Импортируем общий базовый класс ORM-моделей
from moex_ml.db.base import Base

# Импортируем модуль с моделями для их регистрации в Base.metadata
import moex_ml.db.models  # noqa: F401

# Используем уже настроенное подключение к PostgreSQL
from moex_ml.db.session import engine


# Получаем объект конфигурации Alembic.
# В нём содержатся настройки из alembic.ini.
config = context.config


# Настраиваем вывод информационных сообщений в терминал.
# Например, сообщений о создании и применении миграций.
if config.config_file_name is not None:
    fileConfig(config.config_file_name)


# Передаём Alembic описание всех наших таблиц.
# Используется при автоматической генерации миграций.
target_metadata = Base.metadata


def run_migrations_offline() -> None:
    """Генерирует SQL-команды без подключения к базе данных."""

    # Настраиваем Alembic для генерации SQL.
    context.configure(
        url=engine.url,  # Параметры подключения из нашего Engine
        target_metadata=target_metadata,  # Описание таблиц
        literal_binds=True,  # Подставляем значения прямо в SQL
        dialect_opts={"paramstyle": "named"},
    )

    # Формируем SQL-команды миграций в рамках транзакции.
    with context.begin_transaction():
        context.run_migrations()


def run_migrations_online() -> None:
    """Выполняет миграции с реальным подключением к PostgreSQL."""

    # Открываем соединение с базой через наш Engine.
    # После выхода из блока with соединение освобождается.
    with engine.connect() as connection:

        # Передаём Alembic подключение и структуру ORM-моделей.
        context.configure(
            connection=connection,
            target_metadata=target_metadata,
        )

        # Выполняем миграции в рамках транзакции.
        # При успешном завершении изменения подтверждаются.
        # При возникновении ошибки выполняется откат транзакции.
        with context.begin_transaction():
            context.run_migrations()


# Определяем режим запуска Alembic.
if context.is_offline_mode():
    # Только генерируем SQL-команды.
    run_migrations_offline()
else:
    # Работаем с реальной базой данных.
    run_migrations_online()