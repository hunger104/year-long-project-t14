"""Настройка подключения к PostgreSQL и создание сессий SQLAlchemy."""

import os  # Работа с переменными окружения

from dotenv import load_dotenv  # Загрузка переменных из файла .env
from sqlalchemy import URL, create_engine  # Создание URL и движка БД
from sqlalchemy.orm import sessionmaker  # Фабрика сессий


# Загружаем настройки из файла .env в переменные окружения.
# После этого они доступны через os.environ.
load_dotenv()


# Формируем адрес подключения к PostgreSQL.
# URL.create() собирает параметры подключения в единый объект.
database_url = URL.create(
    drivername="postgresql+psycopg",  # СУБД и драйвер подключения
    username=os.environ["POSTGRES_USER"],  # Пользователь БД
    password=os.environ["POSTGRES_PASSWORD"],  # Пароль пользователя
    host=os.environ["POSTGRES_HOST"],  # Адрес сервера БД
    port=int(os.environ["POSTGRES_PORT"]),  # Порт преобразуем в int
    database=os.environ["POSTGRES_DB"],  # Название базы данных
)


# Создаём Engine — объект управления подключениями к БД.
# Соединение устанавливается при первом обращении к базе.
engine = create_engine(
    database_url,
    pool_pre_ping=True,  # Проверяем соединение перед использованием
)


# Создаём фабрику сессий.
# Каждый вызов SessionLocal() создаёт новую независимую сессию.
SessionLocal = sessionmaker(
    bind=engine,  # Привязываем сессии к нашему Engine
    autoflush=False,  # Отключаем автоматический flush перед запросами
    expire_on_commit=False,  # Сохраняем загруженные атрибуты после commit
)