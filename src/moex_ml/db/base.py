"""Базовый класс для всех ORM-моделей проекта."""

# Импортируем базовый класс декларативного описания таблиц
from sqlalchemy.orm import DeclarativeBase


class Base(DeclarativeBase):
    """Общий родительский класс для всех таблиц нашей базы данных."""

    pass
