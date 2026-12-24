# Интеграция API, моделей и БД

Основная инструкция запуска и текущий функциональный объём - [README](../README.md).

API загружает реальные модели через lifespan, а Backend подключается переменной `MOEX_BACKEND_FACTORY=moex_ml.backend:create_backend`. Docker Compose передаёт её сам. При незаданной фабрике /info и /models доступны, /health возвращает 503.

В `service/api.py` зависимость get_db_session создаёт и закрывает отдельную SQLAlchemy Session на запрос. get_backend привязывает её к DatabaseBackend; current_user проверяет JWT через Depends. Обычные операции используют эту сессию, ошибки откатываются. Запись прогноза завершается commit до ответа 201. Middleware пишет события через отдельную сессию, чтобы не отменять уже сохранённый результат.

Модели не обращаются к БД. Типы границы - `service/contracts.py`; загрузка и predict - `forecasting/`; ORM и SessionLocal - `db/`; запросы - `repositories/`; JWT - `auth/`.

CSV Анны использует trade_date, API - as_of. Snapshot содержит все исторические строки, включая строки с неполной историей. Будущие флаги и таргет отсутствуют; прогнозы по непригодным признакам возвращают 400. Проверки загрузчика: SHA-256, колонки, версии, уникальность и число строк. Он идемпотентен и транзакционен.

Команда загрузки: `python -m moex_ml.scripts.load_features`; полный seed: `python -m moex_ml.scripts.seed`. В контейнере: `docker compose run --rm seed python -m moex_ml.scripts.load_features`.

Тесты реальной БД описаны в README и `tests/test_postgres_integration.py`; ручной HTTP smoke - `scripts/smoke_api.py`. Тесты /auth/token используют настоящий Argon2/JWT в интеграционном режиме. Фальшивый Backend существует только в HTTP unit-тестах.
