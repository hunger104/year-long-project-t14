# Проверки интеграции, 24.12.2026

Проверено локально в ветке `feature/checkpoint4-integration` после разрешения конфликтов с `main` (`a126b09`):

- Ruff: passed; строгий mypy: passed по всем 29 исходным модулям.
- После объединения с main (PR #21): полный pytest с временной PostgreSQL — 97 passed; включает 4 теста загрузчика Андрея и 4 интеграционных теста. Проверка соответствия uv.lock и pyproject.toml через uv 0.9.1 lock --check --offline — passed.
- Отдельная временная PostgreSQL 18: 4 интеграционных теста passed. Применение миграций, 85 374 строки, повторная загрузка без дублей, настоящий JWT, обе модели с эталонами, изоляция истории, запреты прав, expired/invalid JWT, disabled user, известные SQL-квантили, повреждение снимка и отказ БД.
- Отдельный Uvicorn-процесс с настоящей БД: HTTP smoke passed, повторный запуск процесса сохраняет историю, повторный seed идемпотентен.
- Docker Desktop 4.99.0, Engine/CLI 29.9.3, Compose v5.7.0, Apple silicon: hello-world passed.
- Полный `docker compose up --build -d --wait --wait-timeout 240`: passed с PostgreSQL 16, тремя Alembic-миграциями, полной загрузкой признаков и созданием пользователей.
- `scripts/smoke_api.py`: passed через HTTP к контейнеру; настоящий JWT, обе модели, запись/чтение истории, SQL-статистика, 401/403.
- Перезапуск контейнера API, затем smoke с MOEX_EXPECT_HISTORY=1: passed, предыдущая история сохранилась.
- `docker compose run --rm migrate alembic check`: No new upgrade operations detected.
- Локальный .env содержит сгенерированные секреты, права 0600; Git его игнорирует. Значения не публикуются.

Контейнеры БД и API оставлены работающими на http://127.0.0.1:8000/docs. Одноразовые migrate/seed завершились с кодом 0. Временная тестовая PostgreSQL остановлена.

Это локальные результаты. Удалённый CI новой ветки ещё не запускался; сам по себе этот файл не утверждает успех GitHub Actions. Публичный VPS-деплой и нагрузочный SLA не проверялись.
