# API: запуск и подключение БД

HTTP-слой FastAPI загружает ML-модели при старте, проверяет их по manifest и предоставляет все маршруты сервиса через основной объект `moex_ml.app:app`.

## Текущий статус интеграции

Слой БД, миграции Alembic, JWT-авторизация, загрузка признаков (`moex_ml.scripts.load_features`) и создание пользователей (`moex_ml.scripts.create_users`) подключены через адаптер `moex_ml.backend:create_backend` и сервисы `db` / `migrate` / `seed` в `compose.yaml`.

При локальном запуске **без** `MOEX_BACKEND_FACTORY` (например, без `--env-file .env`) `/health` возвращает **503**, публичные `/info`, `/models`, `/docs` работают, защищённые маршруты без JWT возвращают `401`, а с токеном без БД — `503`. В приложении нет обхода авторизации, in-memory базы или тестовых пользователей.

Основная инструкция запуска и описания единиц прогноза — [README](../README.md).

## Локальная проверка HTTP-части

Использовать закреплённый uv 0.9.1 (`uvx uv==0.9.1` при другой системной версии):

```bash
uv sync --frozen
uv run uvicorn moex_ml.app:app --host 127.0.0.1 --port 8000 --env-file .env
# http://127.0.0.1:8000/docs
uv run ruff check src/moex_ml tests
uv run mypy
uv run pytest
```

`Dockerfile` копирует `artifacts/`, `alembic.ini` и `alembic/`, задаёт `MOEX_ARTIFACTS_DIR=/app/artifacts/` и запускает сервис под непривилегированным пользователем `appuser`.

## Адаптер БД и авторизации

`src/moex_ml/service/contracts.py` задаёт типы и протокол `Backend` с методами `ready`, `login`, `current_user`, `features`, `save`, `history`, `delete`, `assets`, `record_event`, `stats`. Реализация находится в `src/moex_ml/backend.py` (`DatabaseBackend`). Зависимость `get_db_session` создаёт и закрывает SQLAlchemy Session на HTTP-запрос, а `get_backend` привязывает её к адаптеру. `save` возвращает результат после `commit`; ошибки откатываются. Вне HTTP-запроса адаптер может открывать отдельную сессию на операцию.

Подключение фабрики в окружении:

```bash
export MOEX_BACKEND_FACTORY='moex_ml.backend:create_backend'
```

Альтернатива для сборки приложения в Python (например, в тестах): `create_app(backend=backend)`.

- `login` проверяет хеш пароля (Argon2) и выдаёт JWT (HS256); `current_user` проверяет подпись, `exp`, активность и возвращает `User(id=int, role=user/admin)`.
- `features` получает точную акцию/дату, возвращает `FeatureRow` с `ForecastFeatures` и версиями. В CSV дата называется `trade_date`, во внешнем API — `as_of`. Отсутствие строки — `ServiceError(404, ...)`; `NULL` сохраняется как `None`, не `NaN`.
- `save` получает пользователя, запрос, строку признаков, результат модели и флаг периода; сохраняет снимок входов, `dataset_version` и `feature_schema_version` в `predictions` и возвращает `Prediction` с `prediction_id` и `created_at`.
- history всегда ограничивает user_id; применяет фильтры, стабильную сортировку и пагинацию, возвращает History.
- delete(user, all_users) повторно проверяет права в слое данных и возвращает количество удалённых строк.
- assets возвращает тикеры, диапазоны дат и версию снимка, без обещания наличия всех дат внутри диапазона.
- stats принимает timezone-aware границы (включительно), фильтрует только POST /forward, считает successes как 2xx, errors как остальные коды и percentile_cont. Пустая выборка: total/success/errors=0, success_rate и квантили=null.
- record_event фиксирует событие отдельной транзакцией. Его сбой логируется и не ломает уже сохранённый прогноз. Счётчики при таких сбоях могут быть неполными.
- Ожидаемые ошибки возвращаются через ServiceError(status, code, message). Сбой подключения к БД следует переводить в 503 после rollback, неверный JWT в 401, отсутствие прав в 403. Не включать секреты в message. Непредвиденная ошибка даёт безопасный 500.

Сессия БД и проверка JWT подключены через `Depends`. Middleware записывает события через отдельную сессию и транзакцию, чтобы сбой телеметрии не отменял сохранённый прогноз.

## Примеры запросов (с запущенным PostgreSQL и seed)

```bash
curl -X POST http://127.0.0.1:8000/auth/token \
  -d 'username=YOUR_USER' -d 'password=YOUR_PASSWORD'
# Подставить access_token из ответа:
curl -X POST http://127.0.0.1:8000/forward \
  -H 'Authorization: Bearer YOUR_TOKEN' -H 'Content-Type: application/json' \
  -d '{"secid":"SBER","as_of":"2025-06-16","model_id":"linear-v1"}'
curl http://127.0.0.1:8000/history -H 'Authorization: Bearer YOUR_TOKEN'
curl 'http://127.0.0.1:8000/history?confirm=true' -X DELETE \
  -H 'Authorization: Bearer YOUR_TOKEN'
```

API использует `date_from/date_to`; история — даты, статистика — timestamps с часовым поясом. `/stats` и `scope=all` требуют `admin`. `/stats` отражает время обработки до готового `Response`, включая запись прогноза, но исключая сетевую передачу и отдельную запись события. `/models` показывает метрики `val`/`test`; `out_of_training_period` не означает независимую оценку качества.

## Что проверено тестами

- `tests/test_app.py`: обе настоящие модели совпадают с эталонными прогнозами в пределах `1e-8`; проверены OpenAPI/OAuth2 form, валидация, ошибки, разграничение маршрутов, вызовы сохранения/истории/удаления и учёт ошибок телеметрии с тестовым адаптером `TestBackend`.
- `tests/test_load_features.py`: разбор `features_v1.csv.gz`, обработка пропусков и проверка контрольной суммы при загрузке признаков.
- Полный запуск контейнеров с PostgreSQL, миграциями Alembic, `seed` и проверкой `/health` автоматизирован в CI (`docker-check` в `.github/workflows/ci.yml`).

## Данные и интеграционные проверки

CSV использует `trade_date`, API — `as_of`. Загрузчик проверяет SHA-256, состав колонок, версии, уникальность ключей и число строк. Загрузка транзакционна и идемпотентна; неполная история сохраняется как NULL и даёт контролируемую ошибку 400 при прогнозировании.

Полная инициализация: `python -m moex_ml.scripts.seed`. Модели не обращаются к БД: типы границы находятся в `service/contracts.py`, прогнозирование — в `forecasting/`, ORM — в `db/`, запросы — в `repositories/`, авторизация — в `auth/`.

`tests/test_postgres_integration.py` проверяет миграции, повторную загрузку полного снимка, настоящий Argon2/JWT, обе модели, изоляцию истории, права, сохранность после повторного создания приложения, SQL-квантили и отказ БД. Нужна отдельная БД с суффиксом `_test`, поскольку тесты очищают таблицы. HTTP smoke `scripts/smoke_api.py` проверяет контейнеры и сохранение истории после перезапуска API в CI. Фактические результаты локальных проверок: [VERIFICATION.md](VERIFICATION.md).
