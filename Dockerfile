FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.1 /uv /bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src/ ./src/
COPY artifacts/ ./artifacts/
ENV MOEX_ARTIFACTS_DIR=/app/artifacts
COPY alembic.ini ./
COPY alembic/ ./alembic/
RUN uv sync --no-dev --frozen
RUN adduser -u 5678 --disabled-password --gecos "" appuser \
    && chown -R appuser /app
USER appuser
EXPOSE 8000
CMD ["uvicorn", "moex_ml.app:app", "--host", "0.0.0.0", "--port", "8000"]
