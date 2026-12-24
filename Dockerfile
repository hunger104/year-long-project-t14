# For more information, please refer to https://aka.ms/vscode-docker-python
FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.9.1 /uv /bin/uv
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH"

# Keeps Python from generating .pyc files in the container
ENV PYTHONDONTWRITEBYTECODE=1

# Turns off buffering for easier container logging
ENV PYTHONUNBUFFERED=1

# Install pip requirements
COPY pyproject.toml uv.lock ./
RUN uv sync --frozen --no-dev --no-install-project

COPY src/ ./src/

RUN uv sync --no-dev --frozen

COPY artifacts/ ./artifacts/
ENV MOEX_ARTIFACTS_DIR=/app/artifacts/
COPY alembic.ini ./
COPY alembic/ ./alembic/
# Creates a non-root user with an explicit UID and adds permission to access the /app folder
# For more info, please refer to https://aka.ms/vscode-docker-python-configure-containers
RUN adduser -u 5678 --disabled-password --gecos "" appuser && chown -R appuser /app
USER appuser


EXPOSE 8000

# During debugging, this entry point will be overridden. For more information, please refer to https://aka.ms/vscode-docker-python-debug
CMD ["uvicorn", "moex_ml.app:demo_app", "--host","0.0.0.0","--port","8000"]
