"""Uvicorn entry point."""

from moex_ml.service.api import create_app

app = create_app()
