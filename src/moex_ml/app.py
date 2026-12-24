"""Uvicorn entry point (demo_app kept for the team's existing Docker command)."""

from moex_ml.service.api import create_app

app = create_app()
demo_app = app
