"""ASGI entry point used by ``uvicorn app:app``."""

from vadetector.web import create_app

app = create_app()
