"""FastAPI application factory."""

from __future__ import annotations

from contextlib import asynccontextmanager
from collections.abc import AsyncIterator
from html import escape
from pathlib import Path

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from fastapi.staticfiles import StaticFiles

from config.settings import Settings, get_settings
from src.api.routes import router
from src.db import init_db
from src.utils.logging import configure_logging, get_logger

log = get_logger(__name__)

_STATIC_DIR = Path(__file__).with_name("static")


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or get_settings()
    configure_logging(settings.log_level, settings.log_json)

    @asynccontextmanager
    async def lifespan(_: FastAPI) -> AsyncIterator[None]:
        settings.ensure_directories()
        init_db(settings)
        log.info(
            "api.startup",
            environment=settings.environment,
            device=settings.device,
            data_dir=str(settings.data_dir),
        )
        yield
        log.info("api.shutdown")

    app = FastAPI(
        title="Multilingual Audio Intelligence",
        description=(
            "On-premise Urdu/English/Hinglish meeting pipeline: denoise, diarize, "
            "selective separation, per-speaker ASR, Roman Urdu transcript and minutes."
        ),
        version="0.1.0",
        lifespan=lifespan,
    )
    app.include_router(router)

    @app.get("/healthz", tags=["ops"])
    def healthz() -> dict[str, str]:
        return {
            "status": "ok",
            "environment": settings.environment,
            "device": settings.device,
        }

    # The upload dashboard. Mounted last so /api/v1 and /healthz win the match.
    if _STATIC_DIR.is_dir():

        @app.get("/", include_in_schema=False)
        def dashboard() -> HTMLResponse:
            """Serve the dashboard and inject the optional test-stack banner."""
            html = (_STATIC_DIR / "index.html").read_text(encoding="utf-8")
            banner = settings.ui_banner.strip()
            if banner:
                badge = (
                    '<div class="test-banner" role="status">'
                    f"[TEST] {escape(banner)}</div>"
                )
                html = html.replace("<!-- UI_BANNER -->", badge)
            return HTMLResponse(html)

        app.mount("/", StaticFiles(directory=_STATIC_DIR, html=True), name="dashboard")

    return app


app = create_app()
