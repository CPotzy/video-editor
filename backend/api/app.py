"""FastAPI application factory and module-level app instance."""

from __future__ import annotations

import logging

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routes import health, jobs, preview

logger = logging.getLogger(__name__)


def create_app() -> FastAPI:
    """Build and configure the FastAPI application."""
    application = FastAPI(
        title="Reels Pipeline API",
        description="Upload long-form video, get short-form clips.",
    )

    # -- CORS (allow everything for local dev) --------------------------------
    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # -- Routers --------------------------------------------------------------
    application.include_router(health.router)
    application.include_router(jobs.router)
    application.include_router(preview.router)

    # -- Startup logging ------------------------------------------------------
    @application.on_event("startup")
    async def _log_startup() -> None:
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s  %(levelname)-8s  %(name)s  %(message)s",
        )
        logger.info("Reels Pipeline API starting up")

    return application


# Module-level instance so you can run:
#   uvicorn api.app:app --reload
app = create_app()
