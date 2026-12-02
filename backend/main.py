import asyncio
from contextlib import asynccontextmanager, suppress
import logging

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy.exc import SQLAlchemyError

from api.v1.router import api_router
from core.config import settings
import core.database as database
from services.mlops_automation import restore_artifacts_from_db, run_sync_and_train_background

logger = logging.getLogger(__name__)


async def _local_auto_sync_loop(interval_seconds: int) -> None:
    """Optional local-dev background timer (disabled when LOCAL_AUTO_SYNC_SECONDS <= 0)."""
    while True:
        await asyncio.sleep(interval_seconds)
        logger.info("Local auto-sync timer triggered (interval=%ds).", interval_seconds)
        await asyncio.to_thread(
            run_sync_and_train_background,
            trigger_source="cron",
            force_retrain=True,
            fetch_live=True,
        )


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Restore persisted ML artifacts on startup and optionally run a local dev sync timer."""
    session = None
    try:
        session = database.SessionLocal()
        restored = restore_artifacts_from_db(session)
        if restored:
            logger.info("Restored %d ML artifact(s) from database.", restored)
    except Exception as exc:
        logger.debug("Skipping startup artifact restore: %s", exc)
    finally:
        if session is not None:
            session.close()

    local_task = None
    if settings.LOCAL_AUTO_SYNC_SECONDS > 0:
        logger.warning(
            "LOCAL_AUTO_SYNC_SECONDS=%d enabled: running local auto-sync timer.",
            settings.LOCAL_AUTO_SYNC_SECONDS,
        )
        local_task = asyncio.create_task(_local_auto_sync_loop(settings.LOCAL_AUTO_SYNC_SECONDS))

    try:
        yield
    finally:
        if local_task is not None:
            local_task.cancel()
            with suppress(asyncio.CancelledError):
                await local_task


app = FastAPI(
    title="OptiWealth API",
    version="1.0.0",
    lifespan=lifespan,
)


app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:5173",
        "http://127.0.0.1:5173",
        "http://localhost:3000",
        "http://127.0.0.1:3000",
        "https://personal-portfolio-and-asset-optimi.vercel.app",
    ],
    allow_origin_regex=r"https://personal-portfolio-and-asset-optimi[a-zA-Z0-9-]*\.vercel\.app|https://[a-zA-Z0-9-]+\.onrender\.com",
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.exception_handler(SQLAlchemyError)
async def sqlalchemy_exception_handler(request: Request, exc: SQLAlchemyError):
    """Ensure DB/migration errors return JSON inside CORSMiddleware instead of masking as CORS failures."""
    logger.exception("Database error on %s %s", request.method, request.url.path)
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Database service error. Verify DATABASE_URL and ensure Alembic migrations are up to date."
        },
    )


app.include_router(
    api_router,
    prefix="/api/v1"
)


@app.get("/")
def root():
    return {
        "message": "OptiWealth Backend is running"
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy"
    }
