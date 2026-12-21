import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles

from app.config import BASE_DIR
from app.db.database import init_db
from app.routers import (
    analytics,
    analyze,
    environment,
    health,
    records,
    speed,
    streams,
    videos,
)
from app.schemas.common import ApiInfo
from app.services.stream_manager import stream_manager


def _ignore_connection_reset(
    loop: asyncio.AbstractEventLoop, context: dict[str, object]
) -> None:
    """Silence Windows ProactorEventLoop noise from client-aborted connections.

    Browsers abort in-flight range requests when a video is seeked, closed or
    replaced, which surfaces as ConnectionResetError inside asyncio's
    _call_connection_lost callback. Every other unhandled error is still
    forwarded to the default loop exception handler.
    """
    exc = context.get("exception")
    if isinstance(exc, ConnectionResetError):
        return
    loop.default_exception_handler(context)


@asynccontextmanager
async def lifespan(_: FastAPI):
    loop = asyncio.get_running_loop()
    previous_handler = loop.get_exception_handler()
    loop.set_exception_handler(_ignore_connection_reset)
    init_db()
    try:
        yield
    finally:
        stream_manager.stop_all()
        if previous_handler is None:
            loop.set_exception_handler(None)
        else:
            loop.set_exception_handler(previous_handler)


app = FastAPI(
    title="Supervision Video API",
    description="Upload videos for detection and tracking powered by supervision.",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://127.0.0.1:5175",
        "http://localhost:5175",
        "http://127.0.0.1:8005",
        "http://localhost:8005",
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(health.router)
app.include_router(videos.router)
app.include_router(speed.router)
app.include_router(analyze.router)
app.include_router(records.router)
app.include_router(analytics.router)
app.include_router(streams.router)
app.include_router(environment.router)


@app.get("/api/info", response_model=ApiInfo)
def api_info() -> ApiInfo:
    """Return API metadata and documentation links."""
    return ApiInfo(
        message="Supervision Video API",
        docs="/docs",
        health="/health",
    )


WEBAPP_DIST = BASE_DIR / "webapp" / "dist"
if WEBAPP_DIST.is_dir():
    app.mount(
        "/",
        StaticFiles(directory=str(WEBAPP_DIST), html=True),
        name="frontend",
    )
