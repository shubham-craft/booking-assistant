from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI

from app.api import accounts, bookings, chat, errors, salon
from app.config import settings
from app.db.session import SessionLocal
from app.jobs import cleanup


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    # Runs once when the server starts (before the yield) and once when it stops.
    stop = None
    if settings.cleanup_every_seconds > 0:
        stop = cleanup.start_in_background(settings.cleanup_every_seconds,
                                           lambda: cleanup.run_once(SessionLocal))
    try:
        yield
    finally:
        # Even if the app errors out. Setting stop doesn't interrupt a pass that
        # is running; it finishes. Only if the process exits first is that pass
        # cut off (a daemon thread), and then Postgres rolls it back.
        if stop is not None:
            stop.set()


app = FastAPI(title="Booking assistant", lifespan=lifespan)
errors.install(app)          # one error shape: {"error": {"code", "message"}}
app.include_router(accounts.router)
app.include_router(salon.router)
app.include_router(bookings.router)
app.include_router(chat.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
