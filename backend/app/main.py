from fastapi import FastAPI

from app.api import accounts, bookings, chat, errors, salon

app = FastAPI(title="Booking assistant")
errors.install(app)          # one error shape: {"error": {"code", "message"}}
app.include_router(accounts.router)
app.include_router(salon.router)
app.include_router(bookings.router)
app.include_router(chat.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
