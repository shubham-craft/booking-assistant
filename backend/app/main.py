from fastapi import FastAPI

from app.api import accounts, errors

app = FastAPI(title="Booking assistant")
errors.install(app)          # one error shape: {"error": {"code", "message"}}
app.include_router(accounts.router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
