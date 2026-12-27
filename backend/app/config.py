from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

# .env lives at the repo root; resolve it from this file so it's found
# whether you run from the repo root, backend/, or a test runner.
REPO_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=REPO_ROOT / ".env",
        extra="ignore",
    )

    database_url: str
    # Send the login cookie over HTTPS only. Browsers treat http://localhost as
    # secure too, so this stays on in development; turn it off only if you run
    # the app on a plain-http address that isn't localhost.
    cookie_secure: bool = True
    # How long a login lasts if the customer never logs out.
    session_days: int = 7
    # The chat assistant. Both come from .env; without them the chat endpoints
    # answer 503 and everything else still works (CI needs neither).
    gemini_api_key: str | None = None
    gemini_model: str | None = None       # e.g. the model scratch/chat_demo.py uses


# The values come from the environment and .env, which Pylance can't see, so it
# wrongly reports database_url as a missing argument.
settings = Settings()  # pyright: ignore[reportCallIssue]
