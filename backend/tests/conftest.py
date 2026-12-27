"""Shared test fixtures: a separate test database, wiped clean for every test.

Tests never touch your dev database. They use TEST_DATABASE_URL, which defaults
to a database called booking_test on the same local Postgres. It's created if
it doesn't exist, and its tables are rebuilt from the models at the start of
each test run.

Each test runs inside a transaction that is rolled back at the end, so nothing
a test inserts is ever saved, and tests can't see each other's data.
"""

import os

import pytest
from sqlalchemy import create_engine, make_url, text
from sqlalchemy.orm import Session

from app.db.base import Base
import app.db.models  # noqa: F401  (registers every table on Base.metadata)

TEST_DATABASE_URL = os.environ.get(
    "TEST_DATABASE_URL",
    "postgresql+psycopg://booking:booking@localhost:5432/booking_test",
)


def _ensure_database_exists(url_string: str) -> None:
    """Create the test database if it's missing, by connecting to the default one."""
    url = make_url(url_string)
    # The setup below drops every table, so only ever run it on a *_test database.
    if not url.database or not url.database.endswith("_test"):
        raise RuntimeError(f"Refusing to use {url.database!r}: the test database name must end in _test.")

    # CREATE DATABASE can't run inside a transaction, hence AUTOCOMMIT.
    admin = create_engine(url.set(database="postgres"), isolation_level="AUTOCOMMIT")
    with admin.connect() as conn:
        exists = conn.scalar(
            text("SELECT 1 FROM pg_database WHERE datname = :name"), {"name": url.database}
        )
        if not exists:
            conn.execute(text(f'CREATE DATABASE "{url.database}"'))
    admin.dispose()


@pytest.fixture(autouse=True, scope="session")
def no_background_jobs():
    """Tests never start the cleanup thread, whatever .env says. Every test
    client starts the app; with CLEANUP_EVERY_SECONDS=60 in .env, each would
    start a thread pointed at the DEV database, not booking_test. Only timing
    kept it from running before. The job's own tests call it directly."""
    from app.config import settings
    settings.cleanup_every_seconds = 0


@pytest.fixture(scope="session")
def engine():
    """One engine for the whole test run, with a freshly built schema."""
    _ensure_database_exists(TEST_DATABASE_URL)
    engine = create_engine(TEST_DATABASE_URL)
    with engine.begin() as conn:
        # create_all() builds the no_double_booking constraint, which needs this
        # extension; Alembic's migration installs it, create_all() doesn't.
        conn.execute(text("CREATE EXTENSION IF NOT EXISTS btree_gist"))
    Base.metadata.drop_all(engine)
    Base.metadata.create_all(engine)
    yield engine
    engine.dispose()


@pytest.fixture
def db(engine):
    """A session whose work is rolled back after each test."""
    connection = engine.connect()
    outer = connection.begin()
    # create_savepoint: if the code under test commits, it only commits a
    # savepoint inside our outer transaction, which we still roll back.
    session = Session(bind=connection, join_transaction_mode="create_savepoint")
    yield session
    session.close()
    outer.rollback()
    connection.close()
