# Booking assistant

[![CI](https://github.com/shubham-craft/booking-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/shubham-craft/booking-assistant/actions/workflows/ci.yml)

A booking system for a small salon, with an LLM chat assistant that books appointments through tools. The customer chats ("Colour with Priya next Tuesday after 3"); the assistant searches real availability and places a short hold; the customer confirms with a button.

**Status: in progress.** The booking backend is built and tested. The LLM agent, the REST API and the React frontend are next.

## What's built

- **Availability search.** Turns each stylist's weekly hours into real time slots for the dates asked about, removes time off and live bookings, and lists every 15-minute start where the whole service fits. Handles time zones and daylight saving: working hours are stored as local clock times, everything else as UTC, and all arithmetic happens in UTC.
- **Holds.** A slot is held for 5 minutes while the customer confirms. One live hold per customer.
- **Confirm, cancel, release.** Each is a single conditional `UPDATE`, so repeating one is harmless. Cancelling has a 24-hour cutoff.
- **Idempotency keys.** A retried hold request (a lost response, a double-click, or the agent re-running the same tool call) gets the first answer back instead of a second hold or an error.

## How double booking is prevented

Two customers can ask for the same slot at the same moment. The defence is layered:

1. **Row locks.** A hold locks the customer's row, then the stylist's row (`SELECT ... FOR NO KEY UPDATE`), always in that order, so competing holds queue instead of racing and can't deadlock.
2. **A recheck under the lock.** Postgres's default Read Committed isolation gives each query a fresh view, so a request that waited sees the hold that beat it.
3. **Database rules as a backstop.** An exclusion constraint refuses overlapping live bookings for the same stylist, and a partial unique index allows one held booking per customer.

Race tests fire two requests at the same instant from separate connections. Each has been checked to fail when the lock it covers is removed.

## Tech stack

Python 3.13, FastAPI, SQLAlchemy 2, Alembic, PostgreSQL 17 (Docker), pytest, GitHub Actions.

## Running it locally

Needs Docker and Python 3.13.

```bash
docker compose up -d                      # Postgres 17
python3.13 -m venv .venv && source .venv/bin/activate
pip install -r backend/requirements.txt
echo 'DATABASE_URL=postgresql+psycopg://booking:booking@localhost:5432/booking' > .env

cd backend
alembic upgrade head                      # create the tables
python -m app.seed                        # sample salon: stylists, services, hours, bookings
python -m pytest                          # about 120 tests, against a separate booking_test database
fastapi dev app/main.py                   # API at http://127.0.0.1:8000 (health check only, for now)
```

All data is fake. The seed script refuses to run against anything but a local database.

## Tests and CI

Every push runs Postgres in CI, applies the migrations to an empty database, checks the models match them (`alembic check`), and runs the full test suite. The database tests run against a real Postgres, each inside a transaction that's rolled back afterwards.

## Project layout

```
backend/
  app/
    availability.py   availability search
    booking.py        place_hold, confirm_booking, cancel_booking, release_hold
    db/models.py      tables and database constraints
    seed.py           sample data for local development
  alembic/versions/   migrations
  tests/
docs/
  blueprint.md        the full design and decisions
  progress.md         a dated log of each session
```

## Next

- The LLM agent loop, with search and hold as its first tools, streaming replies over SSE
- REST API with login (session cookies), then a React frontend
- An MCP server exposing the same tools
- Moving a booking, and a cleanup job for expired holds and old keys

## How AI is used in building it

I use Claude to explain concepts and review designs, and Claude Code for boilerplate and code review. Core logic is written or reviewed by me line by line, and everything is checked by tests. A second AI reviewing the first's work has caught real bugs, including a time-zone error and a deadlock, each reproduced by a test before it was fixed.
