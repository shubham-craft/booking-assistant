# Booking assistant

A booking system for a small business (a salon for now): a FastAPI and Postgres booking service, a React web app, an LLM chat assistant that books through tools, and an MCP server.

The full plan is in docs/blueprint.md. Read it before suggesting a design, and follow its decisions unless I say otherwise.

## How I want to work

I'm building this to learn, so I write the core code myself.

- Don't write code unless I ask for it. When I ask how to do something, explain the approach first.
- Code written with AI help is fine if I've reviewed every line before committing. Even for the core: availability, holds, the overlap check, confirm, cancel and move, the agent loop and the tool definitions. But ask me before writing any code. You can even give hints and review my code.
- You can write boilerplate when I ask: config, Docker, migrations, CI, test fixtures, page layout. Explain each new file in a few lines.
- When I'm stuck, give me a hint or the idea first, not the full answer.
- When you review my code, point out bugs, race conditions, missing tests and simpler ways, and say why.
- Keep changes small: one step at a time.
- Ask before installing packages, deleting files or changing the database.

## Project rules

- Python 3.13 in .venv, FastAPI, SQLAlchemy 2.0, Alembic, PostgreSQL 17 in Docker, pytest.
- Time ranges are half-open: [start, end).
- Time handling follows the rule below. Never use a fixed offset like -7.

## Time zones: local at the edges, aware in the middle, UTC on disk

Every time in the conversation is salon time (business.time_zone, an IANA name such as "America/Denver"). The user's own time zone is never used.

| Layer | Zone |
| --- | --- |
| User, React, LLM | Salon local, as text with no offset, e.g. "2026-12-07T15:00". Nobody here sees UTC. |
| Tool wrapper, on the way in | Parse with datetime.fromisoformat, then attach the zone: .replace(tzinfo=ZoneInfo(business.time_zone)). |
| Availability and booking logic | Timezone-aware datetimes only; reject naive ones. Arithmetic (+ duration, + step) happens in UTC. |
| Postgres | timestamptz columns, stored as UTC. working_hours is the exception: weekday + local clock times, no zone stored. |
| Tool wrapper, on the way out | Convert with .astimezone(ZoneInfo(business.time_zone)) and send local text. |

- The LLM turns words into dates ("next Monday after 3" -> "2026-12-07T15:00"). Python turns dates into moments. The LLM never does zone or DST maths.
- The system prompt gives today's date and time in salon time and the salon's time zone. It does not list services or opening hours: those come from tools (list_services, search_availability), so the prompt never goes stale, and hours differ per stylist anyway.
- A missing end time is filled in by the wrapper (midnight at the end of that local day), not by the LLM. The wrapper caps searches at 14 local days. search_availability has a looser 15-day safety limit (MAX_WINDOW) so a direct caller can't request a year; it allows for the DST hour and the midnight end.
- Weekday is 0 = Monday to 6 = Sunday (Python's date.weekday()).
- Money is integer cents, never floats.
- Identity always comes from the session, never from the request body or the model.
- The model never confirms or cancels a booking. There is no confirm tool and no cancel tool; only the customer's buttons call confirm and cancel.
- The model never supplies identity, business_id, db or idempotency keys. They come from the server, in ToolContext.
- Every model tool call goes through run_tool (app/agent/tools.py). The only other path into a tool's code is recover_tool, used by the crash repair when it gives up on a call instead of running it again.
- If a model tool call has no ID (Gemini's FunctionCall.id is optional), the loop generates a UUID and stores it with the call. The idempotency key (conversation_id + tool_call_id) never contains None; ToolContext refuses an empty or None conversation_id or tool_call_id as the backstop.
- Tool errors go back to the model as {"error": <code>, "message": <plain text>}, with no tracebacks, SQL or other internal details.
- Code that writes bookings locks the stylist's row (SELECT ... FOR NO KEY UPDATE, i.e. with_for_update(key_share=True)) before checking for overlaps. place_hold locks the customer's row the same way. Why not FOR UPDATE: NO KEY UPDATE still makes holds queue, but doesn't clash with the FOR KEY SHARE lock a foreign-key insert takes, which deadlocked two holds for one customer with different idempotency keys.
- Every POST that creates something takes an Idempotency-Key header. Exception: /auth/signup, /auth/login and POST /conversations (a retry makes a second empty conversation, which is never shown). The auth endpoints' keys would have no customer to belong to, and a retry is already safe: a repeated sign-up answers 409 email_taken and the person logs in; a repeated login only starts another session.
- Change the schema only through Alembic migrations.
- Secrets live in .env, which is never committed.

## Commands

- Start Postgres (from the repo root): `docker compose up -d`
- Run the API (from backend/): `fastapi dev app/main.py`
- Run the tests (from backend/): `python -m pytest`

## Progress log

At the end of each session, add a dated line to docs/progress.md: what changed, what's next, and any decision made. Don't rewrite earlier lines.
