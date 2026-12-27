"""The cleanup job: tidy what time has made stale. Runs once a minute.

1. Holds whose 5 minutes ran out: 'held' -> 'expired'.
2. Login sessions past their expiry: deleted.
3. Idempotency keys older than 24 hours: deleted.
4. Rate limit windows older than a day: deleted.

None of this is needed for correctness. Every read already checks the time
itself (a 'held' row past its expiry is treated as expired by availability,
/me/bookings and confirm; an expired session is refused by its expires_at).
The job keeps the tables small and the statuses true for anyone reading them.

How it runs: in a background thread inside the app (start_in_background,
switched on by CLEANUP_EVERY_SECONDS), so there's no second service to deploy.
With several server processes each one starts a thread, so each run first
takes a Postgres advisory lock: one process cleans, the others skip that
minute. `python -m app.jobs.cleanup` runs it once by hand.
"""

import logging
import threading
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from sqlalchemy import CursorResult, Engine, Result, delete, func, select, update
from sqlalchemy.orm import Session

from app.db.models import Booking, IdempotencyKey, LoginSession, RateLimitCount
from app.ratelimit import KEEP_WINDOWS_FOR

logger = logging.getLogger(__name__)

KEEP_KEYS_FOR = timedelta(hours=24)   # a retry comes within seconds; a day is plenty
BATCH = 500                           # holds per run, so no run holds many row locks
# The job's advisory lock, in the two-number form (class, id). Postgres keeps
# two-number locks apart from one-number locks (the chat's conversation locks),
# so the two kinds can never collide.
JOB_LOCK = (0x6A6F6273, 1)            # class "jobs" in hex, id 1: the cleanup job


@dataclass
class Cleaned:
    holds_expired: int = 0
    sessions_deleted: int = 0
    keys_deleted: int = 0
    rate_windows_deleted: int = 0


def _changed(result: Result[Any]) -> int:
    """How many rows an UPDATE or DELETE changed. session.execute() is typed as
    returning a plain Result, which has no rowcount; for these statements it is
    really a CursorResult, which does. The cast tells Pylance so."""
    return cast(CursorResult[Any], result).rowcount


def clean(db: Session, now: datetime) -> Cleaned:
    """One pass over the four tables. Each step commits on its own."""
    done = Cleaned()

    # 1. Expired holds. FOR NO KEY UPDATE SKIP LOCKED: a hold or a confirm working on
    # a booking right now has it locked; this job steps around it instead of
    # waiting (or deadlocking, as booking.py warns), and gets it next minute.
    # If confirm commits first, the row is 'confirmed' and no longer matches.
    stale = (select(Booking.id)
             .where(Booking.status == "held", Booking.hold_expires_at <= now)
             .order_by(Booking.id).limit(BATCH)
             # NO KEY UPDATE, the project's rule (booking.py): it doesn't
             # block rows that only reference a booking by foreign key.
             .with_for_update(skip_locked=True, key_share=True))
    done.holds_expired = _changed(db.execute(
        update(Booking).where(Booking.id.in_(stale.scalar_subquery()))
        .values(status="expired")))
    db.commit()

    # 2. Sessions past their expiry. Nothing else locks session rows (they're
    # only read by token), so a plain delete is fine.
    done.sessions_deleted = _changed(db.execute(
        delete(LoginSession).where(LoginSession.expires_at <= now)))
    db.commit()

    # 3. Old idempotency keys. After a day a retry of that hold is no longer
    # recognised; it would be treated as a new hold, which is safe (the slot
    # check and the one-hold rule still apply). Chat message keys live on
    # their message rows and stay with the conversation.
    done.keys_deleted = _changed(db.execute(
        delete(IdempotencyKey).where(IdempotencyKey.created_at <= now - KEEP_KEYS_FOR)))
    db.commit()

    # 4. Old rate limit windows. Only the current window is ever read.
    done.rate_windows_deleted = _changed(db.execute(
        delete(RateLimitCount).where(RateLimitCount.window_start <= now - KEEP_WINDOWS_FOR)))
    db.commit()
    return done


def run_once(session_factory: Callable[[], Session], now: datetime | None = None) -> Cleaned | None:
    """Clean, unless another process is cleaning right now (then None).

    The lock is a try-lock on its own connection, the same pattern as the chat's
    conversation lock: held for the run, released when the run ends, and
    released by Postgres if the process dies mid-run."""
    now = now or datetime.now(timezone.utc)
    with session_factory() as db:
        bind = db.get_bind()
        engine: Engine = bind if isinstance(bind, Engine) else bind.engine
        with engine.connect() as lock_conn:
            got = lock_conn.execute(select(func.pg_try_advisory_lock(*JOB_LOCK))).scalar_one()
            lock_conn.commit()
            if not got:
                return None
            try:
                done = clean(db, now)
            finally:
                lock_conn.execute(select(func.pg_advisory_unlock(*JOB_LOCK)))
                lock_conn.commit()
    if any(vars(done).values()):
        logger.info("cleanup: %s", done)
    return done


def start_in_background(every_seconds: float, run: Callable[[], object]) -> threading.Event:
    """Call run() every few seconds in a daemon thread, until the returned
    event is set (at app shutdown). A failing run is logged and the next one
    still happens: one bad minute must not stop the job for good."""
    stop = threading.Event()

    def loop() -> None:
        while not stop.wait(every_seconds):     # wait first: the app starts up before the job
            try:
                run()
            except Exception:
                logger.exception("cleanup run failed; trying again next time")

    threading.Thread(target=loop, name="cleanup", daemon=True).start()
    return stop


if __name__ == "__main__":
    from app.db.session import SessionLocal
    logging.basicConfig(level=logging.INFO)
    print(run_once(SessionLocal) or "another process is cleaning right now")
