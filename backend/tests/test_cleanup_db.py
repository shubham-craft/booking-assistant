"""The cleanup job (app/jobs/cleanup.py).

Most tests use the rolled-back `db` and the read API's salon. The tests about
locks need committed rows that a second connection can see, so they use the
booking tests' committed_salon (deleted afterwards).
"""

import threading
from datetime import datetime, timedelta

from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app.db.models import Booking, IdempotencyKey, LoginSession, RateLimitCount
from app.jobs import cleanup
from app.jobs.cleanup import JOB_LOCK, clean, run_once, start_in_background
from app.ratelimit import Limit, hit
from test_booking_db import committed_salon  # noqa: F401  (fixture)
from test_read_api import DENVER, NOW, booking, salon  # noqa: F401  (fixtures)

MINUTE = timedelta(minutes=1)


def statuses(db) -> dict[int, str]:
    return dict(db.execute(select(Booking.id, Booking.status)).all())


# --- what one pass cleans -------------------------------------------------------------

def test_holds_whose_time_ran_out_become_expired_and_nothing_else_changes(salon):
    ran_out = booking(salon, salon.ava, "held", 15, 10, hold_ends=NOW - MINUTE)
    live = booking(salon, salon.ben, "held", 15, 11, hold_ends=NOW + MINUTE)
    at_the_second = booking(salon, salon.ava, "confirmed", 15, 12)
    salon.db.commit()
    done = clean(salon.db, NOW)
    assert done.holds_expired == 1
    assert statuses(salon.db) == {ran_out.id: "expired", live.id: "held",
                                  at_the_second.id: "confirmed"}


def test_a_hold_is_expired_at_exactly_its_expiry_time(salon):
    # The same rule as availability and confirm: at hold_expires_at it's over.
    row = booking(salon, salon.ava, "held", 15, 10, hold_ends=NOW)
    salon.db.commit()
    clean(salon.db, NOW)
    assert statuses(salon.db)[row.id] == "expired"


def test_sessions_past_their_expiry_are_deleted(salon):
    db = salon.db
    db.add_all([LoginSession(customer_id=salon.ava.id, token_hash="a" * 64, expires_at=NOW - MINUTE),
                LoginSession(customer_id=salon.ava.id, token_hash="b" * 64, expires_at=NOW + MINUTE)])
    db.commit()
    assert clean(db, NOW).sessions_deleted == 1
    assert db.scalars(select(LoginSession.token_hash)).all() == ["b" * 64]


def test_idempotency_keys_are_kept_for_a_day(salon):
    db = salon.db
    for key, age in [("old", timedelta(hours=24, minutes=1)), ("recent", timedelta(hours=23))]:
        db.add(IdempotencyKey(customer_id=salon.ava.id, key=key, request_hash="x" * 64,
                              response={}, created_at=NOW - age))
    db.commit()
    assert clean(db, NOW).keys_deleted == 1
    assert db.scalars(select(IdempotencyKey.key)).all() == ["recent"]


def test_old_rate_limit_windows_are_deleted_the_current_one_kept(salon):
    db = salon.db
    window = Limit("t", 10, timedelta(minutes=15))
    hit(db, window, "someone", NOW - timedelta(days=2))
    hit(db, window, "someone", NOW)
    assert clean(db, NOW).rate_windows_deleted == 1
    assert db.scalar(select(func.count()).select_from(RateLimitCount)) == 1


def test_a_second_pass_finds_nothing(salon):
    booking(salon, salon.ava, "held", 15, 10, hold_ends=NOW - MINUTE)
    salon.db.commit()
    clean(salon.db, NOW)
    assert vars(clean(salon.db, NOW)) == vars(cleanup.Cleaned())


# --- locks: committed rows, real connections ------------------------------------------

def _held_ran_out(engine, s) -> int:
    with Session(engine) as db:
        starts = datetime(2026, 12, 15, 10, 0, tzinfo=DENVER)
        row = Booking(customer_id=s.ava, staff_id=s.priya, service_id=s.haircut, starts_at=starts,
                      ends_at=starts + timedelta(minutes=30), status="held",
                      hold_expires_at=NOW - MINUTE, price_cents=4500)
        db.add(row)
        db.commit()
        return row.id


def test_a_hold_someone_is_working_on_is_skipped_not_waited_for(engine, committed_salon):
    # Another transaction (a confirm, a hold) has the row locked. The job must
    # step around it, not wait (or deadlock), and get it on the next run.
    row_id = _held_ran_out(engine, committed_salon)
    with engine.connect() as other:
        other.execute(text("SELECT id FROM bookings WHERE id = :id FOR UPDATE"), {"id": row_id})
        with Session(engine) as db:
            # A job that waited would hang here; this turns waiting into an error.
            db.execute(text("SET LOCAL lock_timeout = '2s'"))
            assert clean(db, NOW).holds_expired == 0          # returned at once: skipped
        other.rollback()                                       # the other work ends
    with Session(engine) as db:
        assert clean(db, NOW).holds_expired == 1               # the next run gets it
        row = db.get(Booking, row_id)
        assert row is not None and row.status == "expired"


def test_only_one_process_cleans_at_a_time(engine, committed_salon):
    _held_ran_out(engine, committed_salon)
    with engine.connect() as other:                            # another process is mid-run
        other.execute(select(func.pg_advisory_lock(*JOB_LOCK)))
        assert run_once(lambda: Session(engine), NOW) is None
        other.execute(select(func.pg_advisory_unlock(*JOB_LOCK)))
        other.commit()
    done = run_once(lambda: Session(engine), NOW)
    assert done is not None and done.holds_expired == 1
    with engine.connect() as check:                            # and the lock was let go
        assert check.execute(select(func.pg_try_advisory_lock(*JOB_LOCK))).scalar_one() is True
        check.execute(select(func.pg_advisory_unlock(*JOB_LOCK)))


def test_the_job_lock_never_collides_with_a_conversation_lock(engine):
    # The hardest case: a one-number lock whose two 32-bit halves are exactly
    # the job's (class, id). Only Postgres's separate spaces for the two forms
    # keep them apart. If they shared a space, this one-number lock would be
    # the job's lock, and the job couldn't take it.
    same_halves = (JOB_LOCK[0] << 32) | JOB_LOCK[1]
    with engine.connect() as chat_turn:
        chat_turn.execute(select(func.pg_advisory_lock(same_halves)))
        with engine.connect() as job:
            assert job.execute(select(func.pg_try_advisory_lock(*JOB_LOCK))).scalar_one() is True
            job.execute(select(func.pg_advisory_unlock(*JOB_LOCK)))
        chat_turn.execute(select(func.pg_advisory_unlock(same_halves)))


# --- the background thread --------------------------------------------------------------

def test_the_background_thread_keeps_running_after_a_failure_and_stops_when_told():
    calls = []
    two_after_a_failure = threading.Event()

    def run():
        calls.append(1)
        if len(calls) == 1:
            raise RuntimeError("the database blinked")
        if len(calls) == 3:
            two_after_a_failure.set()

    stop = start_in_background(0.01, run)
    assert two_after_a_failure.wait(timeout=5)                 # the failure didn't end it
    stop.set()
    seen = len(calls)
    threading.Event().wait(0.1)
    assert len(calls) <= seen + 1                              # and it stopped
