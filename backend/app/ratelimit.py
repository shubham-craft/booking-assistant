"""Rate limits: how often one caller may try something.

Login and sign-up need them most. Each attempt runs Argon2 (about 64 MiB and
real CPU time) and needs no account, so without a limit anyone could guess
passwords without end, or knock the server over. Chat messages are limited
too, because each one costs a model call.

A FIXED WINDOW counter: time is cut into windows (say, 15 minutes starting on
the quarter hour), and each caller's attempts in the current window are
counted. Over the limit, the caller waits until the window ends.
- Simple and cheap: one row per caller per window, one statement per attempt.
- Its known weakness: a burst at the end of one window plus one at the start of
  the next allows up to twice the limit in a short time. A sliding window or a
  token bucket smooths that out; for these limits, twice a small number is
  still small.

The counts live in Postgres (rate_limit_counts), not in memory, so they're
shared by every server process. The count goes up with one atomic statement
(INSERT ... ON CONFLICT DO UPDATE ... RETURNING), so two requests at the same
moment can't both read 9 and both write 10.
"""

import hashlib
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone

from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.orm import Session

from app.db.models import RateLimitCount

EPOCH = datetime(2000, 1, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Limit:
    name: str            # part of the bucket, so each limit counts separately
    most: int            # attempts allowed per window
    window: timedelta


# Per email: stops guessing one account's password from many addresses. Only
# FAILED logins count against it, so the owner's own logins never use it up.
# Per IP: stops one address guessing many accounts; every attempt counts.
LOGIN_PER_EMAIL = Limit("login-email", most=10, window=timedelta(minutes=15))
LOGIN_PER_IP = Limit("login-ip", most=30, window=timedelta(minutes=15))
SIGNUP_PER_IP = Limit("signup-ip", most=5, window=timedelta(hours=1))
MESSAGES_PER_CUSTOMER = Limit("chat-customer", most=30, window=timedelta(minutes=10))

KEEP_WINDOWS_FOR = timedelta(days=1)     # the cleanup job deletes older rows


def window_start(limit: Limit, now: datetime) -> datetime:
    """The start of the window now falls in. Counted from a fixed EPOCH, so
    every process agrees where windows begin."""
    windows = (now - EPOCH) // limit.window
    return EPOCH + windows * limit.window


def _bucket(limit: Limit, who: str) -> str:
    return hashlib.sha256(f"{limit.name}:{who}".encode()).hexdigest()


def _wait(limit: Limit, start: datetime, now: datetime) -> int:
    return max(1, int((start + limit.window - now).total_seconds()))


def hit(db: Session, limit: Limit, who: str, now: datetime) -> int | None:
    """Count one attempt by `who`. None if it's allowed; otherwise the seconds
    until the window ends, for the Retry-After header.

    COMMITS THE CALLER'S SESSION, straight away and on purpose: the attempt
    counts even if the request fails later (a wrong password must count).
    So call it before the request has done any work of its own, or that work
    is committed with it. Every call site today is first in its endpoint, or
    right after reads only."""
    start = window_start(limit, now)
    bucket = _bucket(limit, who)
    count = db.execute(
        insert(RateLimitCount)
        .values(bucket=bucket, window_start=start, count=1)
        .on_conflict_do_update(index_elements=["bucket", "window_start"],
                               set_={"count": RateLimitCount.count + 1})
        .returning(RateLimitCount.count)
    ).scalar_one()
    db.commit()
    if count <= limit.most:
        return None
    return _wait(limit, start, now)


def over(db: Session, limit: Limit, who: str, now: datetime) -> int | None:
    """Like hit, but only looks: is `who` already at the limit? Counts nothing.
    For limits that count only some attempts (failed logins): look first,
    count with hit() only if the attempt turns out to count.

    Two requests can both look, both see 9 of 10, and both go on, so such a
    limit can be passed by the number of requests at the same moment. For a
    login limit that is a handful of guesses at most."""
    start = window_start(limit, now)
    row = db.get(RateLimitCount, (_bucket(limit, who), start))
    db.commit()     # end the read; no transaction left open
    if row is None or row.count < limit.most:
        return None
    return _wait(limit, start, now)
