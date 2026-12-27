"""FastAPI dependencies shared by the endpoints.

A dependency is a function FastAPI runs before the endpoint, passing its result
in as an argument: `customer: Customer = Depends(current_customer)` means
"find the logged-in customer first, or stop with 401".
"""

import ipaddress
from datetime import datetime, timezone

from fastapi import Cookie, Depends, Request
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.auth import customer_for_token
from app.db.models import Business, Customer
from app.db.session import get_db
from app.config import settings
from app.ratelimit import Limit, hit, over

SESSION_COOKIE = "session"


def get_now() -> datetime:
    """The clock, as a dependency, so tests can set the time (the same injected
    "now" as everywhere else in the project)."""
    return datetime.now(timezone.utc)


def client_ip(request: Request) -> str:
    """The caller's IP address, for the per-IP rate limits.

    Behind a proxy, every request seems to come from the proxy, so all
    visitors would share one count: 5 sign-ups an hour for the whole site.
    The real address is in a header the proxy adds, but only a header the
    caller can't set is safe to trust:
    - NOT X-Forwarded-For on Render. Render's proxy appends to whatever the
      caller sent instead of replacing it, so its leftmost entry is whatever
      the caller wants (and uvicorn's --forwarded-allow-ips='*' reads exactly
      that entry).
    - True-Client-IP on Render. Cloudflare sits in front of Render and sets it
      from the connection it sees; Render's support recommends it.
    settings.client_ip_header names the header to trust. Unset (the default,
    and locally), the connection's own address is used and every header is
    ignored."""
    header = settings.client_ip_header
    if header:
        value = request.headers.get(header, "").strip()
        try:
            # Only an address counts. A missing header, or junk in it ("abc",
            # a list), falls back to the connection, never to a made-up bucket.
            return str(ipaddress.ip_address(value))
        except ValueError:
            pass
    return request.client.host if request.client else "unknown"


def _too_many(wait: int) -> ApiError:
    minutes = max(1, round(wait / 60))
    return ApiError(429, "too_many_attempts",
                    f"Too many attempts. Try again in {minutes} minute"
                    f"{'' if minutes == 1 else 's'}.",
                    headers={"Retry-After": str(wait)})


def limit(db: Session, rule: Limit, who: str, now: datetime) -> None:
    """Count one attempt; over the limit, a 429 with Retry-After.
    Commits the session (see ratelimit.hit)."""
    wait = hit(db, rule, who, now)
    if wait is not None:
        raise _too_many(wait)


def check_limit(db: Session, rule: Limit, who: str, now: datetime) -> None:
    """A 429 if `who` is already at the limit; counts nothing (ratelimit.over)."""
    wait = over(db, rule, who, now)
    if wait is not None:
        raise _too_many(wait)


def current_business(db: Session = Depends(get_db)) -> Business:
    """The salon this app serves. The blueprint has one business row; the tables
    allow more, so every query still filters by business_id. When there is a
    second salon, this is the one place that changes (to read it from the URL)."""
    salons = db.scalars(select(Business).order_by(Business.id).limit(2)).all()
    if len(salons) != 1:
        # A setup problem, not the browser's: a 500, with the reason in the log.
        raise RuntimeError(f"expected exactly one business row, found {len(salons)}")
    return salons[0]


def current_customer(
    session: str | None = Cookie(default=None, alias=SESSION_COOKIE),
    db: Session = Depends(get_db),
    now: datetime = Depends(get_now),
) -> Customer:
    """Who is making this request, from the session cookie. Never from the body:
    the body could say anything, the cookie was set by our login."""
    customer = customer_for_token(db, session, now)
    if customer is None:
        raise ApiError(401, "not_logged_in", "Log in first.")
    return customer


def current_owner(customer: Customer = Depends(current_customer)) -> Customer:
    """For owner-only endpoints (editing hours, later). Logged in, but not an
    owner, is 403: we know who you are, and you can't do this."""
    if customer.role != "owner":
        raise ApiError(403, "owners_only", "Only the salon owner can do that.")
    return customer
