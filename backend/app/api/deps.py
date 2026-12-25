"""FastAPI dependencies shared by the endpoints.

A dependency is a function FastAPI runs before the endpoint, passing its result
in as an argument: `customer: Customer = Depends(current_customer)` means
"find the logged-in customer first, or stop with 401".
"""

from datetime import datetime, timezone

from fastapi import Cookie, Depends
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.errors import ApiError
from app.auth import customer_for_token
from app.db.models import Business, Customer
from app.db.session import get_db

SESSION_COOKIE = "session"


def get_now() -> datetime:
    """The clock, as a dependency, so tests can set the time (the same injected
    "now" as everywhere else in the project)."""
    return datetime.now(timezone.utc)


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
