"""The logged-in customer's bookings.

    GET /me/bookings    -> 200, this customer's upcoming bookings (401 if not logged in)

Under /me, with no customer id anywhere in the request: who "me" is comes from
the session cookie, so nobody can ask for someone else's bookings.
The actions (confirm, cancel, release) come in step 3, in this file.
"""

import math
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.api.deps import current_business, current_customer, get_now
from app.catalog import format_price, local_text
from app.db.models import Booking, Business, Customer, Service, Staff
from app.db.session import get_db

router = APIRouter()


class BookingOut(BaseModel):
    id: int
    service: str
    stylist: str
    starts_at: str               # salon-local text, "2026-12-29T10:00" (CLAUDE.md)
    ends_at: str
    status: str                  # "held", "confirmed" or "cancelled"
    price: str
    # Only for a live hold. The text is a label ("held until 12:05"), rounded
    # down to the minute so it never promises too much. For a countdown use
    # hold_seconds_left: the server works it out, so React does no zone maths.
    hold_expires_at: str | None
    hold_seconds_left: int | None


class BookingsOut(BaseModel):
    bookings: list[BookingOut]


@router.get("/me/bookings")
def my_bookings(customer: Customer = Depends(current_customer),
                business: Business = Depends(current_business),
                db: Session = Depends(get_db),
                now: datetime = Depends(get_now)) -> BookingsOut:
    tz = ZoneInfo(business.time_zone)
    rows = db.execute(
        select(Booking, Service.name, Staff.name)
        .join(Service, Service.id == Booking.service_id)
        .join(Staff, Staff.id == Booking.staff_id)
        .where(
            Booking.customer_id == customer.id,     # only mine: the cookie decided who
            Service.business_id == business.id,
            Booking.ends_at > now,                  # upcoming only (the blueprint)
            or_(
                Booking.status.in_(["confirmed", "cancelled"]),
                # A hold counts only while its clock runs. A row can still say
                # 'held' after it has run out (the cleanup job marks it
                # 'expired' later), so check the time, as availability does.
                and_(Booking.status == "held", Booking.hold_expires_at > now),
            ),
            # Left out: expired and released holds. They were never bookings,
            # only slots the customer looked at.
        )
        .order_by(Booking.starts_at)
    ).all()
    return BookingsOut(bookings=[
        BookingOut(
            id=b.id, service=service_name, stylist=stylist_name,
            starts_at=local_text(b.starts_at, tz), ends_at=local_text(b.ends_at, tz),
            status=b.status, price=format_price(b.price_cents),
            hold_expires_at=(local_text(b.hold_expires_at, tz)
                             if b.status == "held" and b.hold_expires_at is not None else None),
            # Rounded down, like the label: at 0 the Confirm button is already off.
            hold_seconds_left=(math.floor((b.hold_expires_at - now).total_seconds())
                               if b.status == "held" and b.hold_expires_at is not None else None),
        )
        for b, service_name, stylist_name in rows
    ])
