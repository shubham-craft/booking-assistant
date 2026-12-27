"""The logged-in customer's bookings: see them, hold a slot, and act on a booking.

    GET  /me/bookings                -> 200, this customer's upcoming bookings
    POST /holds                      -> 201, a slot held for 5 minutes (Idempotency-Key)
    POST /bookings/{id}/confirm      -> 200, held -> confirmed (the Confirm button)
    POST /bookings/{id}/cancel       -> 200, confirmed -> cancelled
    POST /bookings/{id}/release      -> 200, held -> released (giving a hold up)

All of them need a login (401 without one). Who "me" is comes from the session
cookie, never from the request: there's no customer id in any path, query or
body. Someone else's booking id gets the same 404 as one that doesn't exist.

The rules all live in app/booking.py, the same functions the chat's tools call.
This file only turns HTTP into calls and refusals into HTTP.
"""

import math
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Header
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import and_, or_, select
from sqlalchemy.orm import Session

from app.api.deps import current_business, current_customer, get_now
from app.api.errors import ApiError
from app.booking import (
    ActiveHoldExists, BookingError, already_answered, cancel_booking, confirm_booking,
    place_hold, release_hold,
)
from app.catalog import format_price, local_text, offers, own_service, own_stylist, parse_local
from app.db.models import Booking, Business, Customer, Service, Staff
from app.db.session import get_db

router = APIRouter()


# --- the one shape every booking goes out in ---------------------------------------

class BookingOut(BaseModel):
    id: int
    service: str
    stylist: str
    starts_at: str               # salon-local text, "2026-12-29T10:00" (CLAUDE.md)
    ends_at: str
    # "held", "confirmed" or "cancelled" in /me/bookings. The actions can also
    # answer "released", or "expired" for a hold whose 5 minutes are up.
    status: str
    price: str
    # Only for a live hold. The text is a label ("held until 12:05"), rounded
    # down to the minute so it never promises too much. For a countdown use
    # hold_seconds_left: the server works it out, so React does no zone maths.
    hold_expires_at: str | None
    hold_seconds_left: int | None


class BookingsOut(BaseModel):
    bookings: list[BookingOut]


def _out(b: Booking, service_name: str, stylist_name: str, tz: ZoneInfo,
         now: datetime) -> BookingOut:
    # A row can still say 'held' after its clock ran out (the cleanup job marks
    # it 'expired' later). Report what's true now, as availability does.
    live_hold = b.status == "held" and b.hold_expires_at is not None and b.hold_expires_at > now
    status = "expired" if b.status == "held" and not live_hold else b.status
    return BookingOut(
        id=b.id, service=service_name, stylist=stylist_name,
        starts_at=local_text(b.starts_at, tz), ends_at=local_text(b.ends_at, tz),
        status=status, price=format_price(b.price_cents),
        hold_expires_at=local_text(b.hold_expires_at, tz) if live_hold and b.hold_expires_at else None,
        # Rounded down, like the label: at 0 the Confirm button is already off.
        hold_seconds_left=(math.floor((b.hold_expires_at - now).total_seconds())
                           if live_hold and b.hold_expires_at else None),
    )


def describe_booking(db: Session, booking_id: int, business: Business, now: datetime) -> BookingOut:
    """Read the booking again and describe it. Used after an action commits."""
    b = db.get(Booking, booking_id, populate_existing=True)
    assert b is not None, "a committed booking can't disappear"
    service, staff = db.get(Service, b.service_id), db.get(Staff, b.staff_id)
    assert service is not None and staff is not None
    return _out(b, service.name, staff.name, ZoneInfo(business.time_zone), now)


def _refused(error: BookingError, business: Business) -> ApiError:
    """A refusal from booking.py, as HTTP. Each error class names its status
    (409, 404, 422, 400), and its message is written for customers."""
    message = str(error)
    if isinstance(error, ActiveHoldExists) and error.booking_id is not None \
            and error.starts_at is not None:
        # Say which hold, so the page can offer to confirm or release it.
        when = local_text(error.starts_at, ZoneInfo(business.time_zone))
        message = (f"You already hold another slot (booking {error.booking_id}, {when}). "
                   "Confirm it or release it first.")
    return ApiError(error.status_code, error.code, message)


# --- GET /me/bookings ----------------------------------------------------------------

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
                # A hold counts only while its clock runs (see _out).
                and_(Booking.status == "held", Booking.hold_expires_at > now),
            ),
            # Left out: expired and released holds. They were never bookings,
            # only slots the customer looked at.
        )
        .order_by(Booking.starts_at)
    ).all()
    return BookingsOut(bookings=[_out(b, service_name, stylist_name, tz, now)
                                 for b, service_name, stylist_name in rows])


# --- POST /holds ---------------------------------------------------------------------

class HoldIn(BaseModel):
    # extra="forbid": no customer_id, no price, nothing but the slot.
    model_config = ConfigDict(extra="forbid")
    service_id: int
    staff_id: int
    # A slot's starts_at from GET /availability, sent back unchanged. Checked by
    # parse_local, not a pattern here, so a wrong form gets a clear message.
    starts_at: str = Field(max_length=40)


@router.post("/holds", status_code=201)
def hold(body: HoldIn,
         idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
         customer: Customer = Depends(current_customer),
         business: Business = Depends(current_business),
         db: Session = Depends(get_db),
         now: datetime = Depends(get_now)) -> BookingOut:
    if idempotency_key is None:
        # Required: a double click or a retry on a weak signal must not make a
        # second hold. The page makes one random id per hold attempt and reuses
        # it for that attempt's retries.
        # The same code as an empty or too-long key (InvalidIdempotencyKey).
        raise ApiError(400, "invalid_idempotency_key",
                       "Send an Idempotency-Key header: a new random id for each new hold.")
    try:
        starts_at = parse_local(body.starts_at, ZoneInfo(business.time_zone))
    except ValueError as e:
        raise ApiError(400, "invalid_request", f"starts_at: {e}") from None

    # The same 404 for every kind of "not ours", as GET /availability. Skipped
    # on a retry: the first answer comes back even if the stylist was
    # deactivated since (booking.already_answered).
    if not already_answered(db, customer.id, idempotency_key):
        service = own_service(db, business, body.service_id)
        if service is None:
            raise ApiError(404, "not_found", "No such service.")
        staff = own_stylist(db, business, body.staff_id)
        if staff is None or not offers(db, staff, service):
            raise ApiError(404, "not_found", "No such stylist for this service.")

    try:
        result = place_hold(db, customer.id, body.staff_id, body.service_id, starts_at,
                            now=now, idempotency_key=idempotency_key)
    except BookingError as e:
        raise _refused(e, business) from None
    # ---- committed. A retry with the same key gets this hold back (201 again),
    # with its status as it is by then, so if reading it below failed, the
    # page's retry still learns the truth.
    return describe_booking(db, result.id, business, now)


# --- actions on one booking ----------------------------------------------------------
# No Idempotency-Key: these change a booking that exists, and each one is safe
# to repeat (confirming twice, cancelling twice and releasing twice all succeed).

@router.post("/bookings/{booking_id}/confirm")
def confirm(booking_id: int,
            customer: Customer = Depends(current_customer),
            business: Business = Depends(current_business),
            db: Session = Depends(get_db),
            now: datetime = Depends(get_now)) -> BookingOut:
    # The Confirm button calls this. The model has no tool that reaches it:
    # only the customer's own click turns a hold into a booking.
    try:
        confirm_booking(db, customer.id, booking_id, now=now)
    except BookingError as e:
        raise _refused(e, business) from None
    return describe_booking(db, booking_id, business, now)


@router.post("/bookings/{booking_id}/cancel")
def cancel(booking_id: int,
           customer: Customer = Depends(current_customer),
           business: Business = Depends(current_business),
           db: Session = Depends(get_db),
           now: datetime = Depends(get_now)) -> BookingOut:
    # For confirmed bookings, outside the cutoff (409 too_late_to_cancel inside it).
    # A hold is given up with /release instead: one endpoint for both would have
    # to read the status first and then choose, and the status can change between.
    try:
        cancel_booking(db, customer.id, booking_id, now=now)
    except BookingError as e:
        raise _refused(e, business) from None
    return describe_booking(db, booking_id, business, now)


@router.post("/bookings/{booking_id}/release")
def release(booking_id: int,
            customer: Customer = Depends(current_customer),
            business: Business = Depends(current_business),
            db: Session = Depends(get_db),
            now: datetime = Depends(get_now)) -> BookingOut:
    try:
        release_hold(db, customer.id, booking_id)
    except BookingError as e:
        raise _refused(e, business) from None
    return describe_booking(db, booking_id, business, now)
