"""Holding a slot: the first write in the booking flow.

place_hold is the domain function; the LLM's hold_slot tool calls it.

A hold reserves a slot for one customer for business.hold_minutes (5) while
they confirm. It's a row in bookings with status 'held'. Confirming it is a
separate step (not in this file yet).

Two rules make holds safe when requests arrive at the same moment:
- Locks. Each hold locks the customer's row, then the stylist's row, always
  in that order, so two holds for the same customer or the same stylist take
  turns, and two holds can never deadlock with each other. (Other writers of
  booking rows, such as the future expiry cleanup job, could still deadlock
  with a hold; Postgres would cancel one. The job should use SKIP LOCKED.)
- Database backstops. no_double_booking (no overlapping live bookings per
  stylist) and one_active_hold_per_customer (at most one held row each).
  If a request ever gets past the checks below, the database still refuses.

Every time is converted to UTC as it enters, like availability.py.
"""

from datetime import datetime, timedelta, timezone

from sqlalchemy import or_, select, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.availability import search_availability
from app.db.models import Booking, Business, Customer, Service, Staff


class SlotUnavailable(Exception):
    """The slot can't be held: taken, outside working hours, in the past, and so on.
    The API turns this into 409 Conflict."""


class SlotTaken(SlotUnavailable):
    """The database's no_double_booking rule refused the insert: another hold got
    there first and the checks above didn't see it. Still a 409 to the API; a
    separate class so tests can tell which safeguard stopped a request."""


class ActiveHoldExists(Exception):
    """The customer already has a live hold. They must confirm or release it first.

    Carries plain values, not the ORM object: the session is rolled back (and may
    be closed) by the time anyone reads them. Times are UTC; the tool wrapper
    formats them in salon time. All three are None when the database index,
    not the check, caught it.
    """

    def __init__(
        self,
        booking_id: int | None = None,
        starts_at: datetime | None = None,
        hold_expires_at: datetime | None = None,
    ):
        self.booking_id = booking_id
        self.starts_at = starts_at
        self.hold_expires_at = hold_expires_at
        super().__init__("Customer already has an active hold.")


def constraint_name(error: IntegrityError) -> str | None:
    """The name of the database rule that refused a write, as Postgres reports it
    (for example "no_double_booking"), or None if the error doesn't say."""
    # error.orig is psycopg's own error; .diag.constraint_name is Postgres's report.
    # getattr(..., None) at each step returns None instead of crashing if a level is missing.
    return getattr(getattr(error.orig, "diag", None), "constraint_name", None)


def _live_hold(db: Session, customer_id: int) -> Booking | None:
    """The customer's held booking, if any. Call after expired holds are marked
    'expired' (step 3 of place_hold): then any row still 'held' is live."""
    return db.scalars(
        select(Booking).where(Booking.customer_id == customer_id, Booking.status == "held")
    ).first()


def place_hold(
    db: Session,
    customer_id: int,   # always from the logged-in session, never from the LLM
    staff_id: int,
    service_id: int,
    starts_at: datetime,
    now: datetime | None = None,  # tests pass a fixed time; normal callers leave it out
) -> Booking:
    """Hold one slot for one customer. Commits on success, rolls back on any error."""
    # --- 1. Check the inputs. No database work yet. ---------------------------
    if starts_at.tzinfo is None:
        raise ValueError("starts_at must be timezone-aware")
    starts_at = starts_at.astimezone(timezone.utc)

    if now is None:
        now = datetime.now(timezone.utc)
    elif now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    else:
        now = now.astimezone(timezone.utc)

    # "< now", not "<= now": search offers a slot that starts exactly at now
    # (its window is [now, ...)), so hold must accept the same slot.
    if starts_at < now:
        raise SlotUnavailable("That time has already passed.")

    try:
        # --- 2. Lock: customer first, then stylist. Always this order. --------
        # Holds the rows until commit or rollback, so any other hold for this
        # customer or this stylist waits here. Because every hold locks in the
        # same order, two holds can never each wait for the other (no deadlock).
        if db.scalar(select(Customer.id).where(Customer.id == customer_id).with_for_update()) is None:
            raise ValueError(f"Unknown customer {customer_id}")
        if db.scalar(select(Staff.id).where(Staff.id == staff_id).with_for_update()) is None:
            raise SlotUnavailable("That stylist doesn't exist.")

        # --- 3. Mark expired holds 'expired': this stylist's and this customer's.
        # Search already treats them as free; this makes the rows say so too.
        # Needed because the database rules only read the status: a stale
        # 'held' row would block the insert below.
        db.execute(
            update(Booking)
            .where(
                Booking.status == "held",
                Booking.hold_expires_at <= now,
                or_(Booking.staff_id == staff_id, Booking.customer_id == customer_id),
            )
            .values(status="expired")
        )

        # --- 4. One live hold per customer. ---------------------------------------
        existing = _live_hold(db, customer_id)
        if existing is not None:
            # A held row always has an expiry: ck_bookings_valid_hold guarantees it.
            # The type checker can't know that, so say it here.
            assert existing.hold_expires_at is not None
            # Copy the values now: the rollback below expires the ORM object.
            # Converted to UTC like every value read from Postgres, which returns
            # them in the connection's time zone.
            raise ActiveHoldExists(
                existing.id,
                existing.starts_at.astimezone(timezone.utc),
                existing.hold_expires_at.astimezone(timezone.utc),
            )

        # --- 5. Is this exact slot genuinely free? ----------------------------------
        # Reuse search: one call checks working hours, time off, live bookings,
        # the 15-minute grid, and that the stylist and service are active and
        # linked. It runs after the locks, so it sees anything committed while
        # we waited (Read Committed gives every query a fresh view).
        service = db.get(Service, service_id)
        if service is None or not service.is_active:
            raise SlotUnavailable("That service isn't offered.")
        ends_at = starts_at + timedelta(minutes=service.duration_minutes)  # UTC arithmetic

        slots = search_availability(db, service_id, starts_at, ends_at, staff_id=staff_id, now=now)
        if not any(slot.starts_at == starts_at for slot in slots):
            raise SlotUnavailable("That slot isn't available.")

        # --- 6. Insert the hold. ----------------------------------------------------
        business = db.get(Business, service.business_id)
        if business is None:  # can't happen: the foreign key guarantees it exists
            raise RuntimeError(f"Service {service_id} points at a missing business")
        hold = Booking(
            customer_id=customer_id,
            staff_id=staff_id,
            service_id=service_id,
            starts_at=starts_at,
            ends_at=ends_at,                       # snapshot of today's duration
            status="held",
            hold_expires_at=now + timedelta(minutes=business.hold_minutes),
            price_cents=service.price_cents,       # snapshot of today's price
        )
        db.add(hold)
        db.flush()  # sends the INSERT now, so a constraint error surfaces here

        # --- 7. Commit: saves the hold and releases both locks. ----------------------
        db.commit()
        return hold

    except IntegrityError as error:
        db.rollback()
        # A database rule caught something the checks above missed.
        constraint = constraint_name(error)
        if constraint == "no_double_booking":
            raise SlotTaken("That slot was just taken.") from error
        if constraint == "one_active_hold_per_customer":
            raise ActiveHoldExists() from error  # same outcome as step 4, so the same error
        raise
    except Exception:
        db.rollback()  # never leave a transaction (and its locks) open
        raise
