"""Booking writes: holding a slot, then confirming, cancelling or releasing it.

place_hold is the domain function; the LLM's hold_slot tool calls it.

A hold reserves a slot for one customer for business.hold_minutes (5) while
they confirm. It's a row in bookings with status 'held'. From there:
  held      --confirm_booking-->  confirmed  --cancel_booking-->  cancelled
  held      --release_hold----->  released
  held      --time passes, then a write or the cleanup job-->  expired
confirm_booking is called only by the customer's Confirm button, never the LLM.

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


class BookingError(Exception):
    """Base for every refusal in this file. Each subclass names the HTTP status the
    API returns for it, so the API layer can map them all in one place."""

    status_code: int = 409


class SlotUnavailable(BookingError):
    """The slot can't be held: taken, outside working hours, in the past, and so on.
    API: 409 Conflict."""


class SlotTaken(SlotUnavailable):
    """The database's no_double_booking rule refused the insert: another hold got
    there first and the checks above didn't see it. Still a 409 to the API; a
    separate class so tests can tell which safeguard stopped a request."""


class ActiveHoldExists(BookingError):
    """The customer already has a live hold. They must confirm or release it first.
    API: 409 Conflict.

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


class BookingNotFound(BookingError):
    """No such booking, or it belongs to someone else. The same answer for both,
    so nobody can probe other customers' booking ids. API: 404 Not Found."""

    status_code = 404

    def __init__(self, booking_id: int):
        self.booking_id = booking_id
        super().__init__(f"Booking {booking_id} not found.")


class HoldExpired(BookingError):
    """The hold ran out before it was confirmed; the customer must choose again.
    API: 409 Conflict (the blueprint's choice for an expired hold)."""

    def __init__(self, booking_id: int):
        self.booking_id = booking_id
        super().__init__(f"The hold on booking {booking_id} has expired.")


class BookingNotChangeable(BookingError):
    """The booking is in a status this action can't start from, such as
    confirming a cancelled booking. API: 409 Conflict."""

    def __init__(self, booking_id: int, status: str):
        self.booking_id = booking_id
        self.status = status
        super().__init__(f"Booking {booking_id} is {status}.")


class TooLateToCancel(BookingError):
    """Inside the cancellation cutoff (business.cancel_cutoff_hours before the
    start); the customer has to contact the salon. API: 409 Conflict."""

    def __init__(self, booking_id: int, cutoff_hours: int):
        self.booking_id = booking_id
        self.cutoff_hours = cutoff_hours
        super().__init__(f"Booking {booking_id} can't be cancelled within {cutoff_hours} hours of its start.")


def _utc_now(now: datetime | None) -> datetime:
    """The injected clock, checked and in UTC: the real time if None, refused if naive."""
    if now is None:
        return datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    return now.astimezone(timezone.utc)


def constraint_name(error: IntegrityError) -> str | None:
    """The name of the database rule that refused a write, as Postgres reports it
    (for example "no_double_booking"), or None if the error doesn't say."""
    # error.orig is psycopg's own error; .diag.constraint_name is Postgres's report.
    # getattr(..., None) at each step returns None instead of crashing if a level is missing.
    return getattr(getattr(error.orig, "diag", None), "constraint_name", None)


def _business_for(db: Session, service_id: int) -> Business:
    """The business a service belongs to, in one query. The foreign key guarantees it."""
    business = db.scalar(
        select(Business).join(Service, Service.business_id == Business.id).where(Service.id == service_id)
    )
    if business is None:
        raise RuntimeError(f"Service {service_id} has no business")
    return business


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

    now = _utc_now(now)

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
        business = _business_for(db, service_id)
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


# ---------------------------------------------------------------------------
# Changing an existing booking: one conditional UPDATE each.
#
# No explicit locks (no SELECT ... FOR UPDATE): the UPDATE's WHERE clause is the
# check, and a single statement is atomic. The UPDATE does lock the row it
# changes, so if two requests change the same row at once, the second waits and
# then re-checks its WHERE against the first one's result.
#
# No stylist lock either, unlike place_hold. These never add or move a time
# range: held -> confirmed keeps the row counted by no_double_booking, and the
# other changes only stop it counting. So there's no overlap to check. (Moving a
# booking will create a new range, so move will need the stylist lock.)
#
# Every function follows the same pattern: UPDATE ... RETURNING id, then load the
# row fresh. If the UPDATE changed nothing, the fresh row explains why.
# ---------------------------------------------------------------------------


def _own_booking(db: Session, customer_id: int, booking_id: int) -> Booking:
    """The customer's booking, read fresh from the database, or BookingNotFound if
    it's missing or someone else's."""
    # populate_existing: always query, even if the session already holds this row,
    # so the status we explain from is the latest committed one.
    booking = db.get(Booking, booking_id, populate_existing=True)
    if booking is None or booking.customer_id != customer_id:
        raise BookingNotFound(booking_id)
    return booking


def confirm_booking(
    db: Session, customer_id: int, booking_id: int, now: datetime | None = None
) -> Booking:
    """held -> confirmed, if it's this customer's and hasn't expired. Called only by
    the customer's Confirm button, never by the LLM. Confirming twice is fine.

    Decided on purpose: a hold can be confirmed even if its appointment started a
    few minutes ago. place_hold accepts a slot starting exactly now and holds last
    5 minutes, so this can happen; a customer arriving just in time is still welcome.
    """
    now = _utc_now(now)
    try:
        confirmed_id = db.scalar(
            update(Booking)
            .where(
                Booking.id == booking_id,
                Booking.customer_id == customer_id,  # only your own booking
                Booking.status == "held",            # still a hold
                Booking.hold_expires_at > now,       # not expired: the same > as search
            )
            .values(status="confirmed")
            .returning(Booking.id)  # the id if a row changed, None if none did
        )
        booking = _own_booking(db, customer_id, booking_id)
        if confirmed_id is None:
            if booking.status == "confirmed":
                pass  # a double-click: already done, so report success
            elif booking.status in ("held", "expired"):
                raise HoldExpired(booking_id)
            else:
                raise BookingNotChangeable(booking_id, booking.status)
        db.commit()
        return booking
    except Exception:
        db.rollback()
        raise


def cancel_booking(
    db: Session, customer_id: int, booking_id: int, now: datetime | None = None
) -> Booking:
    """confirmed -> cancelled, if it's this customer's and the start is more than
    business.cancel_cutoff_hours away. Frees the slot at once. Cancelling twice is fine."""
    now = _utc_now(now)
    try:
        # The cutoff is configuration, so reading it first is safe.
        cutoff_hours = db.scalar(
            select(Business.cancel_cutoff_hours)
            .join(Service, Service.business_id == Business.id)
            .join(Booking, Booking.service_id == Service.id)
            .where(Booking.id == booking_id)
        )
        if cutoff_hours is None:  # no row found: there's no such booking
            raise BookingNotFound(booking_id)

        cancelled_id = db.scalar(
            update(Booking)
            .where(
                Booking.id == booking_id,
                Booking.customer_id == customer_id,
                Booking.status == "confirmed",
                Booking.starts_at > now + timedelta(hours=cutoff_hours),  # more than the cutoff away
            )
            .values(status="cancelled")
            .returning(Booking.id)
        )
        booking = _own_booking(db, customer_id, booking_id)
        if cancelled_id is None:
            if booking.status == "cancelled":
                pass  # already done
            elif booking.status == "confirmed":
                raise TooLateToCancel(booking_id, cutoff_hours)  # the only condition left
            else:
                raise BookingNotChangeable(booking_id, booking.status)
        db.commit()
        return booking
    except Exception:
        db.rollback()
        raise


def release_hold(db: Session, customer_id: int, booking_id: int) -> Booking:
    """held -> released: the customer gives up a hold before confirming. Releasing a
    hold that has already expired, or releasing twice, is fine: it's gone either way."""
    try:
        released_id = db.scalar(
            update(Booking)
            .where(
                Booking.id == booking_id,
                Booking.customer_id == customer_id,
                Booking.status == "held",
            )
            .values(status="released")
            .returning(Booking.id)
        )
        booking = _own_booking(db, customer_id, booking_id)
        if released_id is None and booking.status not in ("released", "expired"):
            raise BookingNotChangeable(booking_id, booking.status)
        db.commit()
        return booking
    except Exception:
        db.rollback()
        raise
