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

import hashlib
import re
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Any

from sqlalchemy import or_, select, update
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.availability import search_availability
from app.db.models import Booking, Business, Customer, IdempotencyKey, Service, Staff


class BookingError(Exception):
    """Base for every refusal in this file. Each subclass names the HTTP status the
    API returns for it, so the API layer can map them all in one place. The
    messages are written for customers, so the API and the tools pass them on."""

    status_code: int = 409

    @property
    def code(self) -> str:
        """The class name in snake case: HoldExpired -> "hold_expired". The API and
        the chat tools both send it, so the page and the model see the same codes."""
        if isinstance(self, SlotTaken):
            # The database rule caught it, not the checks: the same thing to the
            # customer as SlotUnavailable, so the same code.
            return "slot_unavailable"
        return re.sub(r"(?<!^)(?=[A-Z])", "_", type(self).__name__).lower()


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
        super().__init__("You already hold another slot. Confirm it or release it first.")


def already_answered(db: Session, customer_id: int, idempotency_key: str) -> bool:
    """Has this key already been answered? One primary-key read.

    Callers check things before place_hold (the service is still offered, the
    stylist is still active). On a retry those checks must not run: if the
    stylist was deactivated a minute after the hold, the retry should still get
    its hold back (step 1a below), not a 404. So callers skip their checks when
    this is True and let place_hold replay the answer, or refuse a different
    request with the same key (IdempotencyKeyReused)."""
    row = db.get(IdempotencyKey, (customer_id, idempotency_key))
    return row is not None and row.response is not None


class IdempotencyKeyReused(BookingError):
    """The same idempotency key arrived with a different request (another
    stylist, service or time). A client bug: a new request needs a new key.
    API: 422 Unprocessable Content."""

    status_code = 422

    def __init__(self, key: str):
        self.key = key
        super().__init__(f"Idempotency key {key!r} was already used for a different request.")


class InvalidIdempotencyKey(BookingError):
    """The key is empty, longer than 200 characters, or has characters other than
    printable ASCII. Refused before any database work. API: 400 Bad Request."""

    status_code = 400

    def __init__(self, reason: str):
        super().__init__(f"Invalid idempotency key: {reason}.")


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


@dataclass(frozen=True)
class HoldResult:
    """What place_hold returns: plain values, not the ORM row, so the same answer
    can be stored with an idempotency key and replayed exactly. Times are UTC.
    `replayed` is True when this is a stored answer returned for a retry."""

    id: int
    customer_id: int
    staff_id: int
    service_id: int
    starts_at: datetime
    ends_at: datetime
    hold_expires_at: datetime
    price_cents: int
    status: str = "held"
    replayed: bool = False

    def to_json(self) -> dict[str, Any]:
        """For the idempotency_keys.response column. Times as ISO strings."""
        return {
            "id": self.id,
            "customer_id": self.customer_id,
            "staff_id": self.staff_id,
            "service_id": self.service_id,
            "starts_at": self.starts_at.isoformat(),
            "ends_at": self.ends_at.isoformat(),
            "hold_expires_at": self.hold_expires_at.isoformat(),
            "price_cents": self.price_cents,
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "HoldResult":
        """Rebuild a stored answer, marked as replayed."""
        return cls(
            id=data["id"],
            customer_id=data["customer_id"],
            staff_id=data["staff_id"],
            service_id=data["service_id"],
            starts_at=datetime.fromisoformat(data["starts_at"]),
            ends_at=datetime.fromisoformat(data["ends_at"]),
            hold_expires_at=datetime.fromisoformat(data["hold_expires_at"]),
            price_cents=data["price_cents"],
            replayed=True,
        )


MAX_KEY_LENGTH = 200  # matches idempotency_keys.key, String(200)


def _check_key(key: str) -> None:
    """Refuse keys the table can't store or that can't be a real client key."""
    if not key:
        raise InvalidIdempotencyKey("it is empty")
    if len(key) > MAX_KEY_LENGTH:
        raise InvalidIdempotencyKey(f"it is longer than {MAX_KEY_LENGTH} characters")
    if not (key.isascii() and key.isprintable()):
        raise InvalidIdempotencyKey("only printable ASCII characters are allowed")


def _fingerprint(operation: str, staff_id: int, service_id: int, starts_at: datetime) -> str:
    """A short code for "what this request asked for". Same request, same code;
    any different operation, stylist, service or time gives a different code.
    The operation name is included so a key reused for a different kind of request
    (a future move with the same fields, say) can't match. starts_at must already
    be UTC, so the same moment always gives the same text."""
    text = f"{operation}|{staff_id}|{service_id}|{starts_at.isoformat()}"
    return hashlib.sha256(text.encode()).hexdigest()  # 64 hex characters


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
    idempotency_key: str | None = None,
) -> HoldResult:
    """Hold one slot for one customer. Commits on success, rolls back on any error.

    With an idempotency_key, a retry of the same request returns the first
    success instead of doing the work again (see step 1a). The API and the LLM tool
    always pass one; leaving it out (tests, scripts) skips that step.
    """
    # --- 1. Check the inputs. No database work yet. ---------------------------
    if starts_at.tzinfo is None:
        raise ValueError("starts_at must be timezone-aware")
    starts_at = starts_at.astimezone(timezone.utc)

    now = _utc_now(now)
    if idempotency_key is not None:
        _check_key(idempotency_key)  # before any database work

    try:
        # --- 1a. Idempotency: has this exact request been answered already? ------
        # Comes before every other check: a retry must get its first answer back
        # even if, say, the start time has passed since.
        if idempotency_key is not None:
            request_hash = _fingerprint("place_hold", staff_id, service_id, starts_at)
            # Claim the key. If another transaction has just claimed the same
            # (customer, key) and not finished, Postgres makes this wait for it.
            claimed = db.scalar(
                insert(IdempotencyKey)
                .values(customer_id=customer_id, key=idempotency_key, request_hash=request_hash)
                .on_conflict_do_nothing(index_elements=["customer_id", "key"])
                .returning(IdempotencyKey.key)
            )
            if claimed is None:  # already there: this is a retry
                seen = db.get(IdempotencyKey, (customer_id, idempotency_key), populate_existing=True)
                if seen is None or seen.response is None:
                    # Can't happen: a key is only ever committed together with its answer.
                    raise RuntimeError(f"Idempotency key {idempotency_key!r} has no stored answer")
                if seen.request_hash != request_hash:
                    raise IdempotencyKeyReused(idempotency_key)
                db.commit()  # nothing changed; just ends the transaction
                return HoldResult.from_json(seen.response)

        # --- 1b. Too late? An input check, but after 1a on purpose (see there). ---
        # "< now", not "<= now": search offers a slot that starts exactly at now
        # (its window is [now, ...)), so hold must accept the same slot.
        if starts_at < now:
            raise SlotUnavailable("That time has already passed.")

        # --- 2. Lock: customer first, then stylist. Always this order. --------
        # Holds the rows until commit or rollback, so any other hold for this
        # customer or this stylist waits here. Because every hold locks in the
        # same order, two holds can never each wait for the other (no deadlock).
        #
        # key_share=True gives FOR NO KEY UPDATE, not FOR UPDATE. Two holds still
        # queue (the mode conflicts with itself), but it doesn't conflict with the
        # FOR KEY SHARE lock Postgres takes on a row whenever another row that
        # points at it is inserted. Claiming the key in step 1a inserts such a row
        # for the customer; with FOR UPDATE, two holds for one customer with two
        # different keys would each hold KEY SHARE and wait for the other forever.
        # The stylist lock uses the same mode: nothing needs FOR UPDATE's extra
        # power (a hold never deletes the row or changes its key), one mode is
        # simpler to reason about, and a future table that points at a stylist and
        # is written before this lock can't recreate the same deadlock.
        if db.scalar(select(Customer.id).where(Customer.id == customer_id).with_for_update(key_share=True)) is None:
            raise ValueError(f"Unknown customer {customer_id}")
        if db.scalar(select(Staff.id).where(Staff.id == staff_id).with_for_update(key_share=True)) is None:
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
        hold_expires_at = now + timedelta(minutes=business.hold_minutes)  # computed once
        hold = Booking(
            customer_id=customer_id,
            staff_id=staff_id,
            service_id=service_id,
            starts_at=starts_at,
            ends_at=ends_at,                       # snapshot of today's duration
            status="held",
            hold_expires_at=hold_expires_at,
            price_cents=service.price_cents,       # snapshot of today's price
        )
        db.add(hold)
        db.flush()  # sends the INSERT now, so a constraint error surfaces here

        result = HoldResult(
            id=hold.id,
            customer_id=customer_id,
            staff_id=staff_id,
            service_id=service_id,
            starts_at=starts_at,
            ends_at=ends_at,
            hold_expires_at=hold_expires_at,
            price_cents=service.price_cents,
        )
        if idempotency_key is not None:
            # Store the answer next to the key, in the same transaction as the hold.
            db.execute(
                update(IdempotencyKey)
                .where(IdempotencyKey.customer_id == customer_id, IdempotencyKey.key == idempotency_key)
                .values(response=result.to_json())
            )

        # --- 7. Commit: saves the hold (and its key) and releases both locks. --------
        # A refusal anywhere above rolls back instead, so the key row goes too:
        # only successes are remembered, and a retried refusal runs fresh.
        db.commit()
        return result

    except IntegrityError as error:
        db.rollback()
        # A database rule caught something the checks above missed.
        constraint = constraint_name(error)
        if constraint == "no_double_booking":
            raise SlotTaken("That slot was just taken.") from error
        if constraint == "fk_idempotency_keys_customer_id_customers":
            # The key is claimed before the customer lock, so an unknown customer is
            # caught here by the key's foreign key. Same error as the lock check gives.
            raise ValueError(f"Unknown customer {customer_id}") from error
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
