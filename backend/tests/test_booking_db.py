"""Booking writes against a real Postgres: place_hold, confirm_booking,
cancel_booking and release_hold.

Like test_availability_db.py, every test builds its own small salon: Priya
does Haircut (30 min) and Colour (90 min), Sam does Haircut only, and both
work Tuesday 2026-12-15 (Priya 10:00-18:00, Sam 9:00-17:00). `now` is always
passed in: Monday 12:00 Denver, the day before.

The race tests at the end run two requests at the same moment from two
threads. They need data that other connections can see, so they commit their
own salon and delete it afterwards, instead of using the rolled-back `db` fixture.
"""

import threading
from datetime import date, datetime, time, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import delete, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.availability import Slot
from app.booking import (
    ActiveHoldExists,
    BookingNotChangeable,
    BookingNotFound,
    HoldExpired,
    SlotTaken,
    SlotUnavailable,
    TooLateToCancel,
    cancel_booking,
    confirm_booking,
    constraint_name,
    place_hold,
    release_hold,
)
from app.db.models import Booking, Business, Customer, Service, Staff, StaffService, TimeOff, WorkingHours

DENVER = ZoneInfo("America/Denver")
TUESDAY = date(2026, 12, 15)
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=DENVER)


def at(hour: int, minute: int = 0) -> datetime:
    """A Denver moment on the test Tuesday."""
    return datetime.combine(TUESDAY, time(hour, minute), tzinfo=DENVER)


def build_salon(db: Session) -> SimpleNamespace:
    """Insert the test salon with `db` and return its objects (not committed)."""
    business = Business(name="Test Salon", time_zone="America/Denver")
    db.add(business)
    db.flush()
    priya = Staff(business_id=business.id, name="Priya")
    sam = Staff(business_id=business.id, name="Sam")
    haircut = Service(business_id=business.id, name="Haircut", duration_minutes=30, price_cents=4500)
    colour = Service(business_id=business.id, name="Colour", duration_minutes=90, price_cents=12000)
    ava = Customer(name="Ava", email="ava@test.example", password_hash="not-a-real-hash")
    ben = Customer(name="Ben", email="ben@test.example", password_hash="not-a-real-hash")
    db.add_all([priya, sam, haircut, colour, ava, ben])
    db.flush()
    db.add_all([
        StaffService(staff_id=priya.id, service_id=haircut.id),
        StaffService(staff_id=priya.id, service_id=colour.id),
        StaffService(staff_id=sam.id, service_id=haircut.id),
        WorkingHours(staff_id=priya.id, weekday=1, start_time=time(10), end_time=time(18)),
        WorkingHours(staff_id=sam.id, weekday=1, start_time=time(9), end_time=time(17)),
    ])
    db.flush()
    return SimpleNamespace(business=business, priya=priya, sam=sam, haircut=haircut,
                           colour=colour, ava=ava, ben=ben)


@pytest.fixture
def salon(db):
    s = build_salon(db)
    # Commit the setup, like real data. When a function under test refuses, it rolls
    # back; without this commit that rollback would also remove the salon. (It only
    # commits a savepoint; the db fixture still rolls everything back afterwards.)
    db.commit()
    s.db = db
    return s


def add_booking(salon, customer, stylist, service, hour, minute, status, hold_expires_at=None) -> Booking:
    """Insert a booking directly, bypassing place_hold, to set up a situation."""
    start = at(hour, minute).astimezone(timezone.utc)
    booking = Booking(
        customer_id=customer.id, staff_id=stylist.id, service_id=service.id,
        starts_at=start, ends_at=start + timedelta(minutes=service.duration_minutes),
        status=status, hold_expires_at=hold_expires_at, price_cents=service.price_cents,
    )
    salon.db.add(booking)
    salon.db.commit()  # committed like the salon itself: see the salon fixture
    return booking


def hold(salon, customer, stylist, service, hour, minute=0, now=NOW) -> Booking:
    return place_hold(salon.db, customer.id, stylist.id, service.id, at(hour, minute), now=now)


# --- the happy path ---------------------------------------------------------------

def test_hold_creates_a_held_booking_with_snapshots(salon):
    booking = hold(salon, salon.ava, salon.priya, salon.colour, 14)
    assert booking.status == "held"
    assert booking.starts_at == at(14)
    assert booking.ends_at == at(15, 30)                         # 90 minutes, stored
    assert booking.hold_expires_at == NOW + timedelta(minutes=5)  # business.hold_minutes
    assert booking.price_cents == 12000                           # snapshot of the price
    assert booking.starts_at.tzinfo is not None


# --- slots that can't be held -----------------------------------------------------

@pytest.mark.parametrize(
    "hour, minute",
    [
        pytest.param(9, 0, id="before Priya starts"),
        pytest.param(17, 45, id="would end after 18:00"),
        pytest.param(13, 7, id="not on the 15-minute grid"),
    ],
)
def test_slot_outside_the_rules_is_refused(salon, hour, minute):
    with pytest.raises(SlotUnavailable):
        hold(salon, salon.ava, salon.priya, salon.haircut, hour, minute)


def test_slot_overlapping_a_confirmed_booking_is_refused(salon):
    add_booking(salon, salon.ben, salon.priya, salon.colour, 13, 0, "confirmed")  # 13:00-14:30
    with pytest.raises(SlotUnavailable):
        hold(salon, salon.ava, salon.priya, salon.haircut, 14, 0)


def test_stylist_who_doesnt_offer_the_service_is_refused(salon):
    with pytest.raises(SlotUnavailable):
        hold(salon, salon.ava, salon.sam, salon.colour, 10)  # Sam doesn't do Colour


def test_slot_during_time_off_is_refused(salon):
    salon.db.add(TimeOff(staff_id=salon.priya.id, starts_at=at(13), ends_at=at(14), reason="Dentist"))
    salon.db.flush()
    with pytest.raises(SlotUnavailable):
        hold(salon, salon.ava, salon.priya, salon.haircut, 13)


def test_unknown_stylist_is_refused(salon):
    with pytest.raises(SlotUnavailable, match="doesn't exist"):
        place_hold(salon.db, salon.ava.id, salon.priya.id + 1000, salon.haircut.id, at(10), now=NOW)


def test_inactive_stylist_is_refused(salon):
    salon.priya.is_active = False
    salon.db.flush()
    with pytest.raises(SlotUnavailable):
        hold(salon, salon.ava, salon.priya, salon.haircut, 10)


def test_inactive_service_is_refused(salon):
    salon.haircut.is_active = False
    salon.db.flush()
    with pytest.raises(SlotUnavailable, match="isn't offered"):
        hold(salon, salon.ava, salon.priya, salon.haircut, 10)


def test_time_in_the_past_is_refused(salon):
    with pytest.raises(SlotUnavailable):
        hold(salon, salon.ava, salon.priya, salon.haircut, 10, now=at(11))


def test_slot_starting_exactly_now_can_be_held(salon):
    # Search offers a slot that starts exactly at now, so hold must accept it:
    # place_hold refuses only starts_at < now.
    booking = hold(salon, salon.ava, salon.priya, salon.haircut, 14, 15, now=at(14, 15))
    assert booking.starts_at == at(14, 15)


def test_naive_start_is_refused(salon):
    with pytest.raises(ValueError, match="starts_at must be timezone-aware"):
        place_hold(salon.db, salon.ava.id, salon.priya.id, salon.haircut.id, datetime(2026, 12, 15, 10, 0), now=NOW)


# --- one live hold per customer ------------------------------------------------------

def test_second_hold_for_the_same_customer_is_refused(salon):
    first = hold(salon, salon.ava, salon.priya, salon.haircut, 10)
    with pytest.raises(ActiveHoldExists) as caught:
        hold(salon, salon.ava, salon.sam, salon.haircut, 15)  # different stylist, different time
    error = caught.value
    assert error.booking_id == first.id  # the error says which hold is in the way
    # Step 4 fills in the times (only the index path leaves them None).
    assert error.starts_at is not None and error.hold_expires_at is not None
    assert error.starts_at == at(10)
    assert error.starts_at.tzinfo is timezone.utc  # the contract: UTC
    assert error.hold_expires_at.tzinfo is timezone.utc


def test_customers_expired_hold_does_not_block_a_new_one(salon):
    old = add_booking(salon, salon.ava, salon.sam, salon.haircut, 9, 0, "held",
                      hold_expires_at=NOW - timedelta(minutes=1))
    new = hold(salon, salon.ava, salon.priya, salon.haircut, 10)
    assert new.status == "held"
    salon.db.refresh(old)
    assert old.status == "expired"  # step 3 marked it


# --- expired holds on the slot itself ---------------------------------------------------

def test_slot_with_someone_elses_expired_hold_can_be_held(salon):
    old = add_booking(salon, salon.ben, salon.priya, salon.haircut, 13, 0, "held",
                      hold_expires_at=NOW - timedelta(minutes=1))
    new = hold(salon, salon.ava, salon.priya, salon.haircut, 13)  # would hit no_double_booking without step 3
    assert new.starts_at == at(13)
    salon.db.refresh(old)
    assert old.status == "expired"


def test_hold_expiring_exactly_now_counts_as_expired(salon):
    # Step 3 marks holds with hold_expires_at <= now; _bookings treats holds as
    # live only if hold_expires_at > now. At the exact moment they must agree.
    old = add_booking(salon, salon.ben, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=NOW)
    new = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    assert new.status == "held"
    salon.db.refresh(old)
    assert old.status == "expired"


def test_slot_with_someone_elses_live_hold_is_refused(salon):
    add_booking(salon, salon.ben, salon.priya, salon.haircut, 13, 0, "held",
                hold_expires_at=NOW + timedelta(minutes=3))
    with pytest.raises(SlotUnavailable):
        hold(salon, salon.ava, salon.priya, salon.haircut, 13)


# --- confirm_booking ----------------------------------------------------------------
# NOW is Monday 12:00 and every hold made with it expires at 12:05.

def test_confirm_turns_a_live_hold_into_a_booking(salon):
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    booking = confirm_booking(salon.db, salon.ava.id, held.id, now=NOW + timedelta(minutes=2))
    assert booking.status == "confirmed"
    assert booking.hold_expires_at is not None  # kept as history


def test_confirm_twice_is_fine(salon):
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    confirm_booking(salon.db, salon.ava.id, held.id, now=NOW)
    again = confirm_booking(salon.db, salon.ava.id, held.id, now=NOW)  # a double-click
    assert again.status == "confirmed"


def test_confirm_double_click_across_expiry_is_fine(salon):
    # First click at 12:02 confirms. The second arrives at 12:06, after the hold would
    # have expired: it must report success (already confirmed), not HoldExpired.
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    confirm_booking(salon.db, salon.ava.id, held.id, now=NOW + timedelta(minutes=2))
    again = confirm_booking(salon.db, salon.ava.id, held.id, now=NOW + timedelta(minutes=6))
    assert again.status == "confirmed"


def test_confirm_after_the_hold_expired_is_refused(salon):
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    with pytest.raises(HoldExpired):
        confirm_booking(salon.db, salon.ava.id, held.id, now=NOW + timedelta(minutes=6))


def test_confirm_at_the_exact_expiry_moment_is_refused(salon):
    # Live means hold_expires_at > now, so at 12:05:00 exactly the hold is gone.
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    with pytest.raises(HoldExpired):
        confirm_booking(salon.db, salon.ava.id, held.id, now=NOW + timedelta(minutes=5))


def test_confirm_a_hold_already_marked_expired_is_refused(salon):
    old = add_booking(salon, salon.ava, salon.priya, salon.haircut, 13, 0, "expired",
                      hold_expires_at=NOW - timedelta(minutes=1))
    with pytest.raises(HoldExpired):
        confirm_booking(salon.db, salon.ava.id, old.id, now=NOW)


def test_confirm_someone_elses_hold_is_not_found(salon):
    held = hold(salon, salon.ben, salon.priya, salon.haircut, 13)
    with pytest.raises(BookingNotFound):
        confirm_booking(salon.db, salon.ava.id, held.id, now=NOW)
    salon.db.refresh(held)
    assert held.status == "held"  # untouched


def test_confirm_an_unknown_booking_is_not_found(salon):
    with pytest.raises(BookingNotFound):
        confirm_booking(salon.db, salon.ava.id, 999_999, now=NOW)


def test_confirm_a_released_hold_is_refused(salon):
    released = add_booking(salon, salon.ava, salon.priya, salon.haircut, 13, 0, "released",
                           hold_expires_at=NOW + timedelta(minutes=5))
    with pytest.raises(BookingNotChangeable) as caught:
        confirm_booking(salon.db, salon.ava.id, released.id, now=NOW)
    assert caught.value.status == "released"


def test_after_confirming_the_customer_can_hold_again(salon):
    # The hold is no longer 'held', so one_active_hold_per_customer lets Ava hold another.
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    confirm_booking(salon.db, salon.ava.id, held.id, now=NOW)
    another = hold(salon, salon.ava, salon.sam, salon.haircut, 15)
    assert another.status == "held"


# --- cancel_booking --------------------------------------------------------------------
# The cutoff is 24 hours. NOW is Monday 12:00, so Tuesday 12:00 is exactly at the cutoff.

def test_cancel_frees_the_slot(salon):
    booking = add_booking(salon, salon.ava, salon.priya, salon.haircut, 13, 0, "confirmed")  # 25 h away
    cancelled = cancel_booking(salon.db, salon.ava.id, booking.id, now=NOW)
    assert cancelled.status == "cancelled"
    # Someone else can now hold the same slot straight away.
    assert hold(salon, salon.ben, salon.priya, salon.haircut, 13).status == "held"


def test_cancel_inside_the_cutoff_is_refused(salon):
    booking = add_booking(salon, salon.ava, salon.priya, salon.haircut, 10, 0, "confirmed")  # 22 h away
    with pytest.raises(TooLateToCancel) as caught:
        cancel_booking(salon.db, salon.ava.id, booking.id, now=NOW)
    assert caught.value.cutoff_hours == 24
    salon.db.refresh(booking)
    assert booking.status == "confirmed"  # untouched


@pytest.mark.parametrize(
    "hour, minute, allowed",
    [
        pytest.param(12, 15, True, id="24h15m ahead: allowed"),
        pytest.param(12, 0, False, id="exactly 24h ahead: too late"),
    ],
)
def test_cancel_cutoff_boundary(salon, hour, minute, allowed):
    booking = add_booking(salon, salon.ava, salon.priya, salon.haircut, hour, minute, "confirmed")
    if allowed:
        assert cancel_booking(salon.db, salon.ava.id, booking.id, now=NOW).status == "cancelled"
    else:
        with pytest.raises(TooLateToCancel):
            cancel_booking(salon.db, salon.ava.id, booking.id, now=NOW)


def test_cancel_twice_is_fine(salon):
    booking = add_booking(salon, salon.ava, salon.priya, salon.haircut, 13, 0, "confirmed")
    cancel_booking(salon.db, salon.ava.id, booking.id, now=NOW)
    assert cancel_booking(salon.db, salon.ava.id, booking.id, now=NOW).status == "cancelled"


@pytest.mark.parametrize("status", ["held", "expired", "released"])
def test_cancel_only_works_on_confirmed_bookings(salon, status):
    # A hold is given up with release_hold; expired and released rows are already gone.
    row = add_booking(salon, salon.ava, salon.priya, salon.haircut, 13, 0, status,
                      hold_expires_at=NOW + timedelta(minutes=5))
    with pytest.raises(BookingNotChangeable) as caught:
        cancel_booking(salon.db, salon.ava.id, row.id, now=NOW)
    assert caught.value.status == status


def test_cancel_someone_elses_booking_is_not_found(salon):
    booking = add_booking(salon, salon.ben, salon.priya, salon.haircut, 13, 0, "confirmed")
    with pytest.raises(BookingNotFound):
        cancel_booking(salon.db, salon.ava.id, booking.id, now=NOW)


# --- release_hold ----------------------------------------------------------------------

def test_release_frees_the_slot_and_the_customer(salon):
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    assert release_hold(salon.db, salon.ava.id, held.id).status == "released"
    # Ava can hold something else, and Ben can take 13:00.
    assert hold(salon, salon.ava, salon.sam, salon.haircut, 15).status == "held"
    assert hold(salon, salon.ben, salon.priya, salon.haircut, 13).status == "held"


@pytest.mark.parametrize(
    "status, expected",
    [
        pytest.param("held", "released", id="expired by time, still says held"),
        pytest.param("expired", "expired", id="already marked expired"),
    ],
)
def test_release_an_expired_hold_is_fine(salon, status, expected):
    old = add_booking(salon, salon.ava, salon.priya, salon.haircut, 13, 0, status,
                      hold_expires_at=NOW - timedelta(minutes=1))
    assert release_hold(salon.db, salon.ava.id, old.id).status == expected


def test_release_twice_is_fine(salon):
    held = hold(salon, salon.ava, salon.priya, salon.haircut, 13)
    release_hold(salon.db, salon.ava.id, held.id)
    assert release_hold(salon.db, salon.ava.id, held.id).status == "released"


def test_release_a_confirmed_booking_is_refused(salon):
    booking = add_booking(salon, salon.ava, salon.priya, salon.haircut, 13, 0, "confirmed")
    with pytest.raises(BookingNotChangeable):
        release_hold(salon.db, salon.ava.id, booking.id)


def test_release_someone_elses_hold_is_not_found(salon):
    held = hold(salon, salon.ben, salon.priya, salon.haircut, 13)
    with pytest.raises(BookingNotFound):
        release_hold(salon.db, salon.ava.id, held.id)


# --- the shared clock -------------------------------------------------------------------

@pytest.mark.parametrize("action", ["place_hold", "confirm_booking", "cancel_booking"])
def test_naive_now_is_refused(salon, action):
    naive = datetime(2026, 12, 14, 12, 0)
    calls = {
        "place_hold": lambda: place_hold(salon.db, salon.ava.id, salon.priya.id, salon.haircut.id, at(13), now=naive),
        "confirm_booking": lambda: confirm_booking(salon.db, salon.ava.id, 1, now=naive),
        "cancel_booking": lambda: cancel_booking(salon.db, salon.ava.id, 1, now=naive),
    }
    with pytest.raises(ValueError, match="now must be timezone-aware"):
        calls[action]()


# --- the database backstop ---------------------------------------------------------

def test_constraint_conflict_becomes_slot_taken(salon, monkeypatch):
    """If a conflict ever got past the checks, the IntegrityError branch must turn
    it into SlotTaken, not let a raw database error out. To reach that branch, the
    availability check is replaced with one that always says the slot is free."""
    add_booking(salon, salon.ben, salon.priya, salon.haircut, 13, 0, "confirmed")

    def always_free(db, service_id, window_start, window_end, staff_id=None, now=None):
        return [Slot(salon.priya.id, "Priya", window_start, window_end)]

    monkeypatch.setattr("app.booking.search_availability", always_free)
    with pytest.raises(SlotTaken):
        hold(salon, salon.ava, salon.priya, salon.haircut, 13)


# --- one_active_hold_per_customer: the database rule itself -----------------------------

def test_index_refuses_a_second_held_row_for_one_customer(salon):
    add_booking(salon, salon.ava, salon.priya, salon.haircut, 10, 0, "held",
                hold_expires_at=NOW + timedelta(minutes=5))
    with pytest.raises(IntegrityError) as caught:
        # A savepoint: the failed insert rolls back only to here.
        with salon.db.begin_nested():
            add_booking(salon, salon.ava, salon.sam, salon.haircut, 15, 0, "held",
                        hold_expires_at=NOW + timedelta(minutes=5))
    assert constraint_name(caught.value) == "one_active_hold_per_customer"


def test_index_ignores_rows_that_are_not_held(salon):
    # Partial index: only 'held' rows count, so these can sit beside one hold.
    add_booking(salon, salon.ava, salon.priya, salon.haircut, 10, 0, "held",
                hold_expires_at=NOW + timedelta(minutes=5))
    add_booking(salon, salon.ava, salon.priya, salon.haircut, 11, 0, "confirmed")
    add_booking(salon, salon.ava, salon.sam, salon.haircut, 15, 0, "expired")


def test_index_conflict_becomes_active_hold_exists(salon, monkeypatch):
    """If a second hold ever got past step 4, the IntegrityError branch must turn
    the index's refusal into ActiveHoldExists. To reach it, step 4's lookup is
    replaced with one that finds nothing."""
    add_booking(salon, salon.ava, salon.sam, salon.haircut, 15, 0, "held",
                hold_expires_at=NOW + timedelta(minutes=5))
    monkeypatch.setattr("app.booking._live_hold", lambda db, customer_id: None)

    with pytest.raises(ActiveHoldExists) as caught:
        hold(salon, salon.ava, salon.priya, salon.haircut, 10)
    assert caught.value.booking_id is None  # the index path has no row to report


# --- races: requests at the same moment ------------------------------------

@pytest.fixture
def committed_salon(engine):
    """The same salon, but committed, so separate connections can see it. Deleted afterwards."""
    with Session(engine) as db:
        s = build_salon(db)
        ids = SimpleNamespace(priya=s.priya.id, sam=s.sam.id, haircut=s.haircut.id, ava=s.ava.id, ben=s.ben.id)
        db.commit()
    yield ids
    # Deletes every row in these tables. Safe because this is booking_test and every
    # other test rolls its data back, so this salon is the only committed data.
    with Session(engine) as db:  # children first, like reset() in the seed
        for model in (Booking, WorkingHours, StaffService, Customer, Service, Staff, Business):
            db.execute(delete(model))
        db.commit()


def run_at_the_same_moment(engine, attempts):
    """Run each (name, function) in its own thread and connection, all released
    together by a barrier. Returns {name: booking id or the exception raised}."""
    # timeout: if one thread dies before reaching the barrier, the other gives up
    # after 5 seconds instead of waiting forever.
    barrier = threading.Barrier(len(attempts), timeout=5)
    results: dict[str, object] = {}

    def run(name, call):
        with Session(engine) as db:  # each request has its own connection
            try:
                barrier.wait()
                results[name] = call(db).id
            except Exception as error:
                results[name] = error

    # daemon: a stuck thread can't stop pytest from exiting.
    threads = [threading.Thread(target=run, args=attempt, daemon=True) for attempt in attempts]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=10)
    return results


def clear_bookings(engine):
    with Session(engine) as db:
        db.execute(delete(Booking))
        db.commit()


def test_two_holds_at_the_same_moment_only_one_wins(engine, committed_salon):
    """Ava and Ben ask for Priya at 13:00 at the same moment, five rounds.

    Exactly one must win each round, and the loser must be stopped by the
    availability check after waiting for the stylist lock, not by the database
    constraint. Without the stylist lock, both checks pass and the loser is
    only caught when its insert hits no_double_booking (SlotTaken), so this
    test fails. (Checked by removing the lock: it fails every run.)
    """
    s = committed_salon
    for round_number in range(5):
        results = run_at_the_same_moment(engine, [
            ("ava", lambda db: place_hold(db, s.ava, s.priya, s.haircut, at(13), now=NOW)),
            ("ben", lambda db: place_hold(db, s.ben, s.priya, s.haircut, at(13), now=NOW)),
        ])
        wins = [r for r in results.values() if isinstance(r, int)]
        losses = [r for r in results.values() if isinstance(r, SlotUnavailable)]
        assert len(wins) == 1, (round_number, results)
        assert len(losses) == 1, (round_number, results)
        assert not isinstance(losses[0], SlotTaken), (round_number, results)  # the check stopped it

        with Session(engine) as db:
            assert len(db.scalars(select(Booking)).all()) == 1
        clear_bookings(engine)


def test_one_customer_two_stylists_at_the_same_moment(engine, committed_salon):
    """Ava asks for Priya at 10:00 and Sam at 15:00 at the same moment, five rounds.

    Different stylists, so the stylist locks don't make them wait for each other.
    Only the customer lock does. Exactly one must succeed and the other must get
    ActiveHoldExists. Without the customer lock, both see "no live hold" and both
    insert. (Checked by removing it: two holds.)
    """
    s = committed_salon
    for round_number in range(5):
        results = run_at_the_same_moment(engine, [
            ("priya", lambda db: place_hold(db, s.ava, s.priya, s.haircut, at(10), now=NOW)),
            ("sam", lambda db: place_hold(db, s.ava, s.sam, s.haircut, at(15), now=NOW)),
        ])
        wins = [r for r in results.values() if isinstance(r, int)]
        refused = [r for r in results.values() if isinstance(r, ActiveHoldExists)]
        assert len(wins) == 1, (round_number, results)
        assert len(refused) == 1, (round_number, results)
        # Only step 4 (the check, under the customer lock) fills in booking_id. Once
        # the one_active_hold_per_customer index exists, it would also stop the
        # second hold, with booking_id None; this keeps the test proving the lock.
        assert refused[0].booking_id is not None, (round_number, results)

        with Session(engine) as db:
            assert len(db.scalars(select(Booking)).all()) == 1
        clear_bookings(engine)
