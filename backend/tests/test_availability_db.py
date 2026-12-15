"""search_availability against a real Postgres: bookings and holds.

Every test builds its own small salon (see the `salon` fixture), so the
expected answers never depend on the seed or on today's date. The search is
always for Haircut (30 min) with Priya on Tuesday 2026-12-15, who works
10:00-18:00 Denver time. The clock is always injected through `now`.
"""

from datetime import date, datetime, time, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.exc import IntegrityError

from app.availability import search_availability
from app.booking import constraint_name
from app.db.models import Booking, Business, Customer, Service, Staff, StaffService, WorkingHours

DENVER = ZoneInfo("America/Denver")
TUESDAY = date(2026, 12, 15)
# The moment every search happens, unless a test says otherwise: the day before, at noon.
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=DENVER)


def at(hour: int, minute: int = 0, day: date = TUESDAY) -> datetime:
    """A Denver moment, on Tuesday unless another day is given."""
    return datetime.combine(day, time(hour, minute), tzinfo=DENVER)


def marks(first: str, last: str) -> list[str]:
    """Every 15-minute start from first to last, inclusive: marks("11:30", "12:00")
    gives ["11:30", "11:45", "12:00"]."""
    start = datetime.strptime(first, "%H:%M")
    end = datetime.strptime(last, "%H:%M")
    out = []
    while start <= end:
        out.append(start.strftime("%H:%M"))
        start += timedelta(minutes=15)
    return out


@pytest.fixture
def salon(db):
    """One business, Priya and Sam (both do haircuts on Tuesdays), and one customer."""
    business = Business(name="Test Salon", time_zone="America/Denver")
    db.add(business)
    db.flush()

    priya = Staff(business_id=business.id, name="Priya")
    sam = Staff(business_id=business.id, name="Sam")
    haircut = Service(business_id=business.id, name="Haircut", duration_minutes=30, price_cents=4500)
    colour = Service(business_id=business.id, name="Colour", duration_minutes=90, price_cents=12000)
    customer = Customer(name="Ava", email="ava@test.example", password_hash="not-a-real-hash")
    other_customer = Customer(name="Ben", email="ben@test.example", password_hash="not-a-real-hash")
    db.add_all([priya, sam, haircut, colour, customer, other_customer])
    db.flush()

    db.add_all([
        StaffService(staff_id=priya.id, service_id=haircut.id),
        StaffService(staff_id=priya.id, service_id=colour.id),
        StaffService(staff_id=sam.id, service_id=haircut.id),
        WorkingHours(staff_id=priya.id, weekday=1, start_time=time(10), end_time=time(18)),  # Tuesday
        WorkingHours(staff_id=sam.id, weekday=1, start_time=time(9), end_time=time(17)),
    ])
    db.flush()
    return SimpleNamespace(db=db, priya=priya, sam=sam, haircut=haircut, colour=colour,
                           customer=customer, other_customer=other_customer)


def book(salon, stylist, service, hour, minute, status, hold_expires_at=None, customer=None) -> Booking:
    """Insert one booking on Tuesday, with ends_at worked out in UTC like the real code.
    Booked for Ava unless another customer is given."""
    start = at(hour, minute).astimezone(timezone.utc)
    booking = Booking(
        customer_id=(customer or salon.customer).id,
        staff_id=stylist.id,
        service_id=service.id,
        starts_at=start,
        ends_at=start + timedelta(minutes=service.duration_minutes),
        status=status,
        hold_expires_at=hold_expires_at,
        price_cents=service.price_cents,
    )
    salon.db.add(booking)
    salon.db.flush()
    return booking


def priya_haircut_starts(salon, now=NOW, window_start=None, window_end=None) -> list[str]:
    """Search for a haircut with Priya (all of Tuesday unless a window is given);
    return start times as Denver 'HH:MM'."""
    slots = search_availability(
        salon.db,
        salon.haircut.id,
        window_start=at(0) if window_start is None else window_start,
        window_end=at(0, day=TUESDAY + timedelta(days=1)) if window_end is None else window_end,
        staff_id=salon.priya.id,
        now=now,
    )
    return [s.starts_at.astimezone(DENVER).strftime("%H:%M") for s in slots]


# --- one test per booking status ----------------------------------------------

def test_no_bookings_gives_the_whole_day(salon):
    assert priya_haircut_starts(salon) == marks("10:00", "17:30")  # 31 slots


def test_confirmed_booking_blocks_and_its_end_is_offered(salon):
    book(salon, salon.priya, salon.colour, 10, 0, "confirmed")  # 10:00-11:30
    starts = priya_haircut_starts(salon)
    assert starts[0] == "11:30"  # touches the end of the Colour: allowed
    assert not set(marks("10:00", "11:15")) & set(starts)


def test_active_hold_blocks(salon):
    book(salon, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=NOW + timedelta(minutes=5))
    starts = priya_haircut_starts(salon)
    assert "12:30" in starts  # ends 13:00, touching the hold
    assert not {"12:45", "13:00", "13:15"} & set(starts)
    assert "13:30" in starts


def test_expired_hold_is_free_even_though_status_says_held(salon):
    book(salon, salon.priya, salon.haircut, 15, 0, "held", hold_expires_at=NOW - timedelta(hours=1))
    assert priya_haircut_starts(salon) == marks("10:00", "17:30")


@pytest.mark.parametrize("status", ["released", "cancelled", "expired"])
def test_finished_statuses_never_block(salon, status):
    # Runs three times, once per status: none of them should take the slot.
    book(salon, salon.priya, salon.haircut, 16, 30, status)
    assert priya_haircut_starts(salon) == marks("10:00", "17:30")


def test_booking_that_crosses_the_window_start_still_blocks(salon):
    # Colour 12:00-13:30 starts before the 13:00 window but runs into it.
    # Catches a query that only looks for bookings starting inside the window.
    book(salon, salon.priya, salon.colour, 12, 0, "confirmed")
    starts = priya_haircut_starts(salon, window_start=at(13), window_end=at(18))
    assert starts[0] == "13:30"


# --- the injected clock --------------------------------------------------------

def test_hold_counts_until_the_moment_it_expires(salon):
    expires = NOW + timedelta(minutes=5)
    book(salon, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=expires)

    assert "13:00" not in priya_haircut_starts(salon, now=expires - timedelta(minutes=1))
    # Live means expires_at > now, so at the exact moment of expiry it's free.
    assert "13:00" in priya_haircut_starts(salon, now=expires)
    assert "13:00" in priya_haircut_starts(salon, now=expires + timedelta(minutes=1))


# --- everything together, and other checks ---------------------------------------

def test_all_four_cases_together_give_22_slots(salon):
    book(salon, salon.priya, salon.colour, 10, 0, "confirmed")
    book(salon, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=NOW + timedelta(minutes=5))
    # Ben's, not Ava's: one_active_hold_per_customer allows one 'held' row per customer,
    # even an expired one (place_hold marks a customer's expired holds before adding a new one).
    book(salon, salon.priya, salon.haircut, 15, 0, "held", hold_expires_at=NOW - timedelta(hours=1),
         customer=salon.other_customer)
    book(salon, salon.priya, salon.haircut, 16, 30, "cancelled")

    starts = priya_haircut_starts(salon)
    assert starts == marks("11:30", "12:30") + marks("13:30", "17:30")
    assert len(starts) == 22  # 5 before the hold, 17 after it


def test_another_stylists_booking_does_not_block_priya(salon):
    book(salon, salon.sam, salon.haircut, 10, 0, "confirmed")
    assert priya_haircut_starts(salon)[0] == "10:00"


def test_slots_are_utc_and_last_the_whole_service(salon):
    slots = search_availability(
        salon.db, salon.haircut.id, at(10), at(11), staff_id=salon.priya.id, now=NOW
    )
    assert slots, "expected at least one slot"
    for s in slots:
        assert s.starts_at.tzinfo is timezone.utc
        assert s.ends_at - s.starts_at == timedelta(minutes=30)


# --- the no_double_booking constraint itself -------------------------------------

def test_constraint_rejects_overlapping_live_bookings(salon):
    book(salon, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=NOW + timedelta(minutes=5))
    with pytest.raises(IntegrityError) as caught:
        # A savepoint: the failed insert rolls back only to here, not the whole test.
        with salon.db.begin_nested():
            # Ben's hold, so only the overlap rule can fire (not one-hold-per-customer).
            book(salon, salon.priya, salon.haircut, 13, 15, "held", hold_expires_at=NOW + timedelta(minutes=5),
                 customer=salon.other_customer)
    assert constraint_name(caught.value) == "no_double_booking"


def test_constraint_allows_overlap_with_a_cancelled_booking(salon):
    book(salon, salon.priya, salon.haircut, 13, 0, "cancelled")
    book(salon, salon.priya, salon.haircut, 13, 0, "confirmed")  # same time: no error


def test_constraint_allows_touching_bookings(salon):
    book(salon, salon.priya, salon.haircut, 13, 0, "confirmed")  # 13:00-13:30
    book(salon, salon.priya, salon.haircut, 13, 30, "confirmed")  # 13:30-14:00: no error


def test_expired_hold_still_blocks_inserts_until_marked_expired(salon):
    # Search goes by the time, so this hold already counts as free...
    old = book(salon, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=NOW - timedelta(hours=1))
    assert "13:00" in priya_haircut_starts(salon)

    # ...but the constraint only reads the status, so a new hold over it is refused.
    # (Ben's hold, so the refusal can only come from no_double_booking.)
    with pytest.raises(IntegrityError) as caught:
        with salon.db.begin_nested():
            book(salon, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=NOW + timedelta(minutes=5),
                 customer=salon.other_customer)
    assert constraint_name(caught.value) == "no_double_booking"

    # This is why place_hold must mark the stylist's expired holds first. Once it does,
    # the same insert goes through.
    old.status = "expired"
    salon.db.flush()
    book(salon, salon.priya, salon.haircut, 13, 0, "held", hold_expires_at=NOW + timedelta(minutes=5),
         customer=salon.other_customer)


# --- the past is never offered ---------------------------------------------------

def test_slots_before_now_are_not_offered(salon):
    # Searching all of Tuesday at 14:07 on Tuesday: the morning is gone, and
    # 14:07 rounds up to the next mark.
    assert priya_haircut_starts(salon, now=at(14, 7)) == marks("14:15", "17:30")


def test_window_entirely_in_the_past_returns_nothing(salon):
    # Searching Tuesday morning from Tuesday evening.
    assert priya_haircut_starts(salon, now=at(19), window_start=at(10), window_end=at(12)) == []


def test_slot_starting_exactly_now_is_offered(salon):
    # The window becomes [now, ...), and a half-open range includes its start.
    # place_hold accepts the same slot (test_slot_starting_exactly_now_can_be_held).
    assert priya_haircut_starts(salon, now=at(14, 15))[0] == "14:15"


# --- more than one salon ----------------------------------------------------------

def test_each_salon_uses_its_own_time_zone(salon):
    """A second salon in another zone: searches work for both, each in its own zone.
    (search_availability used to read "the only business" and crashed here.)"""
    ny = Business(name="NY Salon", time_zone="America/New_York")
    salon.db.add(ny)
    salon.db.flush()
    lee = Staff(business_id=ny.id, name="Lee")
    ny_cut = Service(business_id=ny.id, name="Haircut", duration_minutes=30, price_cents=5000)
    salon.db.add_all([lee, ny_cut])
    salon.db.flush()
    salon.db.add_all([
        StaffService(staff_id=lee.id, service_id=ny_cut.id),
        WorkingHours(staff_id=lee.id, weekday=1, start_time=time(9), end_time=time(17)),
    ])
    salon.db.flush()

    new_york = ZoneInfo("America/New_York")
    ny_slots = search_availability(
        salon.db, ny_cut.id,
        window_start=datetime.combine(TUESDAY, time(0), tzinfo=new_york),
        window_end=datetime.combine(TUESDAY + timedelta(days=1), time(0), tzinfo=new_york),
        now=NOW,
    )
    assert ny_slots[0].starts_at.astimezone(new_york).strftime("%H:%M") == "09:00"
    assert priya_haircut_starts(salon)[0] == "10:00"  # the Denver salon is unaffected
