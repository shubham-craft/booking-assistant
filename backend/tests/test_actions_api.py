"""POST /holds and the actions on a booking (confirm, cancel, release), through
real HTTP requests. The salon and helpers are the ones in test_read_api.py:
Priya does Haircut Tue and Wed 10:00-18:00, Sam does Haircut Tue 9:00-17:00,
Lee does only Colour. now = Monday 2026-12-14 12:00 Denver; the cancel cutoff
is 24 hours, so Tuesday is too late to cancel and Wednesday isn't.
"""

from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, func, select

from app.api.deps import get_now
from app.catalog import parse_local
from app.db.models import Booking, StaffService
from app.main import app
from test_read_api import DENVER, NOW, booking, client, log_in, salon  # noqa: F401  (fixtures)

TUESDAY_10 = "2026-12-15T10:00"     # Priya or Sam
WEDNESDAY_10 = "2026-12-16T10:00"   # Priya only


def hold(client, salon, starts_at=TUESDAY_10, staff=None, key="key-1", **extra):
    body = {"service_id": salon.haircut.id, "staff_id": (staff or salon.priya).id,
            "starts_at": starts_at, **extra}
    headers = {"Idempotency-Key": key} if key else {}
    return client.post("/holds", json=body, headers=headers)


def count_bookings(db) -> int:
    return db.scalar(select(func.count()).select_from(Booking))


@pytest.fixture
def ava(client, salon):
    log_in(client, salon.db, salon.ava)
    return salon.ava


# --- parse_local: text back to a moment ---------------------------------------------

def test_parse_local_attaches_the_salon_zone():
    assert parse_local("2026-12-15T10:00", DENVER) == datetime(2026, 12, 15, 17, 0, tzinfo=timezone.utc)
    assert parse_local("2027-03-16T10:00", DENVER) == datetime(2027, 3, 16, 16, 0, tzinfo=timezone.utc)


@pytest.mark.parametrize("text, says", [
    ("2026-12-15T10:00:00-07:00", "no offset"),
    ("2026-12-15T10:00:00", "no offset"),           # seconds
    ("Tue 10:00 AM", "no offset"),
    ("2026-02-30T10:00", "not a real date"),
    ("2027-03-14T02:30", "doesn't exist"),          # spring forward: 2:00 jumps to 3:00
    ("2027-11-07T01:30", "happens twice"),          # fall back: 1:00 to 2:00 runs twice
])
def test_parse_local_refuses_what_it_cant_read_exactly(text, says):
    with pytest.raises(ValueError, match=says):
        parse_local(text, DENVER)


def test_the_hours_next_to_a_clock_change_are_fine():
    assert parse_local("2027-03-14T03:00", DENVER).utcoffset() == timedelta(hours=-6)
    assert parse_local("2027-11-07T00:59", DENVER).utcoffset() == timedelta(hours=-6)
    assert parse_local("2027-11-07T02:00", DENVER).utcoffset() == timedelta(hours=-7)


# --- POST /holds ---------------------------------------------------------------------

def test_a_hold_is_made_for_the_logged_in_customer(client, salon, ava):
    response = hold(client, salon)
    assert response.status_code == 201
    body = response.json()
    assert body == {"id": body["id"], "service": "Haircut", "stylist": "Priya",
                    "starts_at": TUESDAY_10, "ends_at": "2026-12-15T10:30",
                    "status": "held", "price": "$45.00",
                    "hold_expires_at": "2026-12-14T12:05", "hold_seconds_left": 300}
    row = salon.db.get(Booking, body["id"])
    assert row.customer_id == ava.id            # from the cookie: the body can't say
    assert row.starts_at == datetime(2026, 12, 15, 10, 0, tzinfo=DENVER)


def test_a_hold_needs_a_login(client, salon):
    response = hold(client, salon)
    assert response.status_code == 401
    assert count_bookings(salon.db) == 0


@pytest.mark.parametrize("key", [None, "", "x" * 201])
def test_a_hold_needs_a_usable_idempotency_key(client, salon, ava, key):
    # Missing, empty or too long: one 400, one code.
    response = client.post(
        "/holds", headers={} if key is None else {"Idempotency-Key": key},
        json={"service_id": salon.haircut.id, "staff_id": salon.priya.id,
              "starts_at": TUESDAY_10})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_idempotency_key"
    assert count_bookings(salon.db) == 0


def test_a_retry_with_the_same_key_gets_the_same_hold(client, salon, ava):
    first = hold(client, salon).json()
    again = hold(client, salon)                 # a double click, or a retry on a weak signal
    assert again.status_code == 201
    assert again.json()["id"] == first["id"]
    assert count_bookings(salon.db) == 1


def test_a_retry_after_confirming_reports_the_booking_as_it_is_now(client, salon, ava):
    first = hold(client, salon).json()
    client.post(f"/bookings/{first['id']}/confirm")
    again = hold(client, salon).json()
    assert (again["id"], again["status"], again["hold_seconds_left"]) == (first["id"], "confirmed", None)


def test_a_retry_after_the_five_minutes_reports_the_hold_as_expired(client, salon, ava):
    # The row still says 'held' (no cleanup job yet), but the hold is over.
    first = hold(client, salon).json()
    app.dependency_overrides[get_now] = lambda: NOW + timedelta(minutes=6)
    again = hold(client, salon).json()
    assert (again["id"], again["status"]) == (first["id"], "expired")
    assert again["hold_expires_at"] is None and again["hold_seconds_left"] is None


def test_a_retry_after_a_release_reports_released(client, salon, ava):
    first = hold(client, salon).json()
    client.post(f"/bookings/{first['id']}/release")
    again = hold(client, salon)
    assert (again.status_code, again.json()["id"], again.json()["status"]) == (
        201, first["id"], "released")


@pytest.mark.parametrize("change", ["deactivate the stylist", "retire the service", "unlink"])
def test_a_retry_gets_its_hold_back_even_after_the_salon_changed(client, salon, ava, change):
    # The 404 checks are skipped on a retry (booking.already_answered).
    first = hold(client, salon).json()
    if change == "deactivate the stylist":
        salon.priya.is_active = False
    elif change == "retire the service":
        salon.haircut.is_active = False
    else:
        salon.db.execute(delete(StaffService).where(StaffService.staff_id == salon.priya.id))
    salon.db.commit()
    again = hold(client, salon)
    assert (again.status_code, again.json()["id"]) == (201, first["id"])
    # A new key still gets the 404: only retries skip the checks.
    assert hold(client, salon, key="key-2").status_code == 404


def test_the_same_key_for_a_different_slot_is_refused(client, salon, ava):
    hold(client, salon)
    response = hold(client, salon, starts_at=WEDNESDAY_10)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "idempotency_key_reused"


@pytest.mark.parametrize("starts_at, says", [
    ("2026-12-15T10:00:00-07:00", "no offset"),     # an offset is refused, not converted
    ("Tue 10:00 AM", "no offset"),
    ("2026-02-30T10:00", "not a real date"),
    ("2027-11-07T01:30", "happens twice"),
    ("2027-03-14T02:30", "doesn't exist"),
])
def test_a_time_the_server_cant_read_exactly_is_a_400(client, salon, ava, starts_at, says):
    response = hold(client, salon, starts_at=starts_at)
    assert response.status_code == 400
    assert says in response.json()["error"]["message"]
    assert count_bookings(salon.db) == 0


def test_a_customer_id_in_the_body_is_refused(client, salon, ava):
    response = hold(client, salon, customer_id=salon.ben.id)
    assert response.status_code == 400
    assert response.json()["error"]["message"].startswith("customer_id")


@pytest.mark.parametrize("which, says", [
    ("service", "No such service."),
    ("stylist", "No such stylist for this service."),
])
def test_another_service_or_stylist_is_a_404(client, salon, ava, which, says):
    if which == "service":
        response = client.post("/holds", headers={"Idempotency-Key": "k"}, json={
            "service_id": salon.perm.id, "staff_id": salon.priya.id, "starts_at": TUESDAY_10})
    else:
        response = hold(client, salon, staff=salon.lee)       # Lee doesn't cut hair
    assert response.status_code == 404
    assert response.json()["error"]["message"] == says


def test_a_taken_slot_is_a_409(client, salon, ava):
    booking(salon, salon.ben, "confirmed", 15, 10)            # Ben has Priya at 10:00
    salon.db.commit()
    response = hold(client, salon)
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "slot_unavailable"


def test_a_time_in_the_past_is_a_409(client, salon, ava):
    response = hold(client, salon, starts_at="2026-12-14T09:00")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "slot_unavailable"


def test_a_second_hold_names_the_first(client, salon, ava):
    first = hold(client, salon).json()
    response = hold(client, salon, starts_at=WEDNESDAY_10, key="key-2")
    assert response.status_code == 409
    error = response.json()["error"]
    assert error["code"] == "active_hold_exists"
    assert f"booking {first['id']}, {TUESDAY_10}" in error["message"]


def test_a_hold_after_the_clocks_change_is_at_the_salons_10(client, salon, ava):
    body = hold(client, salon, starts_at="2027-03-16T10:00").json()
    assert body["starts_at"] == "2027-03-16T10:00"
    assert salon.db.get(Booking, body["id"]).starts_at == datetime(2027, 3, 16, 16, 0,
                                                                   tzinfo=timezone.utc)


# --- confirm -------------------------------------------------------------------------

def test_confirm_turns_the_hold_into_a_booking(client, salon, ava):
    held = hold(client, salon).json()
    response = client.post(f"/bookings/{held['id']}/confirm")
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["hold_expires_at"], body["hold_seconds_left"]) == ("confirmed", None, None)
    again = client.post(f"/bookings/{held['id']}/confirm")    # a double click
    assert (again.status_code, again.json()["status"]) == (200, "confirmed")


def test_confirm_after_the_five_minutes_is_a_409(client, salon, ava):
    held = hold(client, salon).json()
    app.dependency_overrides[get_now] = lambda: NOW + timedelta(minutes=5)   # exactly at expiry
    response = client.post(f"/bookings/{held['id']}/confirm")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "hold_expired"


@pytest.mark.parametrize("action", ["confirm", "cancel", "release"])
def test_someone_elses_booking_is_a_404_like_a_missing_one(client, salon, ava, action):
    bens = booking(salon, salon.ben, "held", 15, 11, hold_ends=NOW + timedelta(minutes=5))
    salon.db.commit()
    theirs = client.post(f"/bookings/{bens.id}/{action}")
    missing = client.post(f"/bookings/999999/{action}")
    assert theirs.status_code == missing.status_code == 404
    assert theirs.json()["error"]["code"] == missing.json()["error"]["code"] == "booking_not_found"
    salon.db.refresh(bens)
    assert bens.status == "held"                              # untouched


@pytest.mark.parametrize("action", ["confirm", "cancel", "release"])
def test_actions_need_a_login(client, salon, action):
    assert client.post(f"/bookings/1/{action}").status_code == 401


# --- cancel --------------------------------------------------------------------------

@pytest.mark.parametrize("status", ["released", "cancelled", "expired"])
def test_only_a_held_booking_can_be_confirmed(client, salon, ava, status):
    row = booking(salon, ava, status, 16, 10, hold_ends=NOW - timedelta(minutes=1))
    salon.db.commit()
    response = client.post(f"/bookings/{row.id}/confirm")
    assert response.status_code == 409
    assert response.json()["error"]["code"] in {"booking_not_changeable", "hold_expired"}


def test_cancel_a_booking_more_than_24_hours_away(client, salon, ava):
    wednesday = booking(salon, ava, "confirmed", 16, 10)
    salon.db.commit()
    response = client.post(f"/bookings/{wednesday.id}/cancel")
    assert (response.status_code, response.json()["status"]) == (200, "cancelled")
    again = client.post(f"/bookings/{wednesday.id}/cancel")
    assert (again.status_code, again.json()["status"]) == (200, "cancelled")
    # The slot is free again.
    assert hold(client, salon, starts_at=WEDNESDAY_10).status_code == 201


def test_cancel_inside_the_cutoff_is_a_409(client, salon, ava):
    tuesday = booking(salon, ava, "confirmed", 15, 10)        # 22 hours away
    salon.db.commit()
    response = client.post(f"/bookings/{tuesday.id}/cancel")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "too_late_to_cancel"


def test_cancel_is_not_for_holds(client, salon, ava):
    held = hold(client, salon).json()
    response = client.post(f"/bookings/{held['id']}/cancel")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "booking_not_changeable"


# --- release -------------------------------------------------------------------------

def test_release_gives_the_hold_up_so_another_can_be_made(client, salon, ava):
    held = hold(client, salon).json()
    response = client.post(f"/bookings/{held['id']}/release")
    assert (response.status_code, response.json()["status"]) == (200, "released")
    assert client.post(f"/bookings/{held['id']}/release").status_code == 200   # twice is fine
    assert hold(client, salon, starts_at=WEDNESDAY_10, key="key-2").status_code == 201


def test_releasing_a_hold_the_cleanup_already_expired_says_expired(client, salon, ava):
    # The page gets a 200 for both, but the status says which: "released" when
    # we gave it up, "expired" when its time ran out first.
    row = booking(salon, ava, "expired", 15, 10, hold_ends=NOW - timedelta(minutes=1))
    salon.db.commit()
    response = client.post(f"/bookings/{row.id}/release")
    assert (response.status_code, response.json()["status"]) == (200, "expired")


def test_release_is_not_for_confirmed_bookings(client, salon, ava):
    held = hold(client, salon).json()
    client.post(f"/bookings/{held['id']}/confirm")
    response = client.post(f"/bookings/{held['id']}/release")
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "booking_not_changeable"


def test_releasing_a_hold_that_ran_out_still_works(client, salon, ava):
    # The row still says 'held' (no cleanup job yet), so release marks it
    # released: either way the slot is free, and the page gets a 200.
    held = hold(client, salon).json()
    app.dependency_overrides[get_now] = lambda: NOW + timedelta(minutes=6)
    response = client.post(f"/bookings/{held['id']}/release")
    assert response.status_code == 200
    body = response.json()
    assert (body["status"], body["hold_seconds_left"]) == ("released", None)
