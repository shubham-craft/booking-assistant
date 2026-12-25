"""GET /services, GET /availability and GET /me/bookings, through real HTTP requests.

The salon (as in test_search_tool_db.py): Priya does Haircut (30 min) and works
Tuesday and Wednesday 10:00-18:00; Sam does Haircut and works Tuesday 9:00-17:00;
Lee does only Colour. Perm is retired.
now = Monday 2026-12-14 12:00 Denver. Nobody works Mondays.
"""

from collections.abc import Iterator
from datetime import datetime, time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.agent.tools import ToolContext, run_tool
from app.api.deps import SESSION_COOKIE, current_business, get_now
from app.auth import start_session
from app.db.models import Booking, Business, Customer, Service, Staff, StaffService, WorkingHours
from app.db.session import get_db
from app.main import app

DENVER = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=DENVER)


@pytest.fixture
def salon(db: Session) -> SimpleNamespace:
    business = Business(name="Test Salon", time_zone="America/Denver")
    db.add(business)
    db.flush()
    priya = Staff(business_id=business.id, name="Priya")
    sam = Staff(business_id=business.id, name="Sam")
    lee = Staff(business_id=business.id, name="Lee")
    haircut = Service(business_id=business.id, name="Haircut", duration_minutes=30, price_cents=4500)
    colour = Service(business_id=business.id, name="Colour", duration_minutes=90, price_cents=12050)
    perm = Service(business_id=business.id, name="Perm", duration_minutes=120, price_cents=15000,
                   is_active=False)
    ava = Customer(name="Ava", email="ava@test.example", password_hash="not-a-real-hash")
    ben = Customer(name="Ben", email="ben@test.example", password_hash="not-a-real-hash")
    db.add_all([priya, sam, lee, haircut, colour, perm, ava, ben])
    db.flush()
    db.add_all([
        StaffService(staff_id=priya.id, service_id=haircut.id),
        StaffService(staff_id=sam.id, service_id=haircut.id),
        StaffService(staff_id=lee.id, service_id=colour.id),
        WorkingHours(staff_id=priya.id, weekday=1, start_time=time(10), end_time=time(18)),
        WorkingHours(staff_id=priya.id, weekday=2, start_time=time(10), end_time=time(18)),
        WorkingHours(staff_id=sam.id, weekday=1, start_time=time(9), end_time=time(17)),
        WorkingHours(staff_id=lee.id, weekday=1, start_time=time(9), end_time=time(17)),
    ])
    db.commit()
    return SimpleNamespace(db=db, business=business, priya=priya, sam=sam, lee=lee,
                           haircut=haircut, colour=colour, perm=perm, ava=ava, ben=ben)


@pytest.fixture
def client(db: Session) -> Iterator[TestClient]:
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_now] = lambda: NOW
    with TestClient(app, base_url="https://testserver") as c:
        yield c
    app.dependency_overrides.clear()


def log_in(client: TestClient, db: Session, customer: Customer) -> None:
    """Log in without the password step: auth has its own tests."""
    client.cookies.set(SESSION_COOKIE, start_session(db, customer.id, NOW))


# --- GET /services --------------------------------------------------------------------

def test_services_lists_the_active_menu_without_a_login(client, salon):
    response = client.get("/services")
    assert response.status_code == 200
    assert response.json() == {"services": [
        {"id": salon.colour.id, "name": "Colour", "duration_minutes": 90,
         "price_cents": 12050, "price": "$120.50"},
        {"id": salon.haircut.id, "name": "Haircut", "duration_minutes": 30,
         "price_cents": 4500, "price": "$45.00"},
    ]}                                           # by name; Perm is retired


def services_status() -> tuple[int, str]:
    with TestClient(app, base_url="https://testserver", raise_server_exceptions=False) as c:
        response = c.get("/services")
    return response.status_code, response.json()["error"]["code"]


def test_two_salons_is_a_setup_error(client, salon, db):
    db.add(Business(name="Second Salon", time_zone="America/Denver"))
    db.commit()
    assert services_status() == (500, "internal_error")


def test_no_salon_is_a_setup_error(client):
    assert services_status() == (500, "internal_error")    # no salon fixture: zero rows


# --- GET /availability ------------------------------------------------------------------

def test_no_dates_searches_the_next_seven_days(client, salon):
    response = client.get("/availability", params={"service_id": salon.haircut.id})
    assert response.status_code == 200
    body = response.json()
    assert (body["date_from"], body["date_to"]) == ("2026-12-14", "2026-12-20")
    assert body["service"]["name"] == "Haircut"
    days = {slot["starts_at"][:10] for slot in body["slots"]}
    assert days == {"2026-12-15", "2026-12-16"}  # Tuesday and Wednesday, not "nothing today"
    first = body["slots"][0]
    assert first == {"staff_id": salon.sam.id, "stylist": "Sam",
                     "starts_at": "2026-12-15T09:00",     # salon time, no offset (CLAUDE.md)
                     "ends_at": "2026-12-15T09:30"}


def test_one_day_and_one_stylist(client, salon):
    response = client.get("/availability", params={
        "service_id": salon.haircut.id, "date_from": "2026-12-16", "staff_id": salon.priya.id})
    body = response.json()
    assert (body["date_from"], body["date_to"]) == ("2026-12-16", "2026-12-16")
    assert {slot["stylist"] for slot in body["slots"]} == {"Priya"}
    assert body["slots"][0]["starts_at"] == "2026-12-16T10:00"
    assert body["slots"][-1]["starts_at"] == "2026-12-16T17:30"


def test_the_page_and_the_chat_see_the_same_slots(client, salon):
    page = client.get("/availability", params={"service_id": salon.haircut.id}).json()
    ctx = ToolContext(db=salon.db, business=salon.business, customer_id=salon.ava.id,
                      conversation_id="conv-1", tool_call_id="call-1", now=NOW)
    chat = run_tool("search_availability", {"service_id": salon.haircut.id}, ctx)
    assert chat["total_found"] == len(page["slots"])
    assert [(s["staff_id"], s["starts_at"]) for s in chat["slots"]] == [
        (s["staff_id"], s["starts_at"]) for s in page["slots"][:len(chat["slots"])]]


def test_times_after_daylight_saving_starts_are_still_salon_time(client, salon):
    # Clocks go forward on Sunday March 14, 2027. Priya still starts at 10:00
    # on Tuesday March 16: only the offset to UTC changed. A fixed -7 offset
    # would show 11:00.
    body = client.get("/availability", params={
        "service_id": salon.haircut.id, "date_from": "2027-03-16",
        "staff_id": salon.priya.id}).json()
    assert body["slots"][0]["starts_at"] == "2027-03-16T10:00"
    assert body["slots"][-1]["starts_at"] == "2027-03-16T17:30"


@pytest.mark.parametrize("params, status, says", [
    ({}, 400, "service_id: Field required"),
    ({"service_id": "{haircut}", "date_from": "next tuesday"}, 400, "date_from"),
    ({"service_id": "{haircut}", "date_from": "2026-12-16", "date_to": "2026-12-15"}, 400,
     "date_to is before date_from"),
    ({"service_id": "{haircut}", "date_from": "2026-12-15", "date_to": "2026-12-29"}, 400,
     "at most 14 days"),
    ({"service_id": "{haircut}", "date_from": "2026-12-13"}, 400, "in the past"),
    ({"service_id": "{haircut}", "date_to": "2026-12-16"}, 400, "date_to needs a date_from"),
    ({"service_id": 999999}, 404, "No such service."),
    ({"service_id": "{perm}"}, 404, "No such service."),                  # retired
    ({"service_id": "{haircut}", "staff_id": "{lee}"}, 404, "No such stylist for this service."),
    ({"service_id": "{haircut}", "staff_id": 999999}, 404, "No such stylist for this service."),
])
def test_availability_mistakes(client, salon, params, status, says):
    ids = {"{haircut}": salon.haircut.id, "{perm}": salon.perm.id, "{lee}": salon.lee.id}
    params = {k: ids.get(v, v) if isinstance(v, str) else v for k, v in params.items()}
    response = client.get("/availability", params=params)
    assert response.status_code == status
    error = response.json()["error"]
    assert error["code"] == ("invalid_request" if status == 400 else "not_found")
    assert says in error["message"]


# --- GET /me/bookings -------------------------------------------------------------------

def booking(salon, customer, status, day, hour, *, hold_ends=None, staff=None) -> Booking:
    starts = datetime(2026, 12, day, hour, 0, tzinfo=DENVER)
    row = Booking(customer_id=customer.id, staff_id=(staff or salon.priya).id,
                  service_id=salon.haircut.id, starts_at=starts,
                  ends_at=starts + timedelta(minutes=30), status=status,
                  hold_expires_at=hold_ends, price_cents=4500)
    salon.db.add(row)
    return row


def test_my_bookings_needs_a_login(client, salon):
    response = client.get("/me/bookings")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "not_logged_in"


def test_my_bookings_shows_only_mine_and_only_real_ones(client, salon):
    later = booking(salon, salon.ava, "confirmed", 16, 11)
    held = booking(salon, salon.ava, "held", 15, 10,
                   hold_ends=NOW + timedelta(minutes=4, seconds=40))   # placed at 11:59:40
    cancelled = booking(salon, salon.ava, "cancelled", 15, 12)
    booking(salon, salon.ava, "expired", 15, 14, hold_ends=NOW - timedelta(hours=1))
    booking(salon, salon.ava, "released", 15, 15, hold_ends=NOW - timedelta(hours=1))
    booking(salon, salon.ben, "confirmed", 15, 11, staff=salon.sam)                 # Ben's
    salon.db.commit()
    log_in(client, salon.db, salon.ava)

    response = client.get("/me/bookings")
    assert response.status_code == 200
    rows = response.json()["bookings"]
    assert [(r["id"], r["status"]) for r in rows] == [
        (held.id, "held"), (cancelled.id, "cancelled"), (later.id, "confirmed")]  # by start time
    assert rows[0] == {
        "id": held.id, "service": "Haircut", "stylist": "Priya",
        "starts_at": "2026-12-15T10:00", "ends_at": "2026-12-15T10:30",
        "status": "held", "price": "$45.00",
        "hold_expires_at": "2026-12-14T12:04",       # the label, rounded down
        "hold_seconds_left": 280,                    # for a countdown: 4 min 40 s
    }
    assert rows[2]["hold_expires_at"] is None and rows[2]["hold_seconds_left"] is None


def test_my_bookings_leaves_out_past_ones_and_shows_them_in_salon_time(client, salon):
    booking(salon, salon.ava, "confirmed", 14, 9)                 # this morning: over
    summer = datetime(2027, 3, 16, 10, 0, tzinfo=DENVER)           # after the clocks change
    salon.db.add(Booking(customer_id=salon.ava.id, staff_id=salon.priya.id,
                         service_id=salon.haircut.id, starts_at=summer,
                         ends_at=summer + timedelta(minutes=30), status="confirmed",
                         price_cents=4500))
    salon.db.commit()
    log_in(client, salon.db, salon.ava)
    rows = client.get("/me/bookings").json()["bookings"]
    assert [(r["starts_at"], r["ends_at"]) for r in rows] == [("2027-03-16T10:00", "2027-03-16T10:30")]


def test_my_bookings_leaves_out_another_salons_bookings(client, salon, db):
    other = Business(name="Other Salon", time_zone="America/Denver")
    db.add(other)
    db.flush()
    stylist = Staff(business_id=other.id, name="Kim")
    service = Service(business_id=other.id, name="Trim", duration_minutes=30, price_cents=3000)
    db.add_all([stylist, service])
    db.flush()
    starts = datetime(2026, 12, 15, 10, 0, tzinfo=DENVER)
    db.add(Booking(customer_id=salon.ava.id, staff_id=stylist.id, service_id=service.id,
                   starts_at=starts, ends_at=starts + timedelta(minutes=30),
                   status="confirmed", price_cents=3000))
    db.commit()
    app.dependency_overrides[current_business] = lambda: salon.business   # two salons now
    log_in(client, db, salon.ava)
    assert client.get("/me/bookings").json() == {"bookings": []}


def test_a_hold_that_ran_out_is_left_out_before_the_cleanup_marks_it(client, salon):
    # Still 'held' in the table (only one held row per customer is allowed, so
    # this is its own test), but its five minutes ended a minute ago.
    booking(salon, salon.ava, "held", 15, 13, hold_ends=NOW - timedelta(minutes=1))
    salon.db.commit()
    log_in(client, salon.db, salon.ava)
    assert client.get("/me/bookings").json() == {"bookings": []}


def test_a_customer_id_in_the_query_is_ignored(client, salon):
    booking(salon, salon.ben, "confirmed", 15, 11)
    salon.db.commit()
    log_in(client, salon.db, salon.ava)
    response = client.get("/me/bookings", params={"customer_id": salon.ben.id})
    assert response.json() == {"bookings": []}           # still Ava's, and she has none
