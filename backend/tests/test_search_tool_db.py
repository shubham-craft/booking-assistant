"""The search_availability tool: argument checks, the per-day time filter, the
slot cap and the result shape, on a real Postgres. No model is called.

The salon: Priya does Haircut (30 min) and works Tuesday and Wednesday 10:00-18:00;
Sam does Haircut and works Tuesday 9:00-17:00; Lee does only Colour.
now = Monday 2026-12-14 12:00 Denver.
"""

from dataclasses import replace
from datetime import datetime, time, timedelta, timezone
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy.orm import Session

from app.agent.tools import MAX_SLOTS, SEARCH_AVAILABILITY, ToolContext, run_tool
from app.availability import search_availability
from app.db.models import Booking, Business, Customer, Service, Staff, StaffService, WorkingHours

DENVER = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=DENVER)
TUESDAY = "2026-12-15"
WEDNESDAY = "2026-12-16"


@pytest.fixture
def salon(db: Session) -> SimpleNamespace:
    business = Business(name="Test Salon", time_zone="America/Denver")
    db.add(business)
    db.flush()
    priya = Staff(business_id=business.id, name="Priya")
    sam = Staff(business_id=business.id, name="Sam")
    lee = Staff(business_id=business.id, name="Lee")
    haircut = Service(business_id=business.id, name="Haircut", duration_minutes=30, price_cents=4500)
    colour = Service(business_id=business.id, name="Colour", duration_minutes=90, price_cents=12000)
    perm = Service(business_id=business.id, name="Perm", duration_minutes=120, price_cents=15000,
                   is_active=False)
    ava = Customer(name="Ava", email="ava@test.example", password_hash="not-a-real-hash")
    db.add_all([priya, sam, lee, haircut, colour, perm, ava])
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
    db.commit()  # like real data: see the shop fixture in test_tools_db.py
    ctx = ToolContext(db=db, business=business, customer_id=ava.id,
                      conversation_id="conv-1", tool_call_id="call-1", now=NOW)
    return SimpleNamespace(ctx=ctx, db=db, business=business, priya=priya, sam=sam, lee=lee,
                           haircut=haircut, colour=colour, perm=perm, ava=ava)


def search(ctx: ToolContext, **args):
    return run_tool("search_availability", args, ctx)


def times(result):
    return [(slot["stylist"], slot["label"]) for slot in result["slots"]]


# --- results --------------------------------------------------------------------

def test_one_day_is_earliest_first_capped_with_a_note(salon):
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY)
    # Sam 9:00-16:30 (31 starts) + Priya 10:00-17:30 (31 starts)
    assert result["total_found"] == 62
    assert len(result["slots"]) == MAX_SLOTS
    assert "first 20 of 62. Free times from 2026-12-15T11:45 on" in result["note"]  # 20th shown
    assert result["slots"][-1]["starts_at"] == "2026-12-15T11:45"
    assert "not taken" in result["note"]
    assert result["slots"][0] == {"staff_id": salon.sam.id, "stylist": "Sam",
                                  "starts_at": "2026-12-15T09:00", "label": "Tue Dec 15, 9:00 AM"}
    assert result["service"] == "Haircut" and result["duration_minutes"] == 30


def test_after_5_keeps_only_late_starts(salon):
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
                    earliest_start="17:00")
    assert times(result) == [("Priya", "Tue Dec 15, 5:00 PM"), ("Priya", "Tue Dec 15, 5:15 PM"),
                             ("Priya", "Tue Dec 15, 5:30 PM")]
    assert "note" not in result


def test_latest_start_is_inclusive(salon):
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
                    latest_start="09:15")
    assert times(result) == [("Sam", "Tue Dec 15, 9:00 AM"), ("Sam", "Tue Dec 15, 9:15 AM")]


def test_time_limits_apply_to_every_day_in_the_range(salon):
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
                    date_to=WEDNESDAY, earliest_start="17:00")
    labels = [label for _, label in times(result)]
    assert labels == ["Tue Dec 15, 5:00 PM", "Tue Dec 15, 5:15 PM", "Tue Dec 15, 5:30 PM",
                      "Wed Dec 16, 5:00 PM", "Wed Dec 16, 5:15 PM", "Wed Dec 16, 5:30 PM"]


def test_staff_filter(salon):
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
                    staff_id=salon.priya.id, latest_start="10:15")
    assert times(result) == [("Priya", "Tue Dec 15, 10:00 AM"), ("Priya", "Tue Dec 15, 10:15 AM")]


def test_booked_time_is_not_offered(salon):
    start = datetime(2026, 12, 15, 17, 0, tzinfo=DENVER).astimezone(timezone.utc)
    salon.db.add(Booking(customer_id=salon.ava.id, staff_id=salon.priya.id,
                         service_id=salon.haircut.id, starts_at=start,
                         ends_at=start + timedelta(minutes=30), status="confirmed",
                         price_cents=4500))
    salon.db.commit()
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
                    earliest_start="17:00")
    assert times(result) == [("Priya", "Tue Dec 15, 5:30 PM")]  # 5:00 booked, 5:15 overlaps it


def test_nothing_free_is_an_empty_list_not_an_error(salon):
    result = search(salon.ctx, service_id=salon.haircut.id, date_from="2026-12-20")  # Sunday
    assert result["slots"] == [] and result["total_found"] == 0
    assert "error" not in result


def test_earlier_times_today_are_hidden(salon):
    tuesday_noon = replace(salon.ctx, now=datetime(2026, 12, 15, 12, 7, tzinfo=DENVER))
    result = search(tuesday_noon, service_id=salon.haircut.id, date_from=TUESDAY)
    assert times(result)[:2] == [("Priya", "Tue Dec 15, 12:15 PM"), ("Sam", "Tue Dec 15, 12:15 PM")]


def test_dates_used_are_salon_local_not_utc(salon):
    # 05:00 UTC Tuesday is still Monday evening in Denver, so Monday isn't "the past".
    late = replace(salon.ctx, now=datetime(2026, 12, 15, 5, 0, tzinfo=timezone.utc))
    assert "error" not in search(late, service_id=salon.haircut.id, date_from="2026-12-14")


def test_same_local_time_across_a_dst_change(salon):
    # US clocks go forward on Sunday March 14, 2027. Sam starts at 9:00 AM local on
    # both Tuesdays, which are different hours in UTC (MST -7, then MDT -6).
    before = search(salon.ctx, service_id=salon.haircut.id, date_from="2027-03-09",
                    staff_id=salon.sam.id, latest_start="09:00")
    after = search(salon.ctx, service_id=salon.haircut.id, date_from="2027-03-16",
                   staff_id=salon.sam.id, latest_start="09:00")
    assert before["slots"][0]["starts_at"] == "2027-03-09T09:00"
    assert after["slots"][0]["starts_at"] == "2027-03-16T09:00"

    def first_utc_hour(day: int) -> int:
        slots = search_availability(
            salon.db, salon.haircut.id,
            datetime(2027, 3, day, 0, 0, tzinfo=DENVER), datetime(2027, 3, day + 1, 0, 0, tzinfo=DENVER),
            staff_id=salon.sam.id, now=NOW)
        return slots[0].starts_at.astimezone(timezone.utc).hour

    assert (first_utc_hour(9), first_utc_hour(16)) == (16, 15)


def test_a_second_salon_does_not_break_search(salon):
    other = Business(name="Other Salon", time_zone="America/New_York")
    salon.db.add(other)
    salon.db.commit()
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
                    earliest_start="17:00")
    assert "error" not in result and result["total_found"] == 3


# --- mistakes the model must fix (invalid_arguments) ----------------------------------

@pytest.mark.parametrize("args, says", [
    ({"date_from": TUESDAY}, "service_id"),                                   # missing
    ({"service_id": "{haircut}", "date_from": "next tuesday"}, "date_from"),  # not a date
    ({"service_id": "{haircut}", "date_from": TUESDAY, "date_to": "2026-12-14"}, "before date_from"),
    ({"service_id": "{haircut}", "date_from": TUESDAY, "date_to": "2026-12-29"}, "14 days"),
    ({"service_id": "{haircut}", "date_from": TUESDAY, "earliest_start": "17:00",
      "latest_start": "09:00"}, "before earliest_start"),
    ({"service_id": "{haircut}", "date_from": TUESDAY, "earliest_start": "5pm"}, "earliest_start"),
    ({"service_id": "{haircut}", "date_from": TUESDAY, "earliest_start": "17:00:00+05:00"},
     "earliest_start"),                                                       # an offset
    ({"service_id": "{haircut}", "date_from": TUESDAY, "latest_start": "9:00"}, "latest_start"),
    ({"service_id": "{haircut}", "date_from": TUESDAY, "customer_id": 1}, "customer_id"),  # extra
    ({"service_id": "{haircut}", "date_from": "2026-12-13"}, "in the past"),
    ({"service_id": "{haircut}", "date_to": WEDNESDAY}, "date_to needs a date_from"),
    ({"service_id": 999999, "date_from": TUESDAY}, "unknown service_id"),
    ({"service_id": "{perm}", "date_from": TUESDAY}, "unknown service_id"),   # inactive
    ({"service_id": "{haircut}", "date_from": TUESDAY, "staff_id": 999999}, "unknown staff_id"),
    ({"service_id": "{haircut}", "date_from": TUESDAY, "staff_id": "{lee}"},
     "Lee doesn't offer Haircut"),
])
def test_bad_arguments_come_back_for_the_model_to_fix(salon, args, says):
    ids = {"{haircut}": salon.haircut.id, "{perm}": salon.perm.id, "{lee}": salon.lee.id}
    args = {k: ids.get(v, v) if isinstance(v, str) else v for k, v in args.items()}
    result = search(salon.ctx, **args)
    assert result["error"] == "invalid_arguments"
    assert says in result["message"]


def test_no_day_searches_today_and_the_next_six_days(salon):
    # "Any haircut slots?": the model leaves out both dates. Monday Dec 14 to
    # Sunday Dec 20, so Tuesday and Wednesday's slots are found, not only
    # today's (nobody works Mondays here, which used to give an empty answer).
    result = search(salon.ctx, service_id=salon.haircut.id)
    assert "error" not in result
    assert result["searched"] == "2026-12-14 to 2026-12-20"
    assert result["total_found"] > 0
    assert {slot["starts_at"][:10] for slot in result["slots"]} <= {TUESDAY, WEDNESDAY}


def test_fourteen_days_is_allowed(salon):
    result = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
                    date_to="2026-12-28")
    assert "error" not in result


def test_another_salons_service_and_stylist_look_unknown(salon):
    other = Business(name="Other Salon", time_zone="America/Denver")
    salon.db.add(other)
    salon.db.flush()
    their_service = Service(business_id=other.id, name="Beard trim", duration_minutes=15,
                            price_cents=2000)
    their_stylist = Staff(business_id=other.id, name="Zed")
    salon.db.add_all([their_service, their_stylist])
    salon.db.commit()
    a = search(salon.ctx, service_id=their_service.id, date_from=TUESDAY)
    b = search(salon.ctx, service_id=salon.haircut.id, date_from=TUESDAY,
               staff_id=their_stylist.id)
    assert a["error"] == b["error"] == "invalid_arguments"
    assert "unknown service_id" in a["message"] and "unknown staff_id" in b["message"]


# --- what the model is shown ------------------------------------------------------

def _keys(node) -> set[str]:
    """Every key anywhere in a nested dict/list."""
    # Property names count as keys too, so an argument named "title" or "default" would trip the check below.
    if isinstance(node, dict):
        return set(node) | {k for v in node.values() for k in _keys(v)}
    if isinstance(node, list):
        return {k for v in node for k in _keys(v)}
    return set()


def test_schema_is_plain_json_schema():
    schema = SEARCH_AVAILABILITY.parameters
    assert schema is not None
    assert not _keys(schema) & {"anyOf", "title", "default"}
    assert schema["required"] == ["service_id"]     # no dates: the next 7 days
    assert schema["additionalProperties"] is False
    assert "description" not in schema  # no Pydantic docstring leaking to the model
    assert all("description" in p for p in schema["properties"].values())
    assert "pattern" in schema["properties"]["earliest_start"]
