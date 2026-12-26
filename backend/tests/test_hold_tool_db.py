"""The hold_slot and release_hold tools, on a real Postgres. No model is called:
these tests play the model's part by calling run_tool with what it would send.

The salon: Sam does Haircut (30 min, $45) and works Tuesday 17:00-18:00; Lee does
only Colour. now = Monday 2026-12-14 12:00 Denver; holds last 5 minutes.
"""

from dataclasses import replace
from datetime import datetime, time, timedelta
from types import SimpleNamespace
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import delete, select, text
from sqlalchemy.orm import Session

from app.agent import tools
from app.agent.tools import (
    HOLD_SLOT, RELEASE_HOLD, TOOLS, ToolContext, hold_key, live_hold_id, recover_tool, run_tool,
)
from app.booking import ActiveHoldExists, SlotTaken, confirm_booking
from app.db.models import (
    Booking, Business, Customer, IdempotencyKey, Service, Staff, StaffService, WorkingHours,
)

DENVER = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=DENVER)
SLOT = "2026-12-15T17:30"          # Tue Dec 15, 5:30 PM, as search_availability returns it


@pytest.fixture
def salon(db: Session) -> SimpleNamespace:
    business = Business(name="Test Salon", time_zone="America/Denver")
    db.add(business)
    db.flush()
    sam = Staff(business_id=business.id, name="Sam")
    lee = Staff(business_id=business.id, name="Lee")
    haircut = Service(business_id=business.id, name="Haircut", duration_minutes=30, price_cents=4500)
    colour = Service(business_id=business.id, name="Colour", duration_minutes=90, price_cents=12000)
    ava = Customer(name="Ava", email="ava@test.example", password_hash="not-a-real-hash")
    ben = Customer(name="Ben", email="ben@test.example", password_hash="not-a-real-hash")
    db.add_all([sam, lee, haircut, colour, ava, ben])
    db.flush()
    db.add_all([
        StaffService(staff_id=sam.id, service_id=haircut.id),
        StaffService(staff_id=lee.id, service_id=colour.id),
        WorkingHours(staff_id=sam.id, weekday=1, start_time=time(17), end_time=time(18)),
        WorkingHours(staff_id=lee.id, weekday=1, start_time=time(9), end_time=time(17)),
    ])
    db.commit()   # like real data: a refusal's rollback can't remove the setup
    ctx = ToolContext(db=db, business=business, customer_id=ava.id,
                      conversation_id="conv-1", tool_call_id="call_H", now=NOW)
    return SimpleNamespace(db=db, ctx=ctx, business=business, sam=sam, lee=lee,
                           haircut=haircut, colour=colour, ava=ava, ben=ben)


def hold(salon, ctx=None, **overrides):
    args = {"service_id": salon.haircut.id, "staff_id": salon.sam.id, "starts_at": SLOT}
    return run_tool("hold_slot", {**args, **overrides}, ctx or salon.ctx)


def bookings(salon, customer):
    return salon.db.scalars(select(Booking).where(Booking.customer_id == customer.id)).all()


# --- a hold that works --------------------------------------------------------------

def test_a_hold_succeeds_and_is_described_in_salon_time(salon):
    result = hold(salon)
    assert result == {
        "booking_id": result["booking_id"], "status": "held", "service": "Haircut",
        "stylist": "Sam", "starts_at": SLOT, "label": "Tue Dec 15, 5:30 PM",
        "price": "$45.00", "held_until": "12:05 PM",
    }
    (booking,) = bookings(salon, salon.ava)
    assert booking.id == result["booking_id"] and booking.status == "held"
    # The zone was attached in the wrapper: 5:30 PM Denver is 00:30 UTC the next day.
    assert booking.starts_at == datetime(2026, 12, 15, 17, 30, tzinfo=DENVER)


def test_the_key_is_conversation_and_call(salon):
    hold(salon)
    (row,) = salon.db.scalars(select(IdempotencyKey)).all()
    assert (row.customer_id, row.key) == (salon.ava.id, "conv-1:call_H")
    assert hold_key(salon.ctx) == "conv-1:call_H"


def test_the_customer_comes_from_the_context_never_the_arguments(salon):
    result = hold(salon, customer_id=salon.ben.id)        # the model tries to book for Ben
    assert result["error"] == "invalid_arguments" and "customer_id" in result["message"]
    assert bookings(salon, salon.ben) == [] and bookings(salon, salon.ava) == []


# --- retries (the same call id) ------------------------------------------------------

def test_the_same_call_again_replays_and_reports_the_current_status(salon):
    first = hold(salon)
    again = hold(salon)                                   # same ctx, so the same key
    assert again["booking_id"] == first["booking_id"]
    assert again["status"] == "held" and "earlier attempt" in again["note"]
    assert len(bookings(salon, salon.ava)) == 1           # still one booking


@pytest.mark.parametrize("change", ["deactivate the stylist", "retire the service", "unlink"])
def test_a_replay_gets_its_hold_back_even_after_the_salon_changed(salon, change):
    # The checks before place_hold are skipped on a retry (already_answered),
    # or the model would get "unknown staff_id" for a hold it already has.
    first = hold(salon)
    if change == "deactivate the stylist":
        salon.sam.is_active = False
    elif change == "retire the service":
        salon.haircut.is_active = False
    else:
        salon.db.execute(delete(StaffService).where(StaffService.staff_id == salon.sam.id))
    salon.db.commit()
    again = hold(salon)
    assert again["booking_id"] == first["booking_id"] and again["status"] == "held"


def test_a_late_replay_says_expired_not_held(salon):
    first = hold(salon)
    later = replace(salon.ctx, now=NOW + timedelta(minutes=10))   # past the 5-minute hold
    again = hold(salon, ctx=later)
    assert again["booking_id"] == first["booking_id"]
    assert again["status"] == "expired"                   # the truth now, not the old answer
    assert "held_until" not in again                      # nothing to say "held until" about


@pytest.mark.parametrize("change", ["release", "confirm"])
def test_a_replay_after_a_release_or_confirm_reports_that(salon, change):
    first = hold(salon)
    if change == "release":
        run_tool("release_hold", {"booking_id": first["booking_id"]},
                 replace(salon.ctx, tool_call_id="call_R"))
    else:
        confirm_booking(salon.db, salon.ava.id, first["booking_id"], now=NOW)
    again = hold(salon)
    assert again["status"] == ("released" if change == "release" else "confirmed")
    assert "held_until" not in again


def test_a_failed_status_read_on_replay_says_unknown_and_keeps_the_session(salon, monkeypatch):
    hold(salon)

    def db_error(ctx, booking_id):
        ctx.db.execute(select(1).where(text("no_such_column = 1")))   # a real database error

    monkeypatch.setattr(tools, "_current_status", db_error)
    again = hold(salon)
    assert again["status"] == "unknown"                   # not a claim that it's still held
    # The session was rolled back, so it still works:
    assert len(bookings(salon, salon.ava)) == 1


def test_a_crash_while_formatting_after_the_commit_is_reported_as_held(salon, monkeypatch):
    def broken(*args, **kwargs):
        raise RuntimeError("formatting bug")

    monkeypatch.setattr(tools, "hold_reply", broken)
    result = hold(salon)
    (booking,) = bookings(salon, salon.ava)
    # The hold exists, so the model must NOT be told "nothing was changed".
    assert result == {"booking_id": booking.id, "status": "held"}
    assert booking.status == "held"


# --- refusals: codes and true messages ------------------------------------------------

def test_a_second_hold_says_which_hold_exists(salon):
    first = hold(salon)
    second = hold(salon, ctx=replace(salon.ctx, tool_call_id="call_K"), starts_at="2026-12-15T17:00")
    assert second["error"] == "active_hold_exists"
    assert second["booking_id"] == first["booking_id"]
    assert "Tue Dec 15, 5:30 PM" in second["message"] and "12:05 PM" in second["message"]
    # Refused, so the new key was rolled back with everything else.
    keys = [k.key for k in salon.db.scalars(select(IdempotencyKey)).all()]
    assert keys == ["conv-1:call_H"]


def test_a_slot_someone_else_holds_is_unavailable(salon):
    bens = replace(salon.ctx, customer_id=salon.ben.id, conversation_id="conv-ben")
    assert hold(salon, ctx=bens)["status"] == "held"
    result = hold(salon)
    assert result == {"error": "slot_unavailable", "message": "That slot isn't available."}


def test_a_past_time_is_unavailable(salon):
    result = hold(salon, starts_at="2026-12-14T09:00")    # earlier today
    assert result["error"] == "slot_unavailable"


def test_the_same_call_id_with_different_arguments_is_our_bug(salon):
    hold(salon)
    again = hold(salon, starts_at="2026-12-15T17:00")     # same key, a different request
    assert again["error"] == "internal_error"             # IdempotencyKeyReused: not her fault
    assert len(bookings(salon, salon.ava)) == 1


def test_a_database_rule_refusal_reads_like_any_unavailable_slot(salon, monkeypatch):
    def taken(*args, **kwargs):
        raise SlotTaken("That slot was just taken.")

    monkeypatch.setattr(tools, "place_hold", taken)
    assert hold(salon) == {"error": "slot_unavailable", "message": "That slot was just taken."}


def test_an_index_caught_active_hold_still_says_which_hold(salon, monkeypatch):
    first = hold(salon)

    def index_caught(*args, **kwargs):
        raise ActiveHoldExists()                          # no details, as from the index

    monkeypatch.setattr(tools, "place_hold", index_caught)
    result = hold(salon, ctx=replace(salon.ctx, tool_call_id="call_K"))
    assert result["error"] == "active_hold_exists"
    assert result["booking_id"] == first["booking_id"]    # looked up


def test_a_crash_while_building_a_refusal_message_does_not_escape(salon, monkeypatch):
    def broken(error, ctx):
        raise RuntimeError("formatting bug")

    monkeypatch.setattr(tools, "booking_error_result", broken)
    hold(salon)
    result = hold(salon, ctx=replace(salon.ctx, tool_call_id="call_K"))   # refused
    assert result["error"] == "internal_error"


def test_key_errors_are_ours_and_reported_as_internal(salon, monkeypatch):
    monkeypatch.setattr(tools, "hold_key", lambda ctx: "")   # a bug: an empty key
    result = hold(salon)
    assert result["error"] == "internal_error"
    assert bookings(salon, salon.ava) == []


# --- mistakes the model must fix (invalid_arguments) ----------------------------------

@pytest.mark.parametrize("override, says", [
    ({"starts_at": "2026-12-15T17:30:00-07:00"}, "starts_at"),   # an offset
    ({"starts_at": "Tue 5:30 PM"}, "starts_at"),
    ({"starts_at": "2026-02-30T17:30"}, "not a real date"),      # passes the pattern
    ({"starts_at": "2027-11-07T01:30"}, "happens twice"),        # fall back: refused, not guessed
    ({"starts_at": "2027-03-14T02:30"}, "doesn't exist"),        # spring forward: skipped
    ({"service_id": 999999}, "unknown service_id"),
    ({"staff_id": 999999}, "unknown staff_id"),
    ({"staff_id": "{lee}"}, "Lee doesn't offer Haircut"),
])
def test_bad_arguments_come_back_for_the_model_to_fix(salon, override, says):
    if override.get("staff_id") == "{lee}":
        override = {"staff_id": salon.lee.id}
    result = hold(salon, **override)
    assert result["error"] == "invalid_arguments" and says in result["message"]
    assert bookings(salon, salon.ava) == []


def test_another_salons_service_looks_unknown(salon):
    other = Business(name="Other Salon", time_zone="America/Denver")
    salon.db.add(other)
    salon.db.flush()
    theirs = Service(business_id=other.id, name="Beard trim", duration_minutes=15, price_cents=2000)
    salon.db.add(theirs)
    salon.db.commit()
    assert "unknown service_id" in hold(salon, service_id=theirs.id)["message"]


# --- release_hold ---------------------------------------------------------------------

def test_release_frees_the_slot_for_someone_else(salon):
    booking_id = hold(salon)["booking_id"]
    released = run_tool("release_hold", {"booking_id": booking_id},
                        replace(salon.ctx, tool_call_id="call_R"))
    assert released == {"booking_id": booking_id, "status": "released"}
    bens = replace(salon.ctx, customer_id=salon.ben.id, conversation_id="conv-ben")
    assert hold(salon, ctx=bens)["status"] == "held"


def test_releasing_twice_is_fine(salon):
    booking_id = hold(salon)["booking_id"]
    for call in ("call_R1", "call_R2"):
        result = run_tool("release_hold", {"booking_id": booking_id},
                          replace(salon.ctx, tool_call_id=call))
        assert result["status"] == "released"


def test_nobody_can_release_someone_elses_hold(salon):
    booking_id = hold(salon)["booking_id"]
    bens = replace(salon.ctx, customer_id=salon.ben.id, conversation_id="conv-ben")
    result = run_tool("release_hold", {"booking_id": booking_id}, bens)
    # Looks exactly like a made-up id: the model's mistake, fixed without a word.
    assert result["error"] == "invalid_arguments"
    assert bookings(salon, salon.ava)[0].status == "held"


def test_a_confirmed_booking_cannot_be_released(salon):
    booking_id = hold(salon)["booking_id"]
    confirm_booking(salon.db, salon.ava.id, booking_id, now=NOW)
    result = run_tool("release_hold", {"booking_id": booking_id},
                      replace(salon.ctx, tool_call_id="call_R"))
    assert result["error"] == "booking_not_changeable"


def test_a_failed_read_after_a_release_still_says_released(salon, monkeypatch):
    booking_id = hold(salon)["booking_id"]
    real_release = tools.release_hold

    class Unreadable:
        @property
        def status(self):
            raise RuntimeError("the read after the commit failed")

    def release_then_fail(db, customer_id, booking_id):
        real_release(db, customer_id, booking_id)        # really released and committed
        return Unreadable()

    monkeypatch.setattr(tools, "release_hold", release_then_fail)
    result = run_tool("release_hold", {"booking_id": booking_id},
                      replace(salon.ctx, tool_call_id="call_R"))
    assert result == {"booking_id": booking_id, "status": "released"}   # not "nothing changed"
    assert bookings(salon, salon.ava)[0].status == "released"


# --- what the loop needs: recover and the Confirm button -------------------------------

def test_recover_finds_a_hold_that_committed_before_a_crash(salon):
    first = hold(salon)
    recovered = recover_tool("hold_slot", {}, salon.ctx)
    assert recovered is not None and recovered["booking_id"] == first["booking_id"]
    assert recovered["status"] == "held"


def test_recover_of_a_known_hold_says_unknown_if_describing_it_fails(salon, monkeypatch):
    first = hold(salon)

    def db_error(ctx, booking_id):
        ctx.db.execute(select(1).where(text("no_such_column = 1")))   # a real database error

    monkeypatch.setattr(tools, "_current_status", db_error)
    recovered = recover_tool("hold_slot", {}, salon.ctx)
    # The stored answer proves the hold happened: never "it didn't".
    assert recovered is not None
    assert recovered["booking_id"] == first["booking_id"] and recovered["status"] == "unknown"
    assert len(bookings(salon, salon.ava)) == 1           # and the session still works


def test_the_model_is_told_what_unknown_means():
    assert '"unknown"' in HOLD_SLOT.description


def test_recover_finds_nothing_when_the_hold_never_happened(salon):
    assert recover_tool("hold_slot", {}, salon.ctx) is None
    assert HOLD_SLOT.recover is not None and TOOLS["hold_slot"] is HOLD_SLOT


def test_recover_finds_a_release_that_committed_before_a_crash(salon):
    booking_id = hold(salon)["booking_id"]
    run_tool("release_hold", {"booking_id": booking_id}, replace(salon.ctx, tool_call_id="call_R"))
    assert recover_tool("release_hold", {"booking_id": booking_id}, salon.ctx) == {
        "booking_id": booking_id, "status": "released"}


def test_recover_says_nothing_for_a_release_that_never_happened(salon):
    booking_id = hold(salon)["booking_id"]
    assert recover_tool("release_hold", {"booking_id": booking_id}, salon.ctx) is None
    assert RELEASE_HOLD.recover is not None


def test_recover_never_raises(salon, monkeypatch):
    def broken(args, ctx):
        raise RuntimeError("boom")

    monkeypatch.setitem(TOOLS, "hold_slot", replace(HOLD_SLOT, recover=broken))
    assert recover_tool("hold_slot", {}, salon.ctx) is None


def test_live_hold_is_read_from_the_bookings_table(salon):
    assert live_hold_id(salon.db, salon.business, salon.ava.id, NOW) is None
    booking_id = hold(salon)["booking_id"]
    assert live_hold_id(salon.db, salon.business, salon.ava.id, NOW) == booking_id
    # Past its expiry, it no longer counts, even though the row still says "held".
    assert live_hold_id(salon.db, salon.business, salon.ava.id, NOW + timedelta(minutes=6)) is None
