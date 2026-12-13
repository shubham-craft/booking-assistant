"""The LLM tool layer: run_tool, list_services and the system prompt, on a real Postgres.

No model is called here. These tests play the model's part by calling
run_tool directly with the name and arguments a model would send.
"""

from dataclasses import fields, replace
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.gemini import to_gemini_tools
from app.agent.prompt import build_system_prompt
from app.agent.tools import TOOLS, ToolContext, ToolSpec, format_price, run_tool
from app.db.models import Business, Customer, Service

DENVER = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=DENVER)


@pytest.fixture
def shop(db: Session):
    salon = Business(name="Test Salon", time_zone="America/Denver")
    other = Business(name="Other Salon", time_zone="America/Denver")
    db.add_all([salon, other])
    db.flush()
    db.add_all([
        Service(business_id=salon.id, name="Haircut", duration_minutes=30, price_cents=4500),
        Service(business_id=salon.id, name="Colour", duration_minutes=90, price_cents=12050),
        Service(business_id=salon.id, name="Perm", duration_minutes=120, price_cents=15000,
                is_active=False),
        Service(business_id=other.id, name="Beard trim", duration_minutes=15, price_cents=2000),
    ])
    ava = Customer(name="Ava", email="ava@test.example", password_hash="not-a-real-hash")
    db.add(ava)
    # Commit like real data, so run_tool's rollback after a crash can't remove the
    # setup. (Only a savepoint: the db fixture still rolls it all back afterwards.)
    db.commit()
    ctx = ToolContext(db=db, business=salon, customer_id=ava.id,
                      conversation_id="conv-1", tool_call_id="call-1", now=NOW)
    return salon, other, ctx


# --- list_services ----------------------------------------------------------------

def test_list_services_returns_this_salons_active_services(shop):
    _, _, ctx = shop
    result = run_tool("list_services", {}, ctx)
    names = [s["name"] for s in result["services"]]
    assert names == ["Colour", "Haircut"]  # sorted; no Perm (inactive), no Beard trim (other salon)


def test_list_services_formats_price_and_includes_ids(shop):
    _, _, ctx = shop
    by_name = {s["name"]: s for s in run_tool("list_services", {}, ctx)["services"]}
    assert by_name["Haircut"]["price"] == "$45.00"
    assert by_name["Colour"]["price"] == "$120.50"   # odd cents
    assert by_name["Haircut"]["duration_minutes"] == 30
    assert isinstance(by_name["Haircut"]["service_id"], int)


def test_each_salon_sees_only_its_own_services(shop):
    _, other, ctx = shop
    names = [s["name"] for s in run_tool("list_services", {}, replace(ctx, business=other))["services"]]
    assert names == ["Beard trim"]


def test_salon_with_no_services_returns_an_empty_list(shop):
    _, _, ctx = shop
    empty = Business(name="Empty Salon", time_zone="America/Denver")
    ctx.db.add(empty)
    ctx.db.commit()
    assert run_tool("list_services", {}, replace(ctx, business=empty)) == {"services": []}


@pytest.mark.parametrize("cents, text", [(0, "$0.00"), (5, "$0.05"), (4550, "$45.50"), (100000, "$1000.00")])
def test_format_price(cents, text):
    assert format_price(cents) == text


def test_model_sending_none_for_args_is_treated_as_no_args(shop):
    _, _, ctx = shop
    assert "services" in run_tool("list_services", None, ctx)


# --- run_tool: errors the model can read -------------------------------------------

def test_unexpected_arguments_come_back_as_an_error_the_model_can_read(shop):
    _, _, ctx = shop
    result = run_tool("list_services", {"service_name": "haircut"}, ctx)
    assert result["error"] == "invalid_arguments"
    assert "service_name" in result["message"]


def test_unknown_tool_is_refused_not_run(shop):
    _, _, ctx = shop
    result = run_tool("confirm_booking", {"booking_id": 1}, ctx)
    assert result["error"] == "unknown_tool"


def test_a_crash_rolls_back_and_leaks_nothing(shop, monkeypatch):
    salon, _, ctx = shop

    def broken(args, ctx):
        ctx.db.add(Service(business_id=salon.id, name="Half-done", duration_minutes=10,
                           price_cents=100))
        ctx.db.flush()  # the row is written...
        raise RuntimeError("database password is hunter2")  # ...then the tool crashes

    spec = TOOLS["list_services"]
    monkeypatch.setitem(TOOLS, "list_services", replace(spec, handler=broken))
    result = run_tool("list_services", {}, ctx)

    assert set(result) == {"error", "message"}
    assert result["error"] == "internal_error"
    assert "hunter2" not in str(result)              # internals never reach the model
    assert ctx.db.scalar(select(Service).where(Service.name == "Half-done")) is None  # rolled back

    monkeypatch.setitem(TOOLS, "list_services", spec)
    assert len(run_tool("list_services", {}, ctx)["services"]) == 2  # the salon survived


# --- what the model is shown -------------------------------------------------------

def test_registry_keys_match_tool_names():
    assert all(key == spec.name for key, spec in TOOLS.items())


def test_no_confirm_or_cancel_tool_is_offered_to_the_model():
    assert not set(TOOLS) & {"confirm_booking", "cancel_booking"}


# Everything ToolContext holds is trusted server data; the model may never send it.
# Built from ToolContext's own fields, so a new field is covered automatically.
TRUSTED = {f.name for f in fields(ToolContext)} | {"business_id", "idempotency_key"}


@pytest.mark.parametrize("spec", list(TOOLS.values()), ids=list(TOOLS))
def test_no_tool_lets_the_model_supply_trusted_values(spec: ToolSpec):
    properties = (spec.parameters or {}).get("properties", {})
    assert not set(properties) & TRUSTED


def test_gemini_declarations_match_the_registry():
    declarations = to_gemini_tools(list(TOOLS.values()))[0].function_declarations or []
    assert {d.name for d in declarations} == set(TOOLS)


def test_gemini_declaration_carries_description_and_schema():
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    fake = ToolSpec(name="fake", description="A fake tool.", parameters=schema,
                    handler=lambda args, ctx: {})
    declaration = (to_gemini_tools([fake])[0].function_declarations or [])[0]
    assert declaration.name == "fake"
    assert declaration.description == "A fake tool."
    assert declaration.parameters_json_schema == schema


# --- the context and the system prompt ---------------------------------------------

def test_context_refuses_a_naive_now(shop):
    _, _, ctx = shop
    with pytest.raises(ValueError):
        replace(ctx, now=datetime(2026, 12, 14, 12, 0))


@pytest.mark.parametrize("field", ["conversation_id", "tool_call_id"])
@pytest.mark.parametrize("bad", [None, ""])
def test_context_refuses_a_missing_id(shop, field, bad):
    _, _, ctx = shop
    with pytest.raises(ValueError):
        replace(ctx, **{field: bad})


def test_run_tool_never_raises_even_if_rollback_fails(shop, monkeypatch, caplog):
    _, _, ctx = shop

    def broken(args, ctx):
        raise RuntimeError("tool crashed")

    def dead_rollback():
        raise RuntimeError("connection is gone")

    monkeypatch.setitem(TOOLS, "list_services", replace(TOOLS["list_services"], handler=broken))
    monkeypatch.setattr(ctx.db, "rollback", dead_rollback)
    assert run_tool("list_services", {}, ctx)["error"] == "internal_error"
    # The original crash is logged even though the rollback failed after it.
    crash_logs = [r for r in caplog.records if "tool list_services crashed" in r.getMessage()]
    assert crash_logs and "tool crashed" in str(crash_logs[0].exc_info[1])


def test_system_prompt_gives_todays_date_in_salon_time(shop):
    salon, _, _ = shop
    # 05:00 UTC on Monday is still Sunday evening in Denver.
    prompt = build_system_prompt(salon, datetime(2026, 12, 14, 5, 0, tzinfo=timezone.utc))
    assert "Sunday December 13, 2026, 10:00 PM" in prompt
    assert "Test Salon" in prompt


def test_system_prompt_refuses_a_naive_now(shop):
    salon, _, _ = shop
    with pytest.raises(ValueError):
        build_system_prompt(salon, datetime(2026, 12, 14, 12, 0))
