"""The tools the LLM may ask for, and the code that runs them.

Each tool is one ToolSpec:
  - name, description, parameters: what the model sees. Plain JSON Schema, so
    this file knows nothing about Gemini (or Claude, or MCP). gemini.py turns
    specs into Gemini's types at the moment we call the model.
  - handler: our wrapper. It takes the model's arguments (untrusted) and the
    server's context (trusted), calls the real function, and returns a small
    JSON-friendly dict.

TOOLS is the allowed list. run_tool() is the single door between "the model
asked for X" and "our code did X". The model never runs anything itself.
"""

import logging
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.availability import search_availability
from app.db.models import Business, Service, Staff, StaffService

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Context: everything the server knows that the model must never supply.
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class ToolContext:
    db: Session
    business: Business      # which salon this chat is for (from the URL/config)
    customer_id: int        # who is logged in (from the session cookie)
    conversation_id: str    # which chat (from our conversations table)
    tool_call_id: str       # which request in the chat (the model's id, or one we generate)
    now: datetime           # the server's clock; must be aware

    def __post_init__(self) -> None:
        # A naive "now" would be read in the server's own zone. Refuse it here,
        # once, so no tool has to check it again.
        if self.now.tzinfo is None:
            raise ValueError("ToolContext.now must be timezone-aware")
        # These two make up the idempotency key. An empty or missing id would
        # silently give every call in the chat the same key ("conv-1:None").
        # The loop generates a UUID when the model sends no id; this is the backstop.
        if not self.conversation_id or not self.tool_call_id:
            raise ValueError("ToolContext needs a conversation_id and a tool_call_id")


class ToolInputError(Exception):
    """The model sent arguments we can't use. Sent back so it can fix them."""


ToolResult = dict[str, Any]
Handler = Callable[[dict[str, Any], ToolContext], ToolResult]


@dataclass(frozen=True)
class ToolSpec:
    name: str
    description: str
    parameters: dict[str, Any] | None   # JSON Schema for the arguments; None = no arguments
    handler: Handler


def parse_args[M: BaseModel](model: type[M], args: dict[str, Any]) -> M:
    """Validate the model's arguments with Pydantic; bad ones become a ToolInputError."""
    try:
        return model.model_validate(args)
    except ValidationError as e:
        problems = [
            f"{'.'.join(str(part) for part in err['loc']) or 'arguments'}: {err['msg']}"
            for err in e.errors()
        ]
        raise ToolInputError("; ".join(problems)) from None


def json_schema_for(model: type[BaseModel]) -> dict[str, Any]:
    """The JSON Schema the model sees, generated from the same Pydantic class that
    validates its arguments, so the two can't drift apart.

    Pydantic writes optional fields as anyOf [X, null] and adds titles and
    "default": null. Model APIs accept only part of JSON Schema, so we keep
    the plain form: an optional field is simply one not listed in "required".
    """

    def simplify(node: Any) -> Any:
        if isinstance(node, dict):
            any_of = node.get("anyOf")
            if isinstance(any_of, list):
                not_null = [n for n in any_of if n != {"type": "null"}]
                if len(not_null) == 1:
                    rest = {k: v for k, v in node.items() if k != "anyOf"}
                    node = {**not_null[0], **rest}
            return {
                k: simplify(v)
                for k, v in node.items()
                if k != "title" and not (k == "default" and v is None)
            }
        if isinstance(node, list):
            return [simplify(n) for n in node]
        return node

    return simplify(model.model_json_schema())


def format_price(cents: int) -> str:
    """4550 -> "$45.50". Whole-number arithmetic only: no floats for money."""
    assert cents >= 0, "prices are never negative (services.price_not_negative)"
    dollars, rest = divmod(cents, 100)
    return f"${dollars}.{rest:02d}"  # every salon is in US dollars for now


# ---------------------------------------------------------------------------
# Tool 1: list_services
# ---------------------------------------------------------------------------

def run_list_services(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    if args:
        raise ToolInputError(f"list_services takes no arguments, got {sorted(args)}")

    services = ctx.db.scalars(
        select(Service)
        .where(Service.business_id == ctx.business.id, Service.is_active)
        .order_by(Service.name)
    ).all()

    return {
        "services": [
            {
                "service_id": s.id,
                "name": s.name,
                "duration_minutes": s.duration_minutes,
                "price": format_price(s.price_cents),
            }
            for s in services
        ]
    }


LIST_SERVICES = ToolSpec(
    name="list_services",
    description=(
        "List every service this salon offers, with its service_id, duration "
        "and price. Call this before search_availability whenever you need a "
        "service_id, or when the customer asks what the salon offers or what "
        "something costs. Match the customer's words (for example 'hair cut', "
        "'trim') to the closest service name yourself; if two could fit, ask "
        "which one they mean."
    ),
    # No parameters: the list is short, so we send all of it and let the
    # model do the fuzzy matching it is good at.
    parameters=None,
    handler=run_list_services,
)


# ---------------------------------------------------------------------------
# Tool 2: search_availability
# ---------------------------------------------------------------------------

MAX_DAYS = 14   # the product rule; availability.py keeps a looser 15-day safety cap
MAX_SLOTS = 20  # keep the result (and so the context sent back each round) small

# Clock times are plain "HH:MM" strings, not Pydantic's time type: that type also
# accepts offsets ("17:00+05:00"), which can't be compared with local times and
# made the tool crash. The pattern also appears in the schema, guiding the model.
HHMM = r"^([01][0-9]|2[0-3]):[0-5][0-9]$"


class SearchArgs(BaseModel):
    # What the model may send. A comment, not a docstring: Pydantic would put a
    # docstring into the schema the model reads. extra="forbid": any other
    # argument is an error.
    model_config = ConfigDict(extra="forbid")

    service_id: int = Field(description="From list_services.")
    date_from: date = Field(description="First day to search, YYYY-MM-DD, salon-local.")
    date_to: date | None = Field(
        default=None,
        description="Last day to search, YYYY-MM-DD, inclusive. Leave out for one day.",
    )
    earliest_start: str | None = Field(
        default=None, pattern=HHMM,
        description="Only slots starting at or after this local time, HH:MM (24-hour).",
    )
    latest_start: str | None = Field(
        default=None, pattern=HHMM,
        description="Only slots starting at or before this local time, HH:MM (24-hour).",
    )
    staff_id: int | None = Field(
        default=None,
        description="Only this stylist. Use only a staff_id from an earlier search result.",
    )

    @model_validator(mode="after")
    def check_ranges(self) -> "SearchArgs":
        last = self.date_to or self.date_from
        if last < self.date_from:
            raise ValueError("date_to is before date_from")
        if (last - self.date_from).days + 1 > MAX_DAYS:
            raise ValueError(f"search at most {MAX_DAYS} days at a time")
        # Zero-padded HH:MM strings sort like the times they name.
        if (self.earliest_start and self.latest_start
                and self.latest_start < self.earliest_start):
            raise ValueError("latest_start is before earliest_start")
        return self


def _local_text(local: datetime) -> str:
    """"2026-12-15T09:00": salon-local, no offset (CLAUDE.md). The tool that
    receives it back attaches the salon's zone itself."""
    return f"{local:%Y-%m-%dT%H:%M}"


def _slot_label(local: datetime) -> str:
    """"Tue Dec 15, 5:00 PM": what the customer reads, in salon time."""
    hour = local.hour % 12 or 12
    return f"{local:%a %b} {local.day}, {hour}:{local:%M} {local:%p}"


def run_search_availability(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    a = parse_args(SearchArgs, args)
    tz = ZoneInfo(ctx.business.time_zone)
    date_to = a.date_to or a.date_from

    # Checks that need the server's data. Each one is the model's mistake, so it
    # gets a ToolInputError (fix and retry), not a refusal for the customer.
    today = ctx.now.astimezone(tz).date()
    if date_to < today:
        raise ToolInputError(f"those dates are in the past; today is {today.isoformat()}")

    service = ctx.db.get(Service, a.service_id)
    # Another salon's service must look exactly like a missing one.
    if service is None or service.business_id != ctx.business.id or not service.is_active:
        raise ToolInputError(f"unknown service_id {a.service_id}; call list_services")

    if a.staff_id is not None:
        staff = ctx.db.get(Staff, a.staff_id)
        if staff is None or staff.business_id != ctx.business.id or not staff.is_active:
            raise ToolInputError(f"unknown staff_id {a.staff_id}; search without staff_id")
        # Without this, a stylist who doesn't do the service gives an empty list,
        # and the model would tell the customer "nothing is free".
        does_it = ctx.db.get(StaffService, (a.staff_id, a.service_id))
        if does_it is None:
            raise ToolInputError(
                f"{staff.name} doesn't offer {service.name}; search without staff_id"
            )

    # Whole local days: midnight on date_from to midnight after date_to.
    # The time-of-day limits are applied per day below, so "after 5" means
    # after 5 on every day in the range, not just the first.
    window_start = datetime.combine(a.date_from, time(0), tz)
    window_end = datetime.combine(date_to + timedelta(days=1), time(0), tz)
    slots = search_availability(
        ctx.db, a.service_id, window_start, window_end, staff_id=a.staff_id, now=ctx.now
    )

    found = []
    for slot in slots:
        local = slot.starts_at.astimezone(tz)
        clock = f"{local:%H:%M}"  # same form as the limits, so strings compare correctly
        if a.earliest_start and clock < a.earliest_start:
            continue
        if a.latest_start and clock > a.latest_start:
            continue
        found.append({
            "staff_id": slot.staff_id,
            "stylist": slot.staff_name,
            # What the model copies into place_hold later.
            "starts_at": _local_text(local),
            "label": _slot_label(local),
        })

    result: ToolResult = {
        "service": service.name,
        "duration_minutes": service.duration_minutes,
        "slots": found[:MAX_SLOTS],
        "total_found": len(found),
    }
    if len(found) > MAX_SLOTS:
        result["note"] = (f"Showing the first {MAX_SLOTS} of {len(found)}. "
                          "Narrow the days or times to see others.")
    return result


SEARCH_AVAILABILITY = ToolSpec(
    name="search_availability",
    description=(
        "Find free start times for one service at this salon, earliest first, in "
        "salon-local time. Needs a service_id from list_services. Search one day "
        f"or a range of up to {MAX_DAYS} days; use earliest_start and latest_start "
        "for requests like 'after 5' or 'mornings'. Each slot has a staff_id, the "
        "stylist's name, a starts_at (salon-local) and a label to show the customer. Offer "
        "only slots this tool returned. An empty list means nothing is free in that "
        "range: say so and offer to search other days or times."
    ),
    parameters=json_schema_for(SearchArgs),
    handler=run_search_availability,
)


# ---------------------------------------------------------------------------
# The allowed list, and the one door every tool call goes through.
# ---------------------------------------------------------------------------

TOOLS: dict[str, ToolSpec] = {spec.name: spec for spec in [LIST_SERVICES, SEARCH_AVAILABILITY]}


def run_tool(name: str, args: dict[str, Any] | None, ctx: ToolContext) -> ToolResult:
    """Run one tool call from the model. Always returns a dict, never raises.

    Whatever happens, the model gets an answer it can act on: a result, or
    {"error": code, "message": plain words}. It never sees a traceback.
    """
    spec = TOOLS.get(name)
    if spec is None:
        return {"error": "unknown_tool", "message": f"There is no tool called {name!r}."}

    try:
        return spec.handler(args or {}, ctx)
    except ToolInputError as e:
        return {"error": "invalid_arguments", "message": str(e)}
    # When place_hold arrives, BookingError subclasses get their own except
    # here, each mapped to a code and a true message (slot_taken, ...).
    except Exception:
        # A bug or a database problem on our side. Record the details for us
        # first (if the rollback fails too, the real error is still logged),
        # then undo any half-done work, then tell the model something safe.
        logger.exception(
            "tool %s crashed (conversation=%s, call=%s)",
            name, ctx.conversation_id, ctx.tool_call_id,
        )
        try:
            ctx.db.rollback()
        except Exception:
            # The connection itself is gone. run_tool still must not raise.
            logger.exception("rollback after tool %s failed", name)
        return {
            "error": "internal_error",
            # Describes what happened; the system prompt decides what to say.
            # "Nothing was changed" is true because of the rollback above.
            "message": "The salon's system had a problem and nothing was changed.",
        }
