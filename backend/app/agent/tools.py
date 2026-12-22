"""The tools the LLM may ask for, and the code that runs them.

Each tool is one ToolSpec:
  - name, description, parameters: what the model sees. Plain JSON Schema, so
    this file knows nothing about Gemini (or Claude, or MCP). gemini.py turns
    specs into Gemini's types at the moment we call the model.
  - handler: our wrapper. It takes the model's arguments (untrusted) and the
    server's context (trusted), calls the real function, and returns a small
    JSON-friendly dict.

TOOLS is the allowed list. run_tool() is the door between "the model asked for
X" and "our code did X". The only other way into a tool's code is
recover_tool(), which the loop's crash repair uses when it gives up on a call
instead of running it again. The model never runs anything itself.

Tools: list_services and search_availability only read. hold_slot and
release_hold write, through booking.py's place_hold and release_hold, which
commit their own work (place_hold together with its idempotency key).
"""

import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.availability import search_availability
from app.booking import (
    ActiveHoldExists, BookingError, BookingNotFound, HoldResult, IdempotencyKeyReused,
    InvalidIdempotencyKey, SlotTaken, place_hold, release_hold,
)
from app.db.models import Booking, Business, IdempotencyKey, Service, Staff, StaffService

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
    # For a tool that writes: what to report when a crash repair gives up on a
    # call instead of running it again. It looks up whether the call succeeded
    # before the crash (hold_slot reads its stored idempotency answer). It gets
    # the call's arguments, and returns None for "it didn't happen", in which
    # case the loop reports that the call couldn't finish. Called only through
    # recover_tool(), which handles its errors the way run_tool does.
    recover: Callable[[dict[str, Any], ToolContext], ToolResult | None] | None = None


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


def _own_service(ctx: ToolContext, service_id: int) -> Service:
    """This salon's active service, or a ToolInputError. Another salon's service
    must look exactly like a missing one."""
    service = ctx.db.get(Service, service_id)
    if service is None or service.business_id != ctx.business.id or not service.is_active:
        raise ToolInputError(f"unknown service_id {service_id}; call list_services")
    return service


def _own_staff_for(ctx: ToolContext, staff_id: int, service: Service, hint: str) -> Staff:
    """This salon's active stylist who offers the service, or a ToolInputError.
    Without the StaffService check, a stylist who doesn't do the service would
    give an empty search ("nothing is free") or a confusing hold refusal."""
    staff = ctx.db.get(Staff, staff_id)
    if staff is None or staff.business_id != ctx.business.id or not staff.is_active:
        raise ToolInputError(f"unknown staff_id {staff_id}; {hint}")
    if ctx.db.get(StaffService, (staff_id, service.id)) is None:
        raise ToolInputError(f"{staff.name} doesn't offer {service.name}; {hint}")
    return staff


def run_search_availability(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    a = parse_args(SearchArgs, args)
    tz = ZoneInfo(ctx.business.time_zone)
    date_to = a.date_to or a.date_from

    # Checks that need the server's data. Each one is the model's mistake, so it
    # gets a ToolInputError (fix and retry), not a refusal for the customer.
    today = ctx.now.astimezone(tz).date()
    if date_to < today:
        raise ToolInputError(f"those dates are in the past; today is {today.isoformat()}")

    service = _own_service(ctx, a.service_id)
    if a.staff_id is not None:
        _own_staff_for(ctx, a.staff_id, service, hint="search without staff_id")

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
# Tool 3: hold_slot
# ---------------------------------------------------------------------------

# "2026-12-22T17:30": exactly the starts_at that search_availability returns.
# No offset: the zone is attached here, from the salon (CLAUDE.md).
LOCAL_DATETIME = r"^[0-9]{4}-[0-9]{2}-[0-9]{2}T([01][0-9]|2[0-3]):[0-5][0-9]$"


class HoldArgs(BaseModel):
    # A comment, not a docstring (it would reach the schema). extra="forbid":
    # there is no way to pass a customer_id or a key.
    model_config = ConfigDict(extra="forbid")

    service_id: int = Field(description="From list_services.")
    staff_id: int = Field(description="The staff_id of the slot the customer chose.")
    starts_at: str = Field(
        pattern=LOCAL_DATETIME,
        description="The chosen slot's starts_at from search_availability, copied exactly.",
    )


def hold_key(ctx: ToolContext) -> str:
    """The idempotency key for this call: "conversation:tool call". A retry of the
    same call (the loop's crash repair) builds the same key."""
    return f"{ctx.conversation_id}:{ctx.tool_call_id}"


def _clock(local: datetime) -> str:
    """"7:06 PM"."""
    return f"{local.hour % 12 or 12}:{local:%M} {local:%p}"


def _rollback_quietly(ctx: ToolContext) -> None:
    """After a database error, the session can't be used until it rolls back.
    Never let the rollback's own failure escape."""
    try:
        ctx.db.rollback()
    except Exception:
        logger.exception("rollback failed (conversation=%s, call=%s)",
                         ctx.conversation_id, ctx.tool_call_id)


def _current_status(ctx: ToolContext, booking_id: int) -> str:
    """The booking's status now, with a hold past its expiry counted as expired
    (the row may still say "held" until something tidies it)."""
    booking = ctx.db.get(Booking, booking_id, populate_existing=True)
    if booking is None:
        return "not_found"
    if booking.status == "held" and booking.hold_expires_at is not None \
            and booking.hold_expires_at <= ctx.now:
        return "expired"
    return booking.status


def hold_reply(ctx: ToolContext, result: HoldResult, service_name: str,
               stylist: str) -> ToolResult:
    """What the model is told about a hold, in salon-local text. On a replay
    (a stored answer for a retry) it reports the booking's status NOW, and says
    "held until" only while it really is held."""
    tz = ZoneInfo(ctx.business.time_zone)
    start = result.starts_at.astimezone(tz)
    status = _current_status(ctx, result.id) if result.replayed else "held"
    reply: ToolResult = {
        "booking_id": result.id,
        "status": status,
        "service": service_name,
        "stylist": stylist,
        "starts_at": _local_text(start),
        "label": _slot_label(start),
        "price": format_price(result.price_cents),
    }
    if status == "held":
        reply["held_until"] = _clock(result.hold_expires_at.astimezone(tz))
    if result.replayed:
        reply["note"] = "This hold was placed by an earlier attempt of this same request."
    return reply


def _short_hold_reply(ctx: ToolContext, result: HoldResult) -> ToolResult:
    """When hold_reply fails after the commit. Only what is certainly true: a
    fresh hold is held; a replayed one existed, but its status now is unknown."""
    _rollback_quietly(ctx)    # a failed query leaves the session unusable until this
    if result.replayed:
        return {"booking_id": result.id, "status": "unknown",
                "note": "Placed by an earlier attempt; its current status couldn't be read."}
    return {"booking_id": result.id, "status": "held"}


def run_hold_slot(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    a = parse_args(HoldArgs, args)
    service = _own_service(ctx, a.service_id)
    staff = _own_staff_for(ctx, a.staff_id, service, hint="use a slot from search_availability")
    # Read now: after place_hold commits, these objects are expired and reading
    # them would cost a query (and could fail) after the hold already exists.
    service_name, stylist = service.name, staff.name

    try:
        local = datetime.fromisoformat(a.starts_at)   # the pattern passed; "02-30" can still fail
    except ValueError:
        raise ToolInputError(f"starts_at {a.starts_at!r} is not a real date and time") from None
    starts_at = local.replace(tzinfo=ZoneInfo(ctx.business.time_zone))  # the zone is attached HERE

    # Errors from here (SlotUnavailable, ActiveHoldExists, ...) happen before
    # anything commits: place_hold rolls back, and run_tool reports them.
    result = place_hold(
        ctx.db, ctx.customer_id,          # from the session, never from the model
        a.staff_id, a.service_id, starts_at,
        now=ctx.now,
        idempotency_key=hold_key(ctx),
    )
    # ---- from here on, the hold is committed ----
    try:
        return hold_reply(ctx, result, service_name, stylist)
    except Exception:
        # Never let run_tool's catch-all tell the model "nothing was changed":
        # the hold exists. Say only what is certainly true.
        logger.exception("hold %s committed, but its reply failed", result.id)
        return _short_hold_reply(ctx, result)


def recover_hold(args: dict[str, Any], ctx: ToolContext) -> ToolResult | None:
    """For the loop's give-up branch: did this hold_slot call succeed before the
    crash? place_hold saves the key's answer in the same commit as the hold, so
    an answer means the hold happened, and no answer means it didn't."""
    row = ctx.db.get(IdempotencyKey, (ctx.customer_id, hold_key(ctx)), populate_existing=True)
    if row is None or row.response is None:
        return None
    result = HoldResult.from_json(row.response)
    # From here the hold is KNOWN to have happened. If describing it fails, say
    # so with "unknown" rather than letting recover_tool turn it into "couldn't
    # finish" (while the Confirm button, read from the bookings table, still shows).
    try:
        service = ctx.db.get(Service, result.service_id)
        staff = ctx.db.get(Staff, result.staff_id)
        return hold_reply(ctx, result, service.name if service else "?",
                          staff.name if staff else "?")
    except Exception:
        logger.exception("recovered hold %s, but describing it failed", result.id)
        return _short_hold_reply(ctx, result)        # replayed=True: "status": "unknown"


HOLD_SLOT = ToolSpec(
    name="hold_slot",
    description=(
        "Hold one slot for the customer for a few minutes, so nobody else can take "
        "it while they decide. Use it only after the customer has chosen a slot from "
        "search_availability, copying that slot's staff_id and starts_at exactly, "
        "with the service_id from list_services. A customer can hold one slot at a "
        "time; to change it, call release_hold first. A hold is not a booking: the "
        "result says until when it is held, and the customer must tap Confirm. "
        "If the result's status is \"unknown\", the hold may exist: say so, and that "
        "a Confirm button will appear if it does."
    ),
    parameters=json_schema_for(HoldArgs),
    handler=run_hold_slot,
    recover=recover_hold,
)


# ---------------------------------------------------------------------------
# Tool 4: release_hold
# ---------------------------------------------------------------------------

class ReleaseArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    booking_id: int = Field(description="The booking_id that hold_slot returned.")


def run_release_hold(args: dict[str, Any], ctx: ToolContext) -> ToolResult:
    a = parse_args(ReleaseArgs, args)
    try:
        booking = release_hold(ctx.db, ctx.customer_id, a.booking_id)   # only her own
    except BookingNotFound:
        # A stale or invented id is the model's mistake: let it fix the call.
        raise ToolInputError(
            f"no booking {a.booking_id} for this customer; use the booking_id hold_slot returned"
        ) from None
    # ---- from here on, the release is committed ----
    try:
        # release_hold committed, so this read is a fresh query and could fail.
        return {"booking_id": a.booking_id, "status": booking.status}
    except Exception:
        logger.exception("release of %s committed, but reading it back failed", a.booking_id)
        _rollback_quietly(ctx)
        # release_hold only returns when the booking is released or already
        # expired: either way, it is no longer held.
        return {"booking_id": a.booking_id, "status": "released"}


def recover_release(args: dict[str, Any], ctx: ToolContext) -> ToolResult | None:
    """For the give-up branch: did the release happen before the crash?"""
    booking_id = args.get("booking_id")
    if not isinstance(booking_id, int):
        return None
    booking = ctx.db.get(Booking, booking_id, populate_existing=True)
    if booking is None or booking.customer_id != ctx.customer_id:
        return None
    if booking.status in ("released", "expired"):
        return {"booking_id": booking_id, "status": booking.status}
    return None      # still held (or confirmed): the release didn't happen


RELEASE_HOLD = ToolSpec(
    name="release_hold",
    description=(
        "Give up a hold the customer no longer wants, so the slot is free for others. "
        "Use it when they change their mind, or before holding a different slot. "
        "It cannot cancel a confirmed booking."
    ),
    parameters=json_schema_for(ReleaseArgs),
    handler=run_release_hold,
    recover=recover_release,
)


def live_hold_id(db: Session, business: Business, customer_id: int, now: datetime) -> int | None:
    """The customer's live hold at this salon right now, if any: what React shows a
    Confirm button for. Read from the bookings table, the source of truth, rather
    than worked out from this turn's tool calls."""
    return db.scalar(
        select(Booking.id)
        .join(Service, Service.id == Booking.service_id)
        .where(Booking.customer_id == customer_id, Booking.status == "held",
               Booking.hold_expires_at > now, Service.business_id == business.id)
        .limit(1)
    )


# ---------------------------------------------------------------------------
# The allowed list, and the doors into a tool: run_tool for every model call,
# and recover_tool for the crash repair's give-up branch.
# ---------------------------------------------------------------------------

TOOLS: dict[str, ToolSpec] = {
    spec.name: spec for spec in [LIST_SERVICES, SEARCH_AVAILABILITY, HOLD_SLOT, RELEASE_HOLD]
}


def _error_code(error: BookingError) -> str:
    """SlotUnavailable -> "slot_unavailable", ActiveHoldExists -> "active_hold_exists".
    SlotTaken (the database rule caught it) means the same thing to the model as
    SlotUnavailable, so it gets the same code."""
    if isinstance(error, SlotTaken):
        return "slot_unavailable"
    return re.sub(r"(?<!^)(?=[A-Z])", "_", type(error).__name__).lower()


def booking_error_result(error: BookingError, ctx: ToolContext) -> ToolResult:
    """A refusal from booking.py, as a code and a true message for the model.
    The messages are written for customers (booking.py), so they're safe to pass on."""
    result: ToolResult = {"error": _error_code(error), "message": str(error)}
    if isinstance(error, ActiveHoldExists):
        if error.booking_id is not None and error.starts_at is not None \
                and error.hold_expires_at is not None:
            # Say WHICH hold, in salon time, so the model can offer confirm or release.
            tz = ZoneInfo(ctx.business.time_zone)
            result["booking_id"] = error.booking_id
            result["message"] = (
                f"The customer already holds {_slot_label(error.starts_at.astimezone(tz))} "
                f"until {_clock(error.hold_expires_at.astimezone(tz))}. "
                "They can confirm it, or release it to hold a different slot."
            )
        else:
            # The database index caught it, so the error carries no details. Look the
            # hold up, so the model can still offer to release it.
            existing = live_hold_id(ctx.db, ctx.business, ctx.customer_id, ctx.now)
            if existing is not None:
                result["booking_id"] = existing
            result["message"] = ("The customer already holds a slot. They can confirm it, "
                                 "or release it to hold a different slot.")
    return result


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
    except (IdempotencyKeyReused, InvalidIdempotencyKey):
        # These mean OUR key code is wrong, not that the customer did anything:
        # treat them as a crash (logged, nothing told but "a problem").
        return _internal_error(name, ctx)
    except BookingError as e:
        # A refusal, not a crash: booking.py has already rolled back. Building the
        # message can itself fail (it may query), and run_tool must never raise.
        try:
            return booking_error_result(e, ctx)
        except Exception:
            return _internal_error(name, ctx)
    except Exception:
        return _internal_error(name, ctx)


def recover_tool(name: str, args: dict[str, Any] | None, ctx: ToolContext) -> ToolResult | None:
    """For the loop's give-up branch: the tool's own answer for a call that won't
    be run again, or None. The second and only other door to a tool's code, with
    the same promise as run_tool: it never raises."""
    spec = TOOLS.get(name)
    if spec is None or spec.recover is None:
        return None
    try:
        return spec.recover(args or {}, ctx)
    except Exception:
        logger.exception("recover for %s failed (conversation=%s, call=%s)",
                         name, ctx.conversation_id, ctx.tool_call_id)
        _rollback_quietly(ctx)
        return None


def _internal_error(name: str, ctx: ToolContext) -> ToolResult:
    """A bug or a database problem on our side. Called from inside an except
    block, so logger.exception records the real error. Log first (if the
    rollback fails too, the real error is still logged), then undo any
    half-done work, then tell the model something safe."""
    logger.exception(
        "tool %s crashed (conversation=%s, call=%s)",
        name, ctx.conversation_id, ctx.tool_call_id,
    )
    _rollback_quietly(ctx)
    return {
        "error": "internal_error",
        # Describes what happened; the system prompt decides what to say.
        # "Nothing was changed" is true because of the rollback above, and
        # because the writing tools never let an error escape after their commit.
        "message": "The salon's system had a problem and nothing was changed.",
    }
