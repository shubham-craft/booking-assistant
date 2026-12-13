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
from datetime import datetime
from typing import Any

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.models import Business, Service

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
# The allowed list, and the one door every tool call goes through.
# ---------------------------------------------------------------------------

TOOLS: dict[str, ToolSpec] = {spec.name: spec for spec in [LIST_SERVICES]}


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
