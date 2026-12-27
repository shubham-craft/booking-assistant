"""The agent loop: one customer message in, one assistant reply out.

run_turn() is the messenger between the customer, the model and our tools:

  1. Find (or start) the conversation, and check it belongs to this customer.
  2. Finish any tool calls a crash left without results (same ids, so the
     idempotency keys make a repeat safe). This is committed before the
     customer's new message is saved, so a crash during the repair loses that
     message; the customer types it again.
  3. Save the customer's message. If the turn before it never got an answer
     (a crash), first save a fallback reply for that turn, so the model never
     sees two customer turns in a row. With text=None this step is skipped:
     the message is already saved, and this call finishes its turn (a retry
     of a request that died; see app/api/chat.py).
  4. Up to MAX_ROUNDS times:
       ask the model (rules + menu + history);
       save its turn;
       plain text?  -> that's the reply, stop;
       tool calls?  -> run each through run_tool, save the results, go again.
  5. Out of rounds, or the model is down: save and return a fallback reply.

The loop knows nothing about Gemini. It talks to a ModelClient; gemini.py
has the real one, and the tests use a fake that returns scripted turns.
Every message is committed as soon as it exists, so a crash loses at most
the step in progress, never the conversation.
"""

import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Protocol

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agent.prompt import build_system_prompt
from app.agent.tools import TOOLS, ToolContext, ToolSpec, live_hold_id, recover_tool, run_tool
from app.db.models import Business, Conversation, Message

logger = logging.getLogger(__name__)

MAX_ROUNDS = 5         # model calls per customer message; a normal message needs 1-3
MAX_HISTORY = 40       # messages sent back to the model each round (newest kept)
                       # (counts messages, not tokens: a long search result costs more)

STUCK_REPLY = "Sorry, I got stuck on that. Could you say it another way?"
UNAVAILABLE_REPLY = "Sorry, the assistant isn't available right now. Please try again in a minute."


# ---------------------------------------------------------------------------
# What the loop needs from a model, whichever company makes it.
# ---------------------------------------------------------------------------

@dataclass
class ToolCall:
    id: str | None             # the model's id for this request (Gemini may leave it out)
    name: str
    args: dict[str, Any]
    generated: bool = False    # True when the id is ours, not the model's


@dataclass
class ModelTurn:
    text: str | None           # set when the model answers in words
    tool_calls: list[ToolCall] = field(default_factory=list)
    raw: dict[str, Any] | None = None   # the provider's own copy, resent unchanged


class ModelClient(Protocol):
    def generate(self, system: str, tools: list[ToolSpec],
                 history: list[dict[str, Any]]) -> ModelTurn: ...


class ConversationNotFound(Exception):
    """Unknown id, or someone else's conversation. The two look the same."""


@dataclass
class TurnResult:
    conversation_id: str
    reply: str
    rounds: int                # how many times the model was called
    tools_run: list[str]       # tool names in the order they ran
    # The customer's live hold right now, read from the bookings table at the end
    # of the turn: React shows a Confirm button exactly when this is set. Reading
    # the truth (not this turn's tool calls) covers a hold from an earlier turn, a
    # release, an expiry, and a refusal because a hold already exists.
    held_booking_id: int | None = None


Trace = Callable[[str], None]  # optional: print each step (the demo script uses it)


# ---------------------------------------------------------------------------
# The loop
# ---------------------------------------------------------------------------

def run_turn(
    db: Session,
    client: ModelClient,
    business: Business,
    customer_id: int,
    text: str | None,
    conversation_id: str | None = None,
    now: datetime | None = None,
    trace: Trace | None = None,
    idempotency_key: str | None = None,
) -> TurnResult:
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    say = trace or (lambda _line: None)

    # Step 1: the conversation, owned by this customer at this salon.
    conversation = _get_or_start(db, business, customer_id, conversation_id)
    conv_id = str(conversation.id)

    # Step 2: tool calls left without results by a crash get run now.
    tools_run = _finish_dangling_calls(db, business, customer_id, conversation, now, say)

    # Step 3: the customer's message, saved before anything can fail.
    if text is not None:
        if _close_unanswered_turn(db, conversation):
            say("an earlier message was never answered: saved a fallback reply for it")
        _save(db, conversation, "user", {"text": text}, idempotency_key=idempotency_key)
        db.commit()
        say(f"customer: {text}")
    else:
        say("finishing the last customer message's turn")

    history = _load_history(db, conversation)
    system = build_system_prompt(business, now)
    tools = list(TOOLS.values())

    # Step 4: ask, run, repeat.
    for round_no in range(1, MAX_ROUNDS + 1):
        # End any open transaction before waiting on the model: the read in
        # _load_history starts one, and a slow model call would otherwise hold a
        # pooled database connection "idle in transaction" the whole time.
        db.commit()
        try:
            turn = client.generate(system, tools, history)
        except Exception:
            logger.exception("model call failed (conversation=%s, round=%s)", conv_id, round_no)
            db.rollback()
            return _fallback(db, conversation, UNAVAILABLE_REPLY, round_no, tools_run, business, customer_id, now, say)

        # An empty answer (blocked, cut off at the token limit, no parts at all) is
        # never saved: a model turn with nothing in it can't be sent back to the
        # model, and would break every later turn of this conversation.
        if not turn.tool_calls and not (turn.text or "").strip():
            return _fallback(db, conversation, STUCK_REPLY, round_no, tools_run, business, customer_id, now, say)

        # A call with no id gets one of ours, so its idempotency key is never "conv:None".
        for call in turn.tool_calls:
            if not call.id:
                call.id, call.generated = f"gen_{uuid.uuid4().hex}", True

        model_content = {
            "text": turn.text,
            "tool_calls": [{"id": c.id, "name": c.name, "args": c.args, "generated": c.generated}
                           for c in turn.tool_calls],
            "raw": turn.raw,
        }
        history.append(_save(db, conversation, "model", model_content))
        # Committed before any tool runs: if a tool crashes, the record of what
        # the model asked survives, and step 2 can finish it next time.
        db.commit()

        if not turn.tool_calls:
            reply = (turn.text or "").strip()   # not empty: checked above
            say(f"round {round_no}: model answers")
            return TurnResult(conv_id, reply, round_no, tools_run,
                              _held_now(db, business, customer_id, now))

        results = []
        for call in turn.tool_calls:
            say(f"round {round_no}: model asks {call.name}({call.args})  id={call.id}")
            result = _run_call(db, business, customer_id, conv_id, call, now)
            say(f"round {round_no}: we ran it -> {_short(result)}")
            results.append(_result(call, result))
            tools_run.append(call.name)

        history.append(_save(db, conversation, "tool", {"results": results}))
        db.commit()

    # Step 5: the model kept asking for tools.
    logger.warning("conversation %s hit %s rounds", conv_id, MAX_ROUNDS)
    return _fallback(db, conversation, STUCK_REPLY, MAX_ROUNDS, tools_run, business, customer_id, now, say)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def find_conversation(db: Session, business: Business, customer_id: int,
                      conversation_id: str) -> Conversation:
    """This customer's conversation at this salon. An id that isn't a UUID,
    doesn't exist, or belongs to someone else raises the same ConversationNotFound."""
    try:
        key = uuid.UUID(conversation_id)
    except ValueError:
        raise ConversationNotFound(conversation_id) from None
    conversation = db.get(Conversation, key)
    if (conversation is None or conversation.customer_id != customer_id
            or conversation.business_id != business.id):
        raise ConversationNotFound(conversation_id)
    return conversation


def _get_or_start(db: Session, business: Business, customer_id: int,
                  conversation_id: str | None) -> Conversation:
    if conversation_id is None:
        conversation = Conversation(business_id=business.id, customer_id=customer_id)
        db.add(conversation)
        db.flush()
        return conversation
    return find_conversation(db, business, customer_id, conversation_id)


def _close_unanswered_turn(db: Session, conversation: Conversation) -> bool:
    """If the last message isn't the model's, the turn before died without a
    reply (a crash after saving the customer's message, or after tool results).
    Save a fallback reply for it, so the history alternates: the model is never
    sent two customer turns in a row, which model APIs may refuse. True if saved."""
    last = db.scalars(select(Message).where(Message.conversation_id == conversation.id)
                      .order_by(Message.id.desc()).limit(1)).first()
    if last is None or last.role == "model":
        return False
    _save(db, conversation, "model", {"text": STUCK_REPLY, "tool_calls": [], "raw": None,
                                      "fallback": True})
    return True


def reply_to(db: Session, message: Message) -> str | None:
    """The reply the customer saw for this message: the first model message
    after it with text and no tool calls (a fallback counts), before the next
    customer message. None if the turn died before replying."""
    rows = db.scalars(select(Message).where(Message.conversation_id == message.conversation_id,
                                            Message.id > message.id)
                      .order_by(Message.id)).all()
    for row in rows:
        if row.role == "user":
            return None
        if row.role == "model" and not row.content.get("tool_calls") and row.content.get("text"):
            return row.content["text"]
    return None


def _run_call(db: Session, business: Business, customer_id: int, conv_id: str,
              call: ToolCall, now: datetime) -> dict[str, Any]:
    assert call.id is not None
    ctx = ToolContext(db=db, business=business, customer_id=customer_id,
                      conversation_id=conv_id, tool_call_id=call.id, now=now)
    return run_tool(call.name, call.args, ctx)


def _finish_dangling_calls(db: Session, business: Business, customer_id: int,
                           conversation: Conversation, now: datetime, say: Trace) -> list[str]:
    """If the last message is a model turn with tool calls and no results, a crash
    happened in between. Run those calls again with the SAME ids: a tool that
    writes (place_hold) gets the same idempotency key and replays its stored
    answer instead of acting twice. Returns the names of the tools it ran.

    It tries only once. The attempt is recorded on the message before the calls
    run, so if the call itself is what kills the process, the next turn saves an
    error result instead of crashing on it again forever."""
    last = db.scalars(
        select(Message).where(Message.conversation_id == conversation.id)
        .order_by(Message.id.desc()).limit(1)
    ).first()
    if last is None or last.role != "model" or not last.content.get("tool_calls"):
        return []

    calls = [
        ToolCall(id=c.get("id"), name=c.get("name") or "", args=c.get("args") or {},
                 generated=bool(c.get("generated")))
        for c in last.content["tool_calls"]
    ]
    conv_id = str(conversation.id)  # read now: after a commit it would cost a query
    gave_up = {
        "error": "internal_error",
        "message": "The salon's system couldn't finish this request.",
    }
    results = []
    ran: list[str] = []
    if last.content.get("repair_started"):
        # A repair already started and never finished: the call itself may be
        # what crashes the process, so don't run it again. But a writing tool
        # may have succeeded before the crash (place_hold commits, then the
        # process died): ask the tool's recover() before saying "couldn't finish".
        say("an earlier repair never finished: reporting instead of retrying")
        for call in calls:
            recovered = _recover(db, business, customer_id, conv_id, call, now)
            results.append(_result(call, recovered or gave_up))
    else:
        # Saved BEFORE the calls run: if a call kills the process, the next turn
        # sees this marker and takes the branch above instead of crashing again.
        # (A new dict, so SQLAlchemy sees the JSONB column change.)
        last.content = {**last.content, "repair_started": True}
        db.commit()
        for call in calls:
            if not call.id:
                # Damaged data: inventing an id would give a writing tool a new
                # idempotency key, so it could act twice. Don't run it.
                results.append(_result(call, gave_up))
                continue
            say(f"finishing call {call.id} ({call.name}) left by an earlier crash")
            results.append(_result(call, _run_call(db, business, customer_id,
                                                   conv_id, call, now)))
            ran.append(call.name)
    _save(db, conversation, "tool", {"results": results})
    db.commit()
    return ran


def _recover(db: Session, business: Business, customer_id: int, conv_id: str,
             call: ToolCall, now: datetime) -> dict[str, Any] | None:
    """The tool's own answer for a call that won't be run again, if it has one.
    Goes through tools.recover_tool, which never raises."""
    if not call.id:
        return None
    ctx = ToolContext(db=db, business=business, customer_id=customer_id,
                      conversation_id=conv_id, tool_call_id=call.id, now=now)
    return recover_tool(call.name, call.args, ctx)


def _held_now(db: Session, business: Business, customer_id: int, now: datetime) -> int | None:
    """For TurnResult.held_booking_id. If even this read fails, no button is shown
    this turn; the next turn shows it again if the hold is still live."""
    try:
        held = live_hold_id(db, business, customer_id, now)
        # End the read's transaction: a session left "idle in transaction"
        # holds a pooled connection, which is what step 4 avoids too.
        db.commit()
        return held
    except Exception:
        logger.exception("couldn't read the live hold for customer %s", customer_id)
        db.rollback()
        return None


def _result(call: ToolCall, result: dict[str, Any]) -> dict[str, Any]:
    """One entry of a tool message: the result, tagged with the call it answers."""
    return {"id": call.id, "name": call.name, "result": result, "generated": call.generated}


def _save(db: Session, conversation: Conversation, role: str,
          content: dict[str, Any], idempotency_key: str | None = None) -> dict[str, Any]:
    db.add(Message(conversation_id=conversation.id, role=role, content=content,
                   idempotency_key=idempotency_key))
    db.flush()
    return {"role": role, "content": content}


def _load_history(db: Session, conversation: Conversation) -> list[dict[str, Any]]:
    """The newest MAX_HISTORY messages, oldest first, starting at a customer
    message: cutting in the middle would leave tool results without the model
    turn that asked for them, which model APIs reject."""
    rows = db.scalars(
        select(Message).where(Message.conversation_id == conversation.id)
        .order_by(Message.id.desc()).limit(MAX_HISTORY)
    ).all()
    history = [{"role": m.role, "content": m.content} for m in reversed(rows)]
    while history and history[0]["role"] != "user":
        history.pop(0)
    return history


def _fallback(db: Session, conversation: Conversation, reply: str, rounds: int,
              tools_run: list[str], business: Business, customer_id: int, now: datetime,
              say: Trace) -> TurnResult:
    """Save a plain reply in the model's place, so the history still alternates."""
    _save(db, conversation, "model", {"text": reply, "tool_calls": [], "raw": None,
                                      "fallback": True})
    db.commit()
    say(f"fallback: {reply}")
    # A hold that succeeded before things went wrong still gets its Confirm button.
    return TurnResult(str(conversation.id), reply, rounds, tools_run,
                      _held_now(db, business, customer_id, now))


def _short(result: dict[str, Any]) -> str:
    text = str(result)
    return text if len(text) <= 160 else text[:157] + "..."
