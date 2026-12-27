"""The chat: the agent loop (app/agent/loop.py) behind HTTP.

    POST /conversations                       -> 201, a new, empty conversation
    POST /conversations/{id}/messages         -> 200, the assistant's reply (Idempotency-Key)
    GET  /conversations/{id}/messages         -> 200, the history, newest page first

All of them need a login. Someone else's conversation gets the same 404 as one
that doesn't exist. The loop does the work; this file adds what HTTP needs:

- An Idempotency-Key on each message. A retry of a message that was answered
  gets the same reply back, without calling the model again. A retry of a
  message whose turn died part-way finishes that turn.
- One turn at a time per conversation. A second tab sending while a reply is
  being worked out gets a 409, not a second turn running alongside the first.
  For the page: 409 conversation_busy means "wait a moment and send again with
  the SAME key". It is also what a retry gets while its first attempt is still
  running, so it is never a failure to show the customer.
- A clear answer when something breaks after a tool already ran: the hold is
  kept, and the page is told to look at the bookings.
"""

import logging
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends, Header, Query
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy import Engine, and_, func, or_, select
from sqlalchemy.orm import Session

from app.agent.gemini import GeminiClient
from app.agent.loop import (
    ConversationNotFound, ModelClient, find_conversation, reply_to, run_turn,
)
from app.agent.tools import live_hold_id
from app.api.bookings import BookingOut, describe_booking
from app.api.deps import current_business, current_customer, get_now, limit
from app.api.errors import ApiError
from app.booking import InvalidIdempotencyKey, check_key
from app.catalog import local_text
from app.config import settings
from app.db.models import Business, Conversation, Customer, Message
from app.db.session import get_db
from app.ratelimit import MESSAGES_PER_CUSTOMER

logger = logging.getLogger(__name__)
router = APIRouter()

MAX_MESSAGE = 2000      # characters; a chat message, not a document
PAGE_SIZE = 30


# --- the model client: one per process, made on first use ------------------------

_client: ModelClient | None = None


def get_model_client() -> ModelClient | None:
    """The real Gemini client, or None if this server has no key or model set.
    A dependency, so tests swap in a fake one. It doesn't refuse by itself:
    the endpoint checks the request first, and a retry that's already answered
    needs no model at all, so only a turn that has to run answers 503."""
    global _client
    if _client is None and settings.gemini_api_key and settings.gemini_model:
        _client = GeminiClient(settings.gemini_model, api_key=settings.gemini_api_key)
    return _client


# --- one turn at a time per conversation ------------------------------------------

def lock_key(conversation_id: uuid.UUID) -> int:
    """A conversation's advisory lock number: the first 8 bytes of its UUID."""
    return int.from_bytes(conversation_id.bytes[:8], "big", signed=True)


@contextmanager
def conversation_lock(db: Session, conversation_id: uuid.UUID) -> Iterator[bool]:
    """Try to take this conversation's lock; yields True if we got it.

    A Postgres advisory lock: a lock on a number we choose, not on a row. It
    belongs to a database CONNECTION, and that is the trap: the session gives
    its connection back to the pool after every commit (run_turn commits many
    times), so a lock taken through the session would stay behind on whichever
    pooled connection it happened to use. So the lock gets a connection of its
    own, kept for the whole turn. If the process dies, Postgres closes that
    connection and the lock goes with it: nothing is ever stuck.

    So each running turn uses two pooled connections, the session's and this
    one. The default pool (5, plus 10 overflow) allows about 7 turns at once:
    plenty for one salon, and the number to raise first if that changes."""
    bind = db.get_bind()
    engine: Engine = bind if isinstance(bind, Engine) else bind.engine
    key = lock_key(conversation_id)       # one 64-bit number per conversation
    conn = engine.connect()
    got = False
    try:
        got = bool(conn.execute(select(func.pg_try_advisory_lock(key))).scalar_one())
        conn.commit()            # no transaction held while the turn runs
        yield got
    finally:
        try:
            if got:
                conn.execute(select(func.pg_advisory_unlock(key)))
                conn.commit()
        except Exception:
            # Couldn't unlock: throw the connection away rather than return a
            # locked one to the pool. Closing it releases the lock.
            logger.exception("couldn't release the lock on conversation %s", conversation_id)
            conn.invalidate()
        conn.close()


# --- bodies --------------------------------------------------------------------

class ConversationOut(BaseModel):
    id: str


class MessageIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    text: str = Field(max_length=MAX_MESSAGE)

    @field_validator("text")
    @classmethod
    def not_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("say something")
        return value


class ReplyOut(BaseModel):
    conversation_id: str
    reply: str
    # The customer's live hold after this turn, in the same shape as
    # GET /me/bookings, or null. The page shows the Confirm button exactly when
    # this is set (with its countdown), whichever turn made the hold.
    held_booking: BookingOut | None


class ChatMessageOut(BaseModel):
    id: int
    role: str          # "customer" or "assistant"
    text: str
    sent_at: str       # salon-local text, like every other time


class HistoryOut(BaseModel):
    messages: list[ChatMessageOut]     # oldest first, ready to show
    # Pass as ?before= to get the page before this one; null at the start.
    older: int | None


# --- endpoints -------------------------------------------------------------------

def _own(db: Session, business: Business, customer: Customer, conversation_id: str) -> Conversation:
    try:
        return find_conversation(db, business, customer.id, conversation_id)
    except ConversationNotFound:
        raise ApiError(404, "conversation_not_found", "No such conversation.") from None


@router.post("/conversations", status_code=201)
def start_conversation(customer: Customer = Depends(current_customer),
                       business: Business = Depends(current_business),
                       db: Session = Depends(get_db)) -> ConversationOut:
    # No Idempotency-Key: a retry makes a second empty conversation, which
    # costs nothing and is never shown (see CLAUDE.md).
    conversation = Conversation(business_id=business.id, customer_id=customer.id)
    db.add(conversation)
    db.commit()
    return ConversationOut(id=str(conversation.id))


@router.post("/conversations/{conversation_id}/messages")
def send_message(conversation_id: str, body: MessageIn,
                 idempotency_key: str | None = Header(default=None, alias="Idempotency-Key"),
                 customer: Customer = Depends(current_customer),
                 business: Business = Depends(current_business),
                 db: Session = Depends(get_db),
                 now: datetime = Depends(get_now),
                 client: ModelClient | None = Depends(get_model_client)) -> ReplyOut:
    conversation = _own(db, business, customer, conversation_id)
    try:
        check_key(idempotency_key or "")
    except InvalidIdempotencyKey as e:
        raise ApiError(400, "invalid_idempotency_key",
                       f"Send an Idempotency-Key header, a new random id per message: {e}.") from None
    assert idempotency_key is not None
    conv_id = conversation.id
    db.commit()     # end the ownership read before the lock and the turn

    with conversation_lock(db, conv_id) as got:
        if not got:
            raise ApiError(409, "conversation_busy",
                           "Still answering your last message. Try again in a moment.")

        # Inside the lock, so no other request can be saving this key right now.
        first = db.scalars(select(Message).where(Message.conversation_id == conv_id,
                                                 Message.idempotency_key == idempotency_key)).first()
        if first is not None and first.content.get("text") != body.text:
            raise ApiError(422, "idempotency_key_reused",
                           "This Idempotency-Key was used for a different message.")
        if first is not None:
            stored = reply_to(db, first)
            if stored is not None:
                # Answered before: the same reply, no model call. The hold is
                # read now, so a hold confirmed since shows no button.
                return _reply(db, business, customer, conv_id, stored, now)

        if client is None:
            raise ApiError(503, "assistant_unavailable",
                           "The assistant isn't set up on this server.")
        # Each turn costs a model call, so the limit counts here, once we know
        # one will run. Not earlier: a retry that gets its stored reply (above)
        # or a 409 while the first attempt runs costs nothing, and must never be
        # refused, or a retry wouldn't always get its answer. Per customer, not
        # per conversation, so new conversations don't get around it. Inside the
        # lock, after reads only, so hit()'s commit commits nothing else.
        limit(db, MESSAGES_PER_CUSTOMER, str(customer.id), now)
        try:
            if first is None:
                result = run_turn(db, client, business, customer.id, body.text,
                                  conversation_id=str(conv_id), now=now,
                                  idempotency_key=idempotency_key)
            else:
                # The first attempt saved the message and died before replying:
                # finish that turn (text=None), don't save the message again.
                result = run_turn(db, client, business, customer.id, None,
                                  conversation_id=str(conv_id), now=now)
        except Exception:
            # A bug or the database failing mid-turn. The loop already handles
            # the model being down and tools failing, so this is rare. Anything
            # that committed (a hold, a release) is kept: say so, and the page
            # refreshes its bookings. A retry with the same key finishes the turn.
            logger.exception("turn failed (conversation=%s)", conv_id)
            db.rollback()
            raise ApiError(500, "turn_failed",
                           "Something went wrong while answering. Anything already done, "
                           "like a held slot, is kept: check your bookings, or send the "
                           "message again.") from None
        try:
            return _reply(db, business, customer, conv_id, result.reply, now)
        except Exception:
            # The turn finished and its reply is saved; only describing the hold
            # failed. Same friendly 500: a retry gets the stored reply back.
            logger.exception("turn done, but building the response failed (conversation=%s)",
                             conv_id)
            raise ApiError(500, "turn_failed",
                           "Something went wrong while answering. Anything already done, "
                           "like a held slot, is kept: check your bookings, or send the "
                           "message again.") from None


def _reply(db: Session, business: Business, customer: Customer, conv_id: uuid.UUID,
           reply: str, now: datetime) -> ReplyOut:
    held = live_hold_id(db, business, customer.id, now)    # the same read the loop uses
    return ReplyOut(conversation_id=str(conv_id), reply=reply,
                    held_booking=describe_booking(db, held, business, now) if held else None)


@router.get("/conversations/{conversation_id}/messages")
def history(conversation_id: str,
            before: int | None = Query(default=None, ge=1),
            limit: int = Query(default=PAGE_SIZE, ge=1, le=100),
            customer: Customer = Depends(current_customer),
            business: Business = Depends(current_business),
            db: Session = Depends(get_db)) -> HistoryOut:
    conversation = _own(db, business, customer, conversation_id)
    tz = ZoneInfo(business.time_zone)
    # Only what the customer saw: their messages, and the model's final replies
    # (text and no tool calls; fallbacks count). Tool calls, tool results and any
    # words the model said alongside a tool call are its working, not the chat.
    shown = or_(
        Message.role == "user",
        and_(Message.role == "model",
             func.coalesce(Message.content["text"].astext, "") != "",
             func.coalesce(func.jsonb_array_length(Message.content["tool_calls"]), 0) == 0),
    )
    query = select(Message).where(Message.conversation_id == conversation.id, shown)
    if before is not None:
        query = query.where(Message.id < before)
    # Keyset pagination: newest first, one extra row to learn if there's more.
    # "id < before" stays right while new messages arrive, which an OFFSET wouldn't.
    rows = db.scalars(query.order_by(Message.id.desc()).limit(limit + 1)).all()
    page, more = rows[:limit], len(rows) > limit
    return HistoryOut(
        messages=[ChatMessageOut(id=m.id, role="customer" if m.role == "user" else "assistant",
                                 text=m.content["text"], sent_at=local_text(m.created_at, tz))
                  for m in reversed(page)],
        older=page[-1].id if more else None,
    )
