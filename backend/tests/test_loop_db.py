"""The agent loop, with a fake model that returns scripted turns.

No real model is called, so these tests are fast, free and the same every run.
The fake also records what it was sent, so the tests can check what the model
would have seen each round.
"""

from datetime import datetime, time, timedelta
from types import SimpleNamespace
from typing import Any
from zoneinfo import ZoneInfo

import pytest
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.agent import loop
from app.agent.loop import (
    STUCK_REPLY, UNAVAILABLE_REPLY, ConversationNotFound, ModelTurn, ToolCall, run_turn,
)
from app.agent.tools import ToolSpec
from app.db.models import (
    Booking, Business, Conversation, Customer, Message, Service, Staff, StaffService,
    WorkingHours,
)

DENVER = ZoneInfo("America/Denver")
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=DENVER)


class FakeModel:
    """Returns the scripted turns in order and records every request.

    Every FakeModel must use up its whole script: the loop catches any error from
    generate() as "model down", so a test with one call too many or too few could
    otherwise still pass. The autouse fixture below checks this after each test."""

    made: list["FakeModel"] = []

    def __init__(self, *turns: ModelTurn | Exception, db: Session | None = None):
        self.turns = list(turns)
        self.requests: list[dict[str, Any]] = []
        self.db = db                      # if given, record whether a transaction was open
        self.in_transaction: list[bool] = []
        FakeModel.made.append(self)

    def generate(self, system: str, tools: list[ToolSpec],
                 history: list[dict[str, Any]]) -> ModelTurn:
        self.requests.append({"system": system, "tools": [t.name for t in tools],
                              "history": [dict(m) for m in history]})
        if self.db is not None:
            self.in_transaction.append(self.db.in_transaction())
        assert self.turns, "the loop called the model more times than the test scripted"
        turn = self.turns.pop(0)
        if isinstance(turn, Exception):
            raise turn
        return turn


@pytest.fixture(autouse=True)
def every_script_used_up():
    FakeModel.made.clear()
    yield
    leftovers = [m.turns for m in FakeModel.made if m.turns]
    assert not leftovers, f"scripted turns never used: {leftovers}"


def says(text: str) -> ModelTurn:
    return ModelTurn(text=text)


def asks(*calls: tuple[str, dict[str, Any], str | None]) -> ModelTurn:
    return ModelTurn(text=None, tool_calls=[ToolCall(id=i, name=n, args=a) for n, a, i in calls])


@pytest.fixture
def salon(db: Session) -> SimpleNamespace:
    business = Business(name="Test Salon", time_zone="America/Denver")
    db.add(business)
    db.flush()
    sam = Staff(business_id=business.id, name="Sam")
    haircut = Service(business_id=business.id, name="Haircut", duration_minutes=30, price_cents=4500)
    ava = Customer(name="Ava", email="ava@test.example", password_hash="not-a-real-hash")
    ben = Customer(name="Ben", email="ben@test.example", password_hash="not-a-real-hash")
    db.add_all([sam, haircut, ava, ben])
    db.flush()
    db.add_all([
        StaffService(staff_id=sam.id, service_id=haircut.id),
        WorkingHours(staff_id=sam.id, weekday=1, start_time=time(17), end_time=time(18)),
    ])
    db.commit()
    return SimpleNamespace(db=db, business=business, sam=sam, haircut=haircut, ava=ava, ben=ben)


def turn(salon, model, text, conversation_id=None, customer=None):
    return run_turn(salon.db, model, salon.business, (customer or salon.ava).id, text,
                    conversation_id=conversation_id, now=NOW)


def stored(salon, conversation_id) -> list[tuple[str, dict[str, Any]]]:
    rows = salon.db.scalars(select(Message).where(Message.conversation_id == conversation_id)
                            .order_by(Message.id)).all()
    return [(m.role, m.content) for m in rows]


# --- the happy paths ------------------------------------------------------------------

def test_plain_answer_takes_one_round(salon):
    model = FakeModel(says("Hi! What can I book for you?"))
    result = turn(salon, model, "hello")
    assert (result.reply, result.rounds, result.tools_run) == ("Hi! What can I book for you?", 1, [])
    assert [role for role, _ in stored(salon, result.conversation_id)] == ["user", "model"]
    # What the model was sent: the rules (with the salon), the whole menu, the message.
    request = model.requests[0]
    assert "Test Salon" in request["system"]
    assert request["tools"] == ["list_services", "search_availability", "hold_slot", "release_hold"]
    assert request["history"] == [{"role": "user", "content": {"text": "hello"}}]


def test_three_rounds_list_services_then_search_then_answer(salon):
    model = FakeModel(
        asks(("list_services", {}, "call_A")),
        asks(("search_availability",
              {"service_id": salon.haircut.id, "date_from": "2026-12-15",
               "earliest_start": "17:00"}, "call_B")),
        says("Sam has 5:00 and 5:30 PM. Which one?"),
    )
    result = turn(salon, model, "haircut next tuesday after 5")
    assert result.rounds == 3
    assert result.tools_run == ["list_services", "search_availability"]
    assert result.reply == "Sam has 5:00 and 5:30 PM. Which one?"

    roles = [role for role, _ in stored(salon, result.conversation_id)]
    assert roles == ["user", "model", "tool", "model", "tool", "model"]

    # Round 3 saw everything: the question, both requests and both results.
    history = model.requests[2]["history"]
    assert [m["role"] for m in history] == ["user", "model", "tool", "model", "tool"]
    search_result = history[4]["content"]["results"][0]
    assert search_result["id"] == "call_B"
    assert [s["label"] for s in search_result["result"]["slots"]] == [
        "Tue Dec 15, 5:00 PM", "Tue Dec 15, 5:15 PM", "Tue Dec 15, 5:30 PM"]


def test_two_calls_in_one_round_get_two_results(salon):
    model = FakeModel(
        asks(("list_services", {}, "call_1"), ("list_services", {}, "call_2")),
        says("We offer haircuts."),
    )
    result = turn(salon, model, "what do you offer?")
    tool_message = stored(salon, result.conversation_id)[2][1]
    assert [r["id"] for r in tool_message["results"]] == ["call_1", "call_2"]
    assert result.rounds == 2


def test_the_next_message_continues_the_same_conversation(salon):
    first = turn(salon, FakeModel(says("Hi!")), "hello")
    model = FakeModel(says("Sure."))
    second = turn(salon, model, "a haircut please", conversation_id=first.conversation_id)
    assert second.conversation_id == first.conversation_id
    assert [m["role"] for m in model.requests[0]["history"]] == ["user", "model", "user"]


# --- ids --------------------------------------------------------------------------------

def test_a_call_without_an_id_gets_one_and_its_result_matches(salon):
    model = FakeModel(asks(("list_services", {}, None)), says("Done."))
    result = turn(salon, model, "services?")
    messages = stored(salon, result.conversation_id)
    call = messages[1][1]["tool_calls"][0]
    assert call["id"].startswith("gen_") and call["generated"] is True
    assert messages[2][1]["results"][0]["id"] == call["id"]
    assert messages[2][1]["results"][0]["generated"] is True


def test_tools_get_the_real_conversation_id_and_call_id(salon, monkeypatch):
    seen = []
    real_run_tool = loop.run_tool

    def spy(name, args, ctx):
        seen.append((ctx.conversation_id, ctx.tool_call_id, ctx.customer_id))
        return real_run_tool(name, args, ctx)

    monkeypatch.setattr(loop, "run_tool", spy)
    result = turn(salon, FakeModel(asks(("list_services", {}, "call_X")), says("ok")), "hi")
    assert seen == [(result.conversation_id, "call_X", salon.ava.id)]


# --- when things go wrong ---------------------------------------------------------------

def test_a_model_that_never_stops_asking_is_cut_off(salon):
    model = FakeModel(*[asks(("list_services", {}, f"c{i}")) for i in range(loop.MAX_ROUNDS)])
    result = turn(salon, model, "hi")
    assert result.reply == STUCK_REPLY
    assert result.rounds == loop.MAX_ROUNDS
    assert len(model.requests) == loop.MAX_ROUNDS
    last_role, last = stored(salon, result.conversation_id)[-1]
    assert last_role == "model" and last["fallback"] is True


def test_model_down_gives_a_polite_reply_and_keeps_the_message(salon):
    result = turn(salon, FakeModel(RuntimeError("503 from the API")), "hello")
    assert result.reply == UNAVAILABLE_REPLY
    messages = stored(salon, result.conversation_id)
    assert messages[0] == ("user", {"text": "hello"})
    assert messages[1][1]["fallback"] is True


@pytest.mark.parametrize("empty", [says("   "), ModelTurn(text=None, raw={"role": "model"})])
def test_an_empty_answer_is_not_saved_only_the_fallback_is(salon, empty):
    result = turn(salon, FakeModel(empty), "hello")
    assert result.reply == STUCK_REPLY
    messages = stored(salon, result.conversation_id)
    # One model message, the fallback: an empty turn would break every later turn.
    assert [role for role, _ in messages] == ["user", "model"]
    assert messages[1][1]["fallback"] is True


def test_model_down_in_a_later_round_keeps_the_earlier_rounds(salon):
    model = FakeModel(asks(("list_services", {}, "c1")), RuntimeError("timeout"))
    result = turn(salon, model, "services?")
    assert result.reply == UNAVAILABLE_REPLY
    roles = [role for role, _ in stored(salon, result.conversation_id)]
    assert roles == ["user", "model", "tool", "model"]   # the last is the fallback


def test_a_tool_crash_mid_round_still_answers_every_call(salon, monkeypatch):
    from dataclasses import replace
    from app.agent import tools

    def broken(args, ctx):
        raise RuntimeError("boom")

    monkeypatch.setitem(tools.TOOLS, "search_availability",
                        replace(tools.TOOLS["search_availability"], handler=broken))
    model = FakeModel(
        asks(("search_availability", {}, "c1"), ("list_services", {}, "c2")),
        says("Sorry, something went wrong with the search."),
    )
    result = turn(salon, model, "haircut")
    results = stored(salon, result.conversation_id)[2][1]["results"]
    assert [r["id"] for r in results] == ["c1", "c2"]
    assert results[0]["result"]["error"] == "internal_error"
    assert "services" in results[1]["result"]


def test_no_transaction_is_open_while_waiting_on_the_model(salon):
    model = FakeModel(asks(("list_services", {}, "c1")), says("Haircut."), db=salon.db)
    turn(salon, model, "services?")
    assert model.in_transaction == [False, False]


def test_tool_errors_go_back_to_the_model_not_the_customer(salon):
    model = FakeModel(
        asks(("search_availability", {"service_id": salon.haircut.id, "date_from": "tuesday"}, "c1")),
        says("Which date?"),
    )
    result = turn(salon, model, "haircut")
    error = model.requests[1]["history"][2]["content"]["results"][0]["result"]
    assert error["error"] == "invalid_arguments"
    assert result.reply == "Which date?"


# --- ownership --------------------------------------------------------------------------

def test_someone_elses_conversation_is_not_found(salon):
    avas = turn(salon, FakeModel(says("Hi Ava")), "hello")
    with pytest.raises(ConversationNotFound):
        turn(salon, FakeModel(), "show me", conversation_id=avas.conversation_id,
             customer=salon.ben)


def test_a_conversation_from_another_salon_is_not_found(salon):
    other = Business(name="Other Salon", time_zone="America/Denver")
    salon.db.add(other)
    salon.db.flush()
    elsewhere = Conversation(business_id=other.id, customer_id=salon.ava.id)  # Ava's, but not here
    salon.db.add(elsewhere)
    salon.db.commit()
    with pytest.raises(ConversationNotFound):
        turn(salon, FakeModel(), "hi", conversation_id=str(elsewhere.id))


@pytest.mark.parametrize("bad_id", ["not-a-uuid", "00000000-0000-0000-0000-000000000000"])
def test_unknown_conversation_id_is_not_found(salon, bad_id):
    with pytest.raises(ConversationNotFound):
        turn(salon, FakeModel(), "hi", conversation_id=bad_id)


# --- recovering from a crash ------------------------------------------------------------

def test_calls_left_without_results_are_finished_with_the_same_ids(salon, monkeypatch):
    # A crash after the model asked, before the results were saved:
    conversation = Conversation(business_id=salon.business.id, customer_id=salon.ava.id)
    salon.db.add(conversation)
    salon.db.flush()
    salon.db.add_all([
        Message(conversation_id=conversation.id, role="user", content={"text": "services?"}),
        Message(conversation_id=conversation.id, role="model", content={
            "text": None, "raw": None,
            "tool_calls": [{"id": "call_lost", "name": "list_services", "args": {}}]}),
    ])
    salon.db.commit()

    seen = []
    real_run_tool = loop.run_tool

    marker_saved_first = []
    marker_committed = []

    def spy(name, args, ctx):
        seen.append(ctx.tool_call_id)
        # While the call runs, the marker must already be COMMITTED, not just
        # flushed: only a committed marker survives the process dying. Right
        # after a commit the session has no open transaction, and nothing between
        # that commit and this call touches the database, so this is the check.
        # (Asked before the spy runs a query of its own, which would open one.)
        marker_committed.append(not ctx.db.in_transaction())
        stored_call = ctx.db.scalars(select(Message).where(
            Message.conversation_id == conversation.id, Message.role == "model")
            .order_by(Message.id.desc())).first()
        marker_saved_first.append(stored_call.content.get("repair_started"))
        return real_run_tool(name, args, ctx)

    monkeypatch.setattr(loop, "run_tool", spy)
    model = FakeModel(says("We offer haircuts."))
    result = turn(salon, model, "hello?", conversation_id=str(conversation.id))

    assert seen == ["call_lost"]          # the SAME id: a writing tool gets the same key
    assert marker_saved_first == [True]
    assert marker_committed == [True]
    roles = [role for role, _ in stored(salon, conversation.id)]
    # The result is filled in, then a fallback reply closes that old turn, so
    # the new message never follows the tool results directly.
    assert roles == ["user", "model", "tool", "model", "user", "model"]
    assert stored(salon, conversation.id)[3][1]["fallback"] is True
    finished = stored(salon, conversation.id)[2][1]["results"][0]
    assert finished["id"] == "call_lost" and "services" in finished["result"]
    assert result.tools_run == ["list_services"]

    # A second turn finds nothing left to finish: still exactly one tool message.
    turn(salon, FakeModel(says("Anything else?")), "thanks", conversation_id=str(conversation.id))
    assert [role for role, _ in stored(salon, conversation.id)].count("tool") == 1


def test_a_repair_that_already_crashed_once_is_not_retried(salon, monkeypatch):
    conversation = _conversation_ending_with(salon, Message(role="model", content={
        "text": None, "raw": None, "repair_started": True,
        "tool_calls": [{"id": "call_poison", "name": "list_services", "args": {}}]}))
    monkeypatch.setattr(loop, "run_tool", lambda *a: pytest.fail("must not run again"))
    done = turn(salon, FakeModel(says("Sorry about that.")), "hello?",
                conversation_id=str(conversation.id))
    result = stored(salon, conversation.id)[2][1]["results"][0]
    assert result["id"] == "call_poison" and result["result"]["error"] == "internal_error"
    assert done.tools_run == []           # nothing actually ran


def test_a_stored_call_without_an_id_is_not_given_a_new_key(salon, monkeypatch):
    conversation = _conversation_ending_with(salon, Message(role="model", content={
        "text": None, "raw": None,
        "tool_calls": [{"name": "list_services", "args": {}}]}))   # damaged: no id
    monkeypatch.setattr(loop, "run_tool", lambda *a: pytest.fail("must not run with an invented id"))
    turn(salon, FakeModel(says("Sorry.")), "hello?", conversation_id=str(conversation.id))
    result = stored(salon, conversation.id)[2][1]["results"][0]
    assert result["result"]["error"] == "internal_error"


@pytest.mark.parametrize("last", [
    Message(role="tool", content={"results": []}),
    Message(role="user", content={"text": "hi"}),
    Message(role="model", content={"text": "Sorry", "tool_calls": [], "raw": None, "fallback": True}),
])
def test_nothing_to_finish_when_the_last_message_is_not_an_open_call(salon, last):
    conversation = _conversation_ending_with(salon, last)
    before = len(stored(salon, conversation.id))
    turn(salon, FakeModel(says("ok")), "hello", conversation_id=str(conversation.id))
    roles = [role for role, _ in stored(salon, conversation.id)][before:]
    assert "tool" not in roles            # no tool message was added
    # After an unanswered turn (ends in tool or user), a fallback closes it first.
    assert roles == (["user", "model"] if last.role == "model" else ["model", "user", "model"])


def _conversation_ending_with(salon, last: Message) -> Conversation:
    conversation = Conversation(business_id=salon.business.id, customer_id=salon.ava.id)
    salon.db.add(conversation)
    salon.db.flush()
    salon.db.add(Message(conversation_id=conversation.id, role="user", content={"text": "services?"}))
    salon.db.flush()
    last.conversation_id = conversation.id
    salon.db.add(last)
    salon.db.commit()
    return conversation


# --- history ----------------------------------------------------------------------------

def test_history_is_cut_at_a_customer_message(salon, monkeypatch):
    monkeypatch.setattr(loop, "MAX_HISTORY", 4)
    first = turn(salon, FakeModel(asks(("list_services", {}, "c1")), says("Haircut.")), "services?")
    model = FakeModel(says("Sure."))
    turn(salon, model, "book one", conversation_id=first.conversation_id)
    # Stored: user, model(call), tool, model, user. The newest 4 start with the model's
    # call; the cut moves forward to the next customer message instead of starting
    # mid-exchange.
    history = model.requests[0]["history"]
    assert history[0]["role"] == "user"
    assert [m["role"] for m in history] == ["user"]


def test_history_keeps_the_newest_messages_and_cuts_nothing_needlessly(salon, monkeypatch):
    monkeypatch.setattr(loop, "MAX_HISTORY", 4)
    first = turn(salon, FakeModel(says("Hi!")), "one")
    second = turn(salon, FakeModel(says("Sure.")), "two", conversation_id=first.conversation_id)
    model = FakeModel(says("Done."))
    turn(salon, model, "three", conversation_id=second.conversation_id)
    # Stored: one, Hi!, two, Sure., three. The newest 4 start at "Hi!", so the cut
    # moves to "two"; "one" (the oldest) is the message dropped.
    texts = [m["content"]["text"] for m in model.requests[0]["history"]]
    assert texts == ["two", "Sure.", "three"]


def test_short_history_is_sent_whole(salon):
    first = turn(salon, FakeModel(says("Hi!")), "one")
    model = FakeModel(says("Sure."))
    turn(salon, model, "two", conversation_id=first.conversation_id)
    assert [m["content"]["text"] for m in model.requests[0]["history"]] == ["one", "Hi!", "two"]


def test_naive_now_is_refused(salon):
    with pytest.raises(ValueError):
        run_turn(salon.db, FakeModel(), salon.business, salon.ava.id, "hi",
                 now=datetime(2026, 12, 14, 12, 0))


# --- holds through the loop -------------------------------------------------------------

SLOT = "2026-12-15T17:30"


def _hold_args(salon):
    return {"service_id": salon.haircut.id, "staff_id": salon.sam.id, "starts_at": SLOT}


def _avas_booking(salon):
    return salon.db.scalars(select(Booking).where(Booking.customer_id == salon.ava.id)).one()


def _held_conversation(salon):
    """Turn 1: Ava holds 5:30 with Sam. Returns that turn's result."""
    return turn(salon, FakeModel(asks(("hold_slot", _hold_args(salon), "call_H")), says("Held.")),
                "5:30 with Sam")


def test_a_hold_sets_held_booking_id_for_the_confirm_button(salon):
    result = _held_conversation(salon)
    assert result.held_booking_id == _avas_booking(salon).id
    assert result.tools_run == ["hold_slot"]


def test_the_button_stays_on_later_turns_while_the_hold_is_live(salon):
    first = _held_conversation(salon)
    later = turn(salon, FakeModel(says("Anything else?")), "thanks",
                 conversation_id=first.conversation_id)
    assert later.held_booking_id == first.held_booking_id


def test_a_refused_second_hold_still_shows_the_existing_hold(salon):
    first = _held_conversation(salon)
    again = turn(salon, FakeModel(asks(("hold_slot", _hold_args(salon), "call_K")),
                                  says("You already hold that.")),
                 "5:30 with Sam again", conversation_id=first.conversation_id)
    refusal = stored(salon, first.conversation_id)[-2][1]["results"][0]["result"]
    assert refusal["error"] == "active_hold_exists"
    assert again.held_booking_id == first.held_booking_id   # she can still confirm it


def test_hold_then_release_in_the_same_turn_clears_the_button(salon):
    model = FakeModel(
        asks(("hold_slot", _hold_args(salon), "call_H")),
        asks(("release_hold", {"booking_id": None}, "call_R")),   # filled in below
        says("Released."),
    )
    # The model learns the booking id from the hold's result, so script round 2
    # after round 1 has run: replace the placeholder when the model is asked.
    real_generate = model.generate

    def generate(system, tools, history):
        if len(model.requests) == 1:
            booking_id = history[-1]["content"]["results"][0]["result"]["booking_id"]
            next_turn = model.turns[0]
            assert isinstance(next_turn, ModelTurn)
            next_turn.tool_calls[0].args["booking_id"] = booking_id
        return real_generate(system, tools, history)

    model.generate = generate          # type: ignore[method-assign]
    result = turn(salon, model, "hold 5:30 with Sam... actually no")
    assert result.tools_run == ["hold_slot", "release_hold"]
    assert result.held_booking_id is None
    assert _avas_booking(salon).status == "released"


def test_a_release_in_a_later_turn_clears_the_button(salon):
    first = _held_conversation(salon)
    model = FakeModel(asks(("release_hold", {"booking_id": first.held_booking_id}, "call_R")),
                      says("Released."))
    second = turn(salon, model, "never mind", conversation_id=first.conversation_id)
    assert second.held_booking_id is None
    assert _avas_booking(salon).status == "released"


def test_an_expired_hold_shows_no_button(salon):
    first = _held_conversation(salon)
    later = run_turn(salon.db, FakeModel(says("Hi again")), salon.business, salon.ava.id, "hi",
                     conversation_id=first.conversation_id, now=NOW + timedelta(minutes=10))
    assert later.held_booking_id is None


@pytest.mark.parametrize("after_the_hold", ["model_down", "empty_answer", "out_of_rounds"])
def test_a_hold_keeps_its_button_on_every_fallback(salon, after_the_hold):
    hold_turn = asks(("hold_slot", _hold_args(salon), "call_H"))
    if after_the_hold == "model_down":
        model = FakeModel(hold_turn, RuntimeError("503"))
        expected = UNAVAILABLE_REPLY
    elif after_the_hold == "empty_answer":
        model = FakeModel(hold_turn, says(""))
        expected = STUCK_REPLY
    else:
        model = FakeModel(hold_turn, *[asks(("list_services", {}, f"c{i}"))
                                       for i in range(loop.MAX_ROUNDS - 1)])
        expected = STUCK_REPLY
    result = turn(salon, model, "5:30 with Sam")
    assert result.reply == expected
    assert result.held_booking_id == _avas_booking(salon).id


def _crash_after_the_hold(salon, repair_already_died=False):
    """Turn 1 held and committed; then the server died before saving the tool
    result: keep only the customer's message and the model's hold request."""
    first = _held_conversation(salon)
    rows = salon.db.scalars(select(Message).where(Message.conversation_id == first.conversation_id)
                            .order_by(Message.id)).all()
    if repair_already_died:
        rows[1].content = {**rows[1].content, "repair_started": True}
    for m in rows[2:]:
        salon.db.delete(m)
    salon.db.commit()
    return first


def test_repair_of_a_hold_that_committed_replays_it_and_shows_the_button(salon):
    first = _crash_after_the_hold(salon)
    result = turn(salon, FakeModel(says("Yes, it's held.")), "did it work?",
                  conversation_id=first.conversation_id)
    holds = salon.db.scalars(select(Booking).where(Booking.customer_id == salon.ava.id)).all()
    assert len(holds) == 1                                  # replayed, not held twice
    assert result.held_booking_id == holds[0].id
    repaired = stored(salon, first.conversation_id)[2][1]["results"][0]["result"]
    assert repaired["status"] == "held" and "earlier attempt" in repaired["note"]


def test_a_give_up_repair_still_finds_a_committed_hold(salon):
    first = _crash_after_the_hold(salon, repair_already_died=True)
    result = turn(salon, FakeModel(says("It's held.")), "hello?",
                  conversation_id=first.conversation_id)
    repaired = stored(salon, first.conversation_id)[2][1]["results"][0]["result"]
    assert repaired["status"] == "held"                     # not "couldn't finish"
    assert result.held_booking_id == first.held_booking_id
    assert result.tools_run == []                           # nothing was run again


def test_a_give_up_repair_of_a_hold_that_never_committed_says_so(salon):
    conversation = _conversation_ending_with(salon, Message(role="model", content={
        "text": None, "raw": None, "repair_started": True,
        "tool_calls": [{"id": "call_H", "name": "hold_slot", "args": _hold_args(salon)}]}))
    result = turn(salon, FakeModel(says("Sorry, that didn't go through.")), "hello?",
                  conversation_id=str(conversation.id))
    repaired = stored(salon, conversation.id)[2][1]["results"][0]["result"]
    assert repaired["error"] == "internal_error" and "couldn't finish" in repaired["message"]
    assert result.held_booking_id is None


def test_a_give_up_repair_survives_recover_itself_failing(salon, monkeypatch):
    from dataclasses import replace
    from app.agent import tools

    def broken(args, ctx):
        ctx.db.execute(select(1).where(text("no_such_column = 1")))   # a real database error

    monkeypatch.setitem(tools.TOOLS, "hold_slot", replace(tools.TOOLS["hold_slot"], recover=broken))
    first = _crash_after_the_hold(salon, repair_already_died=True)
    result = turn(salon, FakeModel(says("Sorry.")), "hello?", conversation_id=first.conversation_id)
    repaired = stored(salon, first.conversation_id)[2][1]["results"][0]["result"]
    assert repaired["error"] == "internal_error"            # fell back to "couldn't finish"
    assert result.held_booking_id == first.held_booking_id  # the session still worked


def test_a_give_up_repair_never_says_a_known_hold_failed(salon, monkeypatch):
    from app.agent import tools

    def db_error(ctx, booking_id):
        ctx.db.execute(select(1).where(text("no_such_column = 1")))

    monkeypatch.setattr(tools, "_current_status", db_error)
    first = _crash_after_the_hold(salon, repair_already_died=True)
    result = turn(salon, FakeModel(says("It may be held.")), "hello?",
                  conversation_id=first.conversation_id)
    repaired = stored(salon, first.conversation_id)[2][1]["results"][0]["result"]
    assert repaired["status"] == "unknown"                  # not "couldn't finish"
    assert result.held_booking_id == first.held_booking_id  # and the button agrees it exists


def test_the_turn_ends_with_no_open_transaction(salon):
    _held_conversation(salon)
    assert not salon.db.in_transaction()


def test_a_give_up_repair_finds_a_committed_release(salon):
    first = _held_conversation(salon)
    booking_id = first.held_booking_id
    turn(salon, FakeModel(asks(("release_hold", {"booking_id": booking_id}, "call_R")),
                          says("Released.")),
         "never mind", conversation_id=first.conversation_id)
    rows = salon.db.scalars(select(Message).where(Message.conversation_id == first.conversation_id)
                            .order_by(Message.id)).all()
    release_request = rows[-3]                               # the model's release_hold call
    release_request.content = {**release_request.content, "repair_started": True}
    for m in rows[-2:]:
        salon.db.delete(m)
    salon.db.commit()

    turn(salon, FakeModel(says("It's released.")), "hello?", conversation_id=first.conversation_id)
    repaired = [r for role, c in stored(salon, first.conversation_id) if role == "tool"
                for r in c["results"]][-1]["result"]
    assert repaired == {"booking_id": booking_id, "status": "released"}   # not "couldn't finish"
