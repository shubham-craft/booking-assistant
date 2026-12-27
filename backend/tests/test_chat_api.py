"""The chat endpoints, through real HTTP requests, with a scripted model.

The salon is the one in test_read_api.py (Priya and Sam cut hair on Tuesday;
now = Monday 2026-12-14 12:00 Denver). FakeModel is the loop tests' scripted
model: every scripted turn must be used, so a test that expects "no model call"
fails if one happens.
"""

import uuid
from datetime import timedelta

import pytest
from sqlalchemy import func, select, text

from app.agent import loop
from app.api import chat
from app.api.chat import get_model_client
from app.db.models import Booking, Conversation, Message
from app.main import app
from app.ratelimit import Limit
from test_loop_db import FakeModel, asks, says, every_script_used_up  # noqa: F401  (fixture)
from test_read_api import NOW, client, log_in, salon  # noqa: F401  (fixtures)


class NoModel:
    """The default in every test here. With a real key in .env, a test that
    forgot use(...) would otherwise quietly call real Gemini. pytest.fail raises
    a BaseException, so the loop's "model is down" catch can't swallow it."""

    def generate(self, system, tools, history):
        pytest.fail("this test reached the model without scripting it: call use(FakeModel(...))")


@pytest.fixture(autouse=True)
def never_the_real_model():
    # The client fixture clears every override after each test.
    app.dependency_overrides[get_model_client] = lambda: NoModel()


def use(model: FakeModel) -> FakeModel:
    app.dependency_overrides[get_model_client] = lambda: model
    return model


@pytest.fixture
def ava(client, salon):
    log_in(client, salon.db, salon.ava)
    return salon.ava


@pytest.fixture
def conv(client, ava) -> str:
    response = client.post("/conversations")
    assert response.status_code == 201
    return response.json()["id"]


def send(client, conv, text, key="m-1"):
    headers = {"Idempotency-Key": key} if key is not None else {}
    return client.post(f"/conversations/{conv}/messages", json={"text": text}, headers=headers)


def messages(db, conv) -> list[tuple[str, dict]]:
    rows = db.scalars(select(Message).where(Message.conversation_id == uuid.UUID(conv))
                      .order_by(Message.id)).all()
    return [(m.role, m.content) for m in rows]


def hold_call(salon, call_id="call_1"):
    return asks(("hold_slot", {"service_id": salon.haircut.id, "staff_id": salon.priya.id,
                               "starts_at": "2026-12-15T10:00"}, call_id))


# --- starting a conversation -------------------------------------------------------

def test_a_conversation_belongs_to_the_logged_in_customer(client, salon, ava, conv):
    row = salon.db.get(Conversation, uuid.UUID(conv))
    assert (row.customer_id, row.business_id) == (ava.id, salon.business.id)


def test_chat_needs_a_login(client, salon):
    assert client.post("/conversations").status_code == 401
    fake = str(uuid.uuid4())
    assert client.post(f"/conversations/{fake}/messages", json={"text": "hi"},
                       headers={"Idempotency-Key": "k"}).status_code == 401
    assert client.get(f"/conversations/{fake}/messages").status_code == 401


# --- sending a message ---------------------------------------------------------------

def test_a_message_gets_the_reply(client, salon, conv):
    use(FakeModel(says("Hi! What can I book for you?")))
    response = send(client, conv, "  hello  ")
    assert response.status_code == 200
    assert response.json() == {"conversation_id": conv, "reply": "Hi! What can I book for you?",
                               "held_booking": None}
    saved = salon.db.scalars(select(Message).where(Message.role == "user")).one()
    assert (saved.content["text"], saved.idempotency_key) == ("hello", "m-1")   # stripped


def test_a_hold_made_in_chat_comes_back_with_its_countdown(client, salon, conv):
    use(FakeModel(hold_call(salon), says("Held Tuesday at 10 with Priya. Tap Confirm.")))
    body = send(client, conv, "Tuesday 10am haircut with Priya").json()
    held = body["held_booking"]
    assert (held["status"], held["starts_at"], held["stylist"]) == ("held", "2026-12-15T10:00", "Priya")
    assert held["hold_seconds_left"] == 300


@pytest.mark.parametrize("text, says_", [
    ("   ", "say something"),
    ("x" * 2001, "at most 2000"),
])
def test_a_blank_or_huge_message_is_a_400(client, salon, conv, text, says_):
    response = send(client, conv, text)
    assert response.status_code == 400
    assert says_ in response.json()["error"]["message"]


def test_a_customer_id_in_the_body_is_a_400(client, salon, conv):
    # Identity comes from the session at this door too.
    response = client.post(f"/conversations/{conv}/messages", headers={"Idempotency-Key": "k"},
                           json={"text": "hi", "customer_id": salon.ben.id})
    assert response.status_code == 400
    assert response.json()["error"]["message"].startswith("customer_id")


def test_a_failure_after_the_turn_is_the_friendly_500_and_the_retry_gets_the_reply(
        client, salon, conv, monkeypatch):
    use(FakeModel(hold_call(salon), says("Held. Tap Confirm.")))
    real = chat.describe_booking
    monkeypatch.setattr(chat, "describe_booking", lambda *a: (_ for _ in ()).throw(RuntimeError()))
    response = send(client, conv, "Tuesday 10am")
    assert (response.status_code, response.json()["error"]["code"]) == (500, "turn_failed")
    monkeypatch.setattr(chat, "describe_booking", real)
    retry = send(client, conv, "Tuesday 10am").json()           # no model call: stored reply
    assert retry["reply"] == "Held. Tap Confirm." and retry["held_booking"]["status"] == "held"


@pytest.mark.parametrize("key", [None, "", "x" * 201])
def test_a_message_needs_a_usable_idempotency_key(client, salon, conv, key):
    response = send(client, conv, "hello", key=key)
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_idempotency_key"


@pytest.mark.parametrize("which", ["bens", "made up", "not a uuid"])
def test_someone_elses_conversation_is_a_404_like_a_missing_one(client, salon, ava, which):
    bens = Conversation(business_id=salon.business.id, customer_id=salon.ben.id)
    salon.db.add(bens)
    salon.db.commit()
    conv_id = {"bens": str(bens.id), "made up": str(uuid.uuid4()), "not a uuid": "42"}[which]
    sent = send(client, conv_id, "hello")
    read = client.get(f"/conversations/{conv_id}/messages")
    assert sent.status_code == read.status_code == 404
    assert sent.json()["error"]["code"] == "conversation_not_found"


def test_the_assistant_not_set_up_is_a_503(client, salon, conv, monkeypatch):
    del app.dependency_overrides[get_model_client]     # the real dependency, no key
    monkeypatch.setattr(chat, "_client", None)
    monkeypatch.setattr(chat.settings, "gemini_api_key", None)
    response = send(client, conv, "hello")
    assert response.status_code == 503
    assert response.json()["error"]["code"] == "assistant_unavailable"


# --- retries -------------------------------------------------------------------------

def test_a_retry_gets_the_same_reply_without_asking_the_model_again(client, salon, conv):
    use(FakeModel(says("Hi!")))          # exactly one scripted turn
    first = send(client, conv, "hello").json()
    again = send(client, conv, "hello")  # a lost response, sent again
    assert again.status_code == 200 and again.json() == first
    assert [role for role, _ in messages(salon.db, conv)] == ["user", "model"]   # once


def test_a_retry_reports_the_hold_as_it_is_now(client, salon, conv):
    use(FakeModel(hold_call(salon), says("Held. Tap Confirm.")))
    held = send(client, conv, "Tuesday 10am").json()["held_booking"]
    client.post(f"/bookings/{held['id']}/confirm")
    again = send(client, conv, "Tuesday 10am").json()
    assert again["reply"] == "Held. Tap Confirm." and again["held_booking"] is None   # no button


def test_an_answered_retry_needs_no_model_even_if_it_is_down(client, salon, conv):
    use(FakeModel(says("Hi!")))
    first = send(client, conv, "hello").json()
    app.dependency_overrides[get_model_client] = lambda: None     # no assistant now
    assert send(client, conv, "hello").json() == first              # still answered
    assert send(client, conv, "new question", key="m-2").status_code == 503


def test_the_same_key_for_a_different_message_is_a_422(client, salon, conv):
    use(FakeModel(says("Hi!")))
    send(client, conv, "hello")
    response = send(client, conv, "something else")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "idempotency_key_reused"


def test_a_turn_that_died_is_finished_by_the_retry(client, salon, conv, monkeypatch):
    # The first attempt saves the message, then breaks before the model is asked.
    def broken(*args, **kwargs):
        raise RuntimeError("the database went away")
    monkeypatch.setattr(loop, "build_system_prompt", broken)
    use(FakeModel())                         # never asked: it breaks before that
    response = send(client, conv, "hello")
    assert response.status_code == 500
    assert response.json()["error"]["code"] == "turn_failed"
    assert [role for role, _ in messages(salon.db, conv)] == ["user"]

    monkeypatch.undo()
    use(FakeModel(says("Hi! Sorry for the wait.")))
    retry = send(client, conv, "hello")
    assert retry.status_code == 200 and retry.json()["reply"] == "Hi! Sorry for the wait."
    assert [role for role, _ in messages(salon.db, conv)] == ["user", "model"]   # not saved twice


def test_a_crash_after_a_hold_keeps_the_hold_and_the_retry_finishes(client, salon, conv, monkeypatch):
    # The hold commits inside the tool; then saving its result fails.
    real_save = loop._save

    def save(db, conversation, role, content, idempotency_key=None):
        if role == "tool":
            raise RuntimeError("the database went away")
        return real_save(db, conversation, role, content, idempotency_key)
    monkeypatch.setattr(loop, "_save", save)
    use(FakeModel(hold_call(salon)))
    response = send(client, conv, "Tuesday 10am")
    assert response.status_code == 500
    assert "check your bookings" in response.json()["error"]["message"]
    held = client.get("/me/bookings").json()["bookings"]
    assert [b["status"] for b in held] == ["held"]                 # the hold is kept

    monkeypatch.undo()
    use(FakeModel(says("Held Tuesday at 10. Tap Confirm.")))
    retry = send(client, conv, "Tuesday 10am").json()
    assert retry["held_booking"]["id"] == held[0]["id"]           # the same hold, not a second
    assert salon.db.scalar(select(func.count()).select_from(Booking)) == 1


def test_a_new_message_after_a_dead_turn_never_follows_it_directly(client, salon, conv, monkeypatch):
    monkeypatch.setattr(loop, "build_system_prompt", lambda *a: (_ for _ in ()).throw(RuntimeError()))
    use(FakeModel())
    send(client, conv, "hello", key="m-1")
    monkeypatch.undo()
    model = use(FakeModel(says("Hi!")))
    send(client, conv, "are you there?", key="m-2")   # a new message, not a retry
    sent = [m["role"] for m in model.requests[0]["history"]]
    assert sent == ["user", "model", "user"]          # a fallback closed the dead turn
    assert messages(salon.db, conv)[1][1]["fallback"] is True


def test_a_retry_is_never_refused_by_the_limit(client, salon, conv, monkeypatch):
    # A retry that gets its stored reply calls no model, so it must not count
    # or be refused: a retry always gets its answer.
    monkeypatch.setattr(chat, "MESSAGES_PER_CUSTOMER",
                        Limit("chat-customer", 1, timedelta(minutes=10)))
    use(FakeModel(says("Hi!")))
    assert send(client, conv, "hello").status_code == 200
    for _ in range(3):
        retry = send(client, conv, "hello")
        assert retry.status_code == 200 and retry.json()["reply"] == "Hi!"
    assert send(client, conv, "a new question", key="m-2").status_code == 429


def test_a_busy_conversation_doesnt_use_up_the_limit(client, salon, conv, monkeypatch):
    monkeypatch.setattr(chat, "MESSAGES_PER_CUSTOMER",
                        Limit("chat-customer", 1, timedelta(minutes=10)))
    key = chat.lock_key(uuid.UUID(conv))
    with salon.db.get_bind().engine.connect() as other:          # a turn is running
        other.execute(text("SELECT pg_advisory_lock(:k)"), {"k": key})
        for _ in range(3):
            assert send(client, conv, "hello").status_code == 409
        other.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
    use(FakeModel(says("Hi!")))
    assert send(client, conv, "hello").status_code == 200        # the 409s didn't count


def test_messages_over_the_limit_are_a_429_before_the_model(client, salon, conv, monkeypatch):
    monkeypatch.setattr(chat, "MESSAGES_PER_CUSTOMER",
                        Limit("chat-customer", 2, timedelta(minutes=10)))
    use(FakeModel(says("one"), says("two")))      # a third model call would fail the test
    assert send(client, conv, "m0", key="k0").status_code == 200
    assert send(client, conv, "m1", key="k1").status_code == 200
    response = send(client, conv, "m2", key="k2")
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "too_many_attempts"
    assert "Retry-After" in response.headers
    # A new conversation doesn't get around it: the limit is per customer.
    other = client.post("/conversations").json()["id"]
    assert send(client, other, "hi", key="k3").status_code == 429


# --- one turn at a time ----------------------------------------------------------------

def test_a_second_tab_gets_a_409_while_a_turn_runs(client, salon, conv):
    # Hold this conversation's lock from another connection, as a running turn would.
    key = chat.lock_key(uuid.UUID(conv))
    engine = salon.db.get_bind().engine
    with engine.connect() as other:
        other.execute(text("SELECT pg_advisory_lock(:k)"), {"k": key})
        response = send(client, conv, "hello")
        other.execute(text("SELECT pg_advisory_unlock(:k)"), {"k": key})
    assert response.status_code == 409
    assert response.json()["error"]["code"] == "conversation_busy"
    assert messages(salon.db, conv) == []              # nothing saved


def test_the_lock_is_released_after_a_turn_even_one_that_failed(client, salon, conv, monkeypatch):
    monkeypatch.setattr(loop, "build_system_prompt", lambda *a: (_ for _ in ()).throw(RuntimeError()))
    use(FakeModel())
    assert send(client, conv, "hello").status_code == 500
    monkeypatch.undo()
    key = chat.lock_key(uuid.UUID(conv))
    with salon.db.get_bind().engine.connect() as other:
        free = other.execute(text("SELECT pg_try_advisory_lock(:k)"), {"k": key}).scalar_one()
        other.execute(text("SELECT pg_advisory_unlock_all()"))
    assert free is True


# --- history ---------------------------------------------------------------------------

def test_history_shows_only_what_the_customer_saw(client, salon, conv):
    working = hold_call(salon)
    working.text = "Let me check that for you."     # words alongside a tool call: not shown
    use(FakeModel(working, says("Held. Tap Confirm.")))
    send(client, conv, "Tuesday 10am")
    body = client.get(f"/conversations/{conv}/messages").json()
    assert [(m["role"], m["text"]) for m in body["messages"]] == [
        ("customer", "Tuesday 10am"), ("assistant", "Held. Tap Confirm.")]   # no tool working
    assert body["older"] is None
    assert len(body["messages"][0]["sent_at"]) == len("2026-12-14T12:00")


@pytest.mark.parametrize("params", [{"before": 0}, {"limit": 0}, {"limit": 101}, {"before": "x"}])
def test_bad_paging_is_a_400(client, salon, conv, params):
    response = client.get(f"/conversations/{conv}/messages", params=params)
    assert response.status_code == 400


def test_a_cursor_from_another_conversation_shows_nothing_of_it(client, salon, conv):
    use(FakeModel(says("Hi!"), says("Hello again!")))
    send(client, conv, "hello")
    other = client.post("/conversations").json()["id"]
    send(client, other, "second chat", key="m-2")
    newest_id = max(m["id"] for m in client.get(f"/conversations/{other}/messages").json()["messages"])
    page = client.get(f"/conversations/{conv}/messages", params={"before": newest_id + 1}).json()
    assert [m["text"] for m in page["messages"]] == ["hello", "Hi!"]   # only this conversation's


def test_history_pages_back_with_a_cursor(client, salon, conv):
    use(FakeModel(*[says(f"reply {i}") for i in range(3)]))
    for i in range(3):
        send(client, conv, f"message {i}", key=f"m-{i}")
    newest = client.get(f"/conversations/{conv}/messages", params={"limit": 4}).json()
    assert [m["text"] for m in newest["messages"]] == ["message 1", "reply 1", "message 2", "reply 2"]
    older = client.get(f"/conversations/{conv}/messages",
                       params={"limit": 4, "before": newest["older"]}).json()
    assert [m["text"] for m in older["messages"]] == ["message 0", "reply 0"]
    assert older["older"] is None
