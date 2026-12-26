"""Sign up, log in, log out and /me, through real HTTP requests.

FastAPI's TestClient sends requests straight to the app (no server running).
Two dependencies are swapped for the tests: the database session becomes the
test's rolled-back session, and the clock becomes one the test controls.
The client talks to https://testserver, so the Secure cookie behaves as it
would in a browser on HTTPS.
"""

from collections.abc import Iterator
from datetime import datetime, timedelta, timezone

import threading

import pytest
from argon2 import PasswordHasher
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app import auth
from app.api import errors
from app.api.deps import SESSION_COOKIE, current_owner, get_now
from app.auth import hash_password, password_matches
from app.db.models import Customer, LoginSession
from app.db.session import get_db
from app.main import app

NOW = datetime(2026, 12, 22, 17, 0, tzinfo=timezone.utc)


class Clock:
    def __init__(self) -> None:
        self.now = NOW


@pytest.fixture
def clock() -> Clock:
    return Clock()


@pytest.fixture
def client(db: Session, clock: Clock) -> Iterator[TestClient]:
    app.dependency_overrides[get_db] = lambda: db
    app.dependency_overrides[get_now] = lambda: clock.now
    with TestClient(app, base_url="https://testserver") as c:
        yield c
    app.dependency_overrides.clear()


@pytest.fixture
def ava(db: Session) -> Customer:
    customer = Customer(name="Ava", email="Ava@Example.com", password_hash=hash_password("correct-horse"))
    db.add(customer)
    db.commit()
    return customer


def sessions(db: Session) -> int:
    return db.scalar(select(func.count()).select_from(LoginSession)) or 0


# --- sign up --------------------------------------------------------------------------

def test_signup_creates_a_customer_and_logs_them_in(client, db):
    response = client.post("/auth/signup", json={
        "name": "Ben", "email": "ben@example.com", "password": "long-enough"})
    assert response.status_code == 201
    body = response.json()
    assert body == {"id": body["id"], "name": "Ben", "email": "ben@example.com", "role": "customer"}
    assert client.get("/me").json()["email"] == "ben@example.com"   # the cookie works
    stored = db.get(Customer, body["id"])
    assert stored is not None and stored.password_hash.startswith("$argon2id$")
    assert password_matches(stored.password_hash, "long-enough")


def test_signup_cannot_make_an_owner(client):
    response = client.post("/auth/signup", json={
        "name": "Mallory", "email": "m@example.com", "password": "long-enough", "role": "owner"})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_request"


def test_signup_with_a_taken_email_in_any_case_is_refused(client, ava):
    response = client.post("/auth/signup", json={
        "name": "Ava 2", "email": "ava@EXAMPLE.com", "password": "long-enough"})
    assert response.status_code == 409
    assert response.json() == {"error": {"code": "email_taken",
                                         "message": "An account with this email already exists."}}


@pytest.mark.parametrize("body, field", [
    ({"name": "B", "email": "ben@example.com", "password": "short"}, "password"),
    ({"name": "B", "email": "not-an-email", "password": "long-enough"}, "email"),
    ({"name": "", "email": "ben@example.com", "password": "long-enough"}, "name"),
    ({"name": "   ", "email": "ben@example.com", "password": "long-enough"}, "name"),
    ({"name": "B", "email": "ben@example.com", "password": "x" * 129}, "password"),
    ({"email": "ben@example.com", "password": "long-enough"}, "name"),
])
def test_signup_bad_input_is_a_400_in_the_one_error_shape(client, body, field):
    response = client.post("/auth/signup", json=body)
    assert response.status_code == 400
    error = response.json()["error"]
    assert error["code"] == "invalid_request" and error["message"].startswith(field)


# --- log in ---------------------------------------------------------------------------

def test_login_sets_a_safe_cookie_and_stores_only_a_hash(client, db, ava):
    response = client.post("/auth/login", json={"email": "ava@example.com",
                                                "password": "correct-horse"})
    assert response.status_code == 200 and response.json()["name"] == "Ava"
    cookie = response.headers["set-cookie"]
    for flag in ("HttpOnly", "Secure", "SameSite=lax", "Path=/", "Max-Age=604800"):
        assert flag.lower() in cookie.lower()
    token = client.cookies[SESSION_COOKIE]
    (row,) = db.scalars(select(LoginSession)).all()
    assert row.token_hash != token and len(row.token_hash) == 64    # sha256, not the token
    assert row.expires_at == NOW + timedelta(days=7)


@pytest.mark.parametrize("email, password", [
    ("ava@example.com", "wrong-password"),
    ("nobody@example.com", "correct-horse"),
])
def test_wrong_email_and_wrong_password_look_the_same(client, db, ava, email, password):
    response = client.post("/auth/login", json={"email": email, "password": password})
    assert response.status_code == 401
    assert response.json() == {"error": {"code": "invalid_login",
                                         "message": "Wrong email or password."}}
    assert sessions(db) == 0 and SESSION_COOKIE not in client.cookies


def test_an_old_non_argon2_hash_just_fails_to_match(client, db):
    db.add(Customer(name="Old", email="old@example.com", password_hash="mock_hash_for_dev"))
    db.commit()
    response = client.post("/auth/login", json={"email": "old@example.com",
                                                "password": "mock_hash_for_dev"})
    assert response.status_code == 401


def test_each_browser_gets_its_own_session(client, db, ava):
    for _ in range(2):
        client.cookies.clear()         # a phone, then a laptop: no cookie shared
        client.post("/auth/login", json={"email": "ava@example.com", "password": "correct-horse"})
    assert sessions(db) == 2


def test_logging_in_again_in_the_same_browser_ends_the_old_session(client, db, ava):
    client.post("/auth/login", json={"email": "ava@example.com", "password": "correct-horse"})
    old_token = client.cookies[SESSION_COOKIE]
    client.post("/auth/login", json={"email": "ava@example.com", "password": "correct-horse"})
    assert sessions(db) == 1
    client.cookies.clear()
    client.cookies.set(SESSION_COOKIE, old_token)
    assert client.get("/me").status_code == 401


def test_an_unknown_email_still_runs_a_password_check(client, monkeypatch):
    # Without the dummy check, an unknown email would answer much faster than a
    # known one, and the timing would show which emails have accounts.
    checked = []
    real = auth.password_matches
    monkeypatch.setattr(auth, "password_matches",
                        lambda stored, password: checked.append(stored) or real(stored, password))
    client.post("/auth/login", json={"email": "nobody@example.com", "password": "anything-1"})
    assert checked == [auth._DUMMY_HASH]


def test_a_non_argon2_hash_still_spends_a_real_check(client, db, monkeypatch):
    db.add(Customer(name="Old", email="old@example.com", password_hash="mock_hash_for_dev"))
    db.commit()
    wasted = []
    monkeypatch.setattr(auth, "_waste_one_check", lambda password: wasted.append(password))
    client.post("/auth/login", json={"email": "old@example.com", "password": "anything-1"})
    assert wasted == ["anything-1"]


def test_a_weak_old_hash_is_upgraded_at_login(client, db):
    weak = PasswordHasher(time_cost=1).hash("correct-horse")
    old = Customer(name="Old", email="old@example.com", password_hash=weak)
    db.add(old)
    db.commit()
    assert client.post("/auth/login", json={"email": "old@example.com",
                                            "password": "correct-horse"}).status_code == 200
    db.refresh(old)
    assert old.password_hash != weak and password_matches(old.password_hash, "correct-horse")
    assert not auth._hasher.check_needs_rehash(old.password_hash)


@pytest.mark.parametrize("email", ["ava@example.com", "nobody@example.com"])
def test_login_holds_no_database_connection_during_the_password_check(client, db, ava,
                                                                      monkeypatch, email):
    in_transaction = []
    real = auth.password_matches
    monkeypatch.setattr(auth, "password_matches", lambda stored, password: (
        in_transaction.append(db.in_transaction()) or real(stored, password)))
    client.post("/auth/login", json={"email": email, "password": "correct-horse"})
    assert in_transaction == [False]


def test_only_a_few_password_hashes_run_at_once():
    # Take every slot, then show a new hash has to wait for one.
    for _ in range(auth.MAX_PARALLEL_HASHES):
        auth._hash_slots.acquire()
    worker = threading.Thread(target=hash_password, args=("long-enough",))
    try:
        worker.start()
        worker.join(timeout=0.3)
        assert worker.is_alive()                 # still waiting
    finally:
        for _ in range(auth.MAX_PARALLEL_HASHES):
            auth._hash_slots.release()
    worker.join(timeout=5)
    assert not worker.is_alive()


# --- who am I, and when that stops working -----------------------------------------------

def test_me_without_a_cookie_is_401(client):
    response = client.get("/me")
    assert response.status_code == 401
    assert response.json()["error"]["code"] == "not_logged_in"


def test_a_made_up_token_is_401(client):
    client.cookies.set(SESSION_COOKIE, "made-up-token")
    assert client.get("/me").status_code == 401


def test_a_session_expires_after_seven_days(client, clock, ava):
    client.post("/auth/login", json={"email": "ava@example.com", "password": "correct-horse"})
    clock.now = NOW + timedelta(days=7) - timedelta(seconds=1)
    assert client.get("/me").status_code == 200
    clock.now = NOW + timedelta(days=7)
    assert client.get("/me").status_code == 401


def test_logout_deletes_the_session_and_the_cookie(client, db, ava):
    client.post("/auth/login", json={"email": "ava@example.com", "password": "correct-horse"})
    token = client.cookies[SESSION_COOKIE]
    response = client.post("/auth/logout")
    assert response.status_code == 204
    assert sessions(db) == 0 and SESSION_COOKIE not in client.cookies
    # Even if someone kept a copy of the old cookie, it no longer works.
    client.cookies.set(SESSION_COOKIE, token)
    assert client.get("/me").status_code == 401


def test_logging_out_twice_or_logged_out_is_fine(client):
    assert client.post("/auth/logout").status_code == 204
    assert client.post("/auth/logout").status_code == 204


def test_logging_out_ends_only_this_session(client, db, ava):
    client.post("/auth/login", json={"email": "ava@example.com", "password": "correct-horse"})
    phone_token = client.cookies[SESSION_COOKIE]
    client.cookies.clear()
    client.post("/auth/login", json={"email": "ava@example.com", "password": "correct-horse"})
    client.post("/auth/logout")                                     # the laptop logs out
    client.cookies.set(SESSION_COOKIE, phone_token)
    assert client.get("/me").status_code == 200                     # the phone is still in


# --- the one error shape, for FastAPI's own errors too ---------------------------------

def test_a_body_that_isnt_json_says_so(client):
    response = client.post("/auth/login", content='{"email": "a@b.c",',
                           headers={"Content-Type": "application/json"})
    assert response.status_code == 400
    assert response.json() == {"error": {"code": "invalid_request",
                                         "message": "The body is not valid JSON."}}


def test_an_unknown_path_and_a_wrong_method_use_the_one_error_shape(client):
    response = client.get("/no-such-page")
    assert response.status_code == 404
    assert response.json() == {"error": {"code": "not_found", "message": "Not Found"}}
    response = client.get("/auth/login")
    assert response.status_code == 405
    assert response.json()["error"]["code"] == "method_not_allowed"


def test_a_crash_is_a_500_in_the_one_error_shape():
    crashing = FastAPI()
    errors.install(crashing)

    @crashing.get("/boom")
    def boom() -> None:
        raise RuntimeError("secret detail")

    with TestClient(crashing, raise_server_exceptions=False) as c:
        response = c.get("/boom")
    assert response.status_code == 500
    assert response.json() == {"error": {"code": "internal_error",
                                         "message": "Something went wrong on our side."}}
    assert "secret detail" not in response.text


# --- owners ---------------------------------------------------------------------------

def test_current_owner_refuses_a_customer_with_403(ava):
    from app.api.errors import ApiError
    with pytest.raises(ApiError) as caught:
        current_owner(ava)
    assert (caught.value.status, caught.value.code) == (403, "owners_only")


def test_current_owner_lets_an_owner_through(db):
    elena = Customer(name="Elena", email="elena@example.com", role="owner",
                     password_hash=hash_password("x" * 8))
    db.add(elena)
    db.commit()
    assert current_owner(elena) is elena
