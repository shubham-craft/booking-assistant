"""Rate limits: the counter itself, then each door that uses it.

The auth fixtures (client, clock, ava with password "correct-horse") come from
test_auth_api.py. The limit on chat messages is tested in test_chat_api.py.
"""

import threading
from datetime import datetime, timedelta, timezone

import pytest
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app import auth, ratelimit
from app.api import accounts, deps
from app.db.models import RateLimitCount
from app.ratelimit import Limit, hit, window_start
from test_auth_api import NOW, ava, client, clock  # noqa: F401  (fixtures)

TINY = Limit("test", most=2, window=timedelta(minutes=15))


def login(client, email="ava@example.com", password="correct-horse"):
    return client.post("/auth/login", json={"email": email, "password": password})


# --- the counter -------------------------------------------------------------------

def test_windows_start_on_fixed_boundaries():
    at = datetime(2026, 12, 27, 12, 7, 30, tzinfo=timezone.utc)
    assert window_start(TINY, at) == datetime(2026, 12, 27, 12, 0, tzinfo=timezone.utc)
    assert window_start(TINY, at + timedelta(minutes=8)) == datetime(2026, 12, 27, 12, 15,
                                                                     tzinfo=timezone.utc)


def test_the_counter_allows_the_limit_then_says_how_long_to_wait(db):
    at = datetime(2026, 12, 27, 12, 7, 30, tzinfo=timezone.utc)
    assert hit(db, TINY, "a@b.c", at) is None
    assert hit(db, TINY, "a@b.c", at) is None
    assert hit(db, TINY, "a@b.c", at) == 7 * 60 + 30          # until 12:15
    assert hit(db, TINY, "someone@else", at) is None           # their own count
    assert hit(db, Limit("other", 2, TINY.window), "a@b.c", at) is None   # another limit
    assert hit(db, TINY, "a@b.c", at + timedelta(minutes=8)) is None      # a new window


def test_the_count_is_exact_when_many_requests_arrive_at_once(engine):
    # 20 threads, each with its own connection, all released at the same moment.
    # A read-then-write counter would let several read the same count; the
    # single upsert must let exactly `most` through.
    rule = Limit("race", most=5, window=timedelta(minutes=15))
    barrier, results = threading.Barrier(20, timeout=10), []

    def attempt():
        with Session(engine) as db:
            barrier.wait()
            results.append(hit(db, rule, "same-caller", NOW))

    threads = [threading.Thread(target=attempt) for _ in range(20)]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10)
        assert results.count(None) == 5 and len(results) == 20
    finally:
        with Session(engine) as db:          # committed rows: remove them
            db.execute(delete(RateLimitCount))
            db.commit()


def test_the_table_holds_no_emails(db):
    hit(db, TINY, "ava@example.com", NOW)
    buckets = db.scalars(select(RateLimitCount.bucket)).all()
    assert len(buckets) == 1 and "ava" not in buckets[0] and len(buckets[0]) == 64


# --- login -------------------------------------------------------------------------

def test_the_eleventh_login_for_one_email_is_a_429_with_retry_after(client, ava):
    for _ in range(10):
        assert login(client, password="wrong-guess").status_code == 401
    response = login(client)                           # even the right password now
    assert response.status_code == 429
    assert response.json()["error"]["code"] == "too_many_attempts"
    assert response.headers["Retry-After"] == str(15 * 60)     # NOW is on a window start
    assert "15 minutes" in response.json()["error"]["message"]


def test_a_limited_login_never_reaches_argon2(client, ava, monkeypatch):
    for _ in range(10):
        login(client, password="wrong-guess")
    checks = []
    monkeypatch.setattr(auth, "password_matches", lambda *a: checks.append(1) or False)
    assert login(client).status_code == 429
    assert checks == []                                  # the whole point: no hashing


def test_the_owners_own_logins_never_use_up_the_email_limit(client, ava):
    for _ in range(20):                                  # more than 10, fewer than the IP's 30
        assert login(client).status_code == 200
        client.cookies.clear()


def test_the_email_limit_ignores_case_and_spaces(client, ava):
    for i in range(10):
        login(client, email=" AVA@example.com " if i % 2 else "ava@EXAMPLE.com", password="nope-1")
    assert login(client).status_code == 429


def test_logins_work_again_in_the_next_window(client, ava, clock):
    for _ in range(11):
        login(client, password="wrong-guess")
    clock.now = NOW + timedelta(minutes=15)
    assert login(client).status_code == 200


def test_one_address_trying_many_accounts_is_limited_too(client, ava, monkeypatch):
    monkeypatch.setattr(accounts, "LOGIN_PER_IP", Limit("login-ip", 3, timedelta(minutes=15)))
    for i in range(3):
        assert login(client, email=f"guess{i}@example.com").status_code == 401
    assert login(client).status_code == 429             # a 4th email from the same address


# --- the caller's address ------------------------------------------------------------

def test_a_forwarded_for_header_is_ignored_by_default(client, ava, monkeypatch):
    # Today's safe behaviour: a caller can't pick their own IP with a header.
    monkeypatch.setattr(accounts, "LOGIN_PER_IP", Limit("login-ip", 2, timedelta(minutes=15)))
    for i in range(2):
        login(client, email=f"guess{i}@example.com")
    response = client.post("/auth/login", headers={"X-Forwarded-For": "203.0.113.9"},
                           json={"email": "ava@example.com", "password": "correct-horse"})
    assert response.status_code == 429


def test_with_a_trusted_header_set_each_visitor_has_their_own_count(client, ava, monkeypatch):
    monkeypatch.setattr(accounts, "LOGIN_PER_IP", Limit("login-ip", 2, timedelta(minutes=15)))
    monkeypatch.setattr(deps.settings, "client_ip_header", "True-Client-IP")
    def from_ip(ip, **extra):
        return client.post("/auth/login", headers={"True-Client-IP": ip, **extra},
                           json={"email": "nobody@example.com", "password": "anything-1"})
    for _ in range(2):
        from_ip("198.51.100.1")
    assert from_ip("198.51.100.1").status_code == 429
    assert from_ip("198.51.100.2").status_code == 401           # another visitor: their own count
    # X-Forwarded-For still means nothing: only the configured header is read.
    assert from_ip("198.51.100.1", **{"X-Forwarded-For": "203.0.113.9"}).status_code == 429


@pytest.mark.parametrize("junk", ["", "not-an-ip", "1.2.3.4, 5.6.7.8", "999.1.1.1"])
def test_a_header_that_isnt_an_address_falls_back_to_the_connection(client, junk, monkeypatch):
    from starlette.requests import Request
    monkeypatch.setattr(deps.settings, "client_ip_header", "True-Client-IP")
    request = Request({"type": "http", "headers": [(b"true-client-ip", junk.encode())],
                       "client": ("10.0.0.7", 1234)})
    assert deps.client_ip(request) == "10.0.0.7"


# --- sign-up -----------------------------------------------------------------------

def test_a_limited_sign_up_never_reaches_argon2(client, monkeypatch):
    monkeypatch.setattr(accounts, "SIGNUP_PER_IP", Limit("signup-ip", 0, timedelta(hours=1)))
    hashed = []
    monkeypatch.setattr(auth, "hash_password", lambda p: hashed.append(p) or "x")
    response = client.post("/auth/signup", json={
        "name": "Bot", "email": "bot@example.com", "password": "long-enough"})
    assert response.status_code == 429 and hashed == []


def test_the_sixth_sign_up_from_one_address_in_an_hour_is_a_429(client):
    for i in range(5):
        response = client.post("/auth/signup", json={
            "name": "Bot", "email": f"bot{i}@example.com", "password": "long-enough"})
        assert response.status_code == 201
        client.cookies.clear()
    response = client.post("/auth/signup", json={
        "name": "Bot", "email": "bot5@example.com", "password": "long-enough"})
    assert response.status_code == 429
    assert int(response.headers["Retry-After"]) == 60 * 60


@pytest.mark.parametrize("limit", [ratelimit.LOGIN_PER_EMAIL, ratelimit.LOGIN_PER_IP,
                                   ratelimit.SIGNUP_PER_IP, ratelimit.MESSAGES_PER_CUSTOMER])
def test_every_window_is_kept_until_the_cleanup(limit):
    assert limit.window < ratelimit.KEEP_WINDOWS_FOR    # cleanup never deletes a live window
