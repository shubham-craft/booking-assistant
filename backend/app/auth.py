"""Accounts and logins: password hashing and sessions. No web code here.

The web layer (app/api/accounts.py) reads the cookie and calls these functions,
so the rules live in one place and can be tested without HTTP.

How a login works:
  1. sign_up / log_in check the password and call start_session.
  2. start_session makes a random token, stores only its sha256 hash in the
     sessions table, and returns the token. The web layer puts it in a cookie.
  3. On every request, customer_for_token hashes the cookie's token and looks
     the session up. That row's customer is who "you" are.
  4. end_session deletes the row: the cookie is worthless from then on.
"""

import hashlib
import secrets
import threading
from datetime import datetime, timedelta

from argon2 import PasswordHasher
from argon2.exceptions import InvalidHashError, VerificationError
from sqlalchemy import delete, func, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.config import settings
from app.db.models import Customer, LoginSession

# Argon2id with the library's recommended settings: deliberately slow and
# memory-hungry, so guessing passwords from a stolen hash is expensive.
_hasher = PasswordHasher()

# Each Argon2 hash or check takes about 64 MiB and real CPU time, and login and
# sign-up need no account. FastAPI runs up to 40 requests at once, so 40
# logins could take about 2.5 GiB. At most this many run at once; the rest wait
# their turn. This caps memory, not guesses: the rate limit comes before deploy.
MAX_PARALLEL_HASHES = 4
_hash_slots = threading.BoundedSemaphore(MAX_PARALLEL_HASHES)

MIN_PASSWORD = 8
MAX_PASSWORD = 128   # hashing a huge "password" is slow: a cheap way to tie up the server


class EmailTaken(Exception):
    """Sign-up with an email that already has an account."""


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def hash_password(password: str) -> str:
    """"$argon2id$v=19$m=65536,t=3,p=4$<salt>$<hash>": the salt and the settings
    are stored inside the string, so verify needs nothing else."""
    with _hash_slots:
        return _hasher.hash(password)


def password_matches(stored_hash: str, password: str) -> bool:
    with _hash_slots:
        try:
            return _hasher.verify(stored_hash, password)
        except VerificationError:
            return False
        except InvalidHashError:
            # A stored value that isn't an Argon2 hash at all (the old seed's
            # "mock_hash_for_dev"). No match, but still spend the time of a
            # real check, so these accounts don't answer faster than others.
            _waste_one_check(password)
            return False


def _waste_one_check(password: str) -> None:
    try:
        _hasher.verify(_DUMMY_HASH, password)
    except VerificationError:
        pass


# Used when the email doesn't exist, so a wrong email takes as long as a wrong
# password. Otherwise the response time would tell an attacker which emails
# have accounts.
_DUMMY_HASH = _hasher.hash("not-a-real-password")


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def _token_hash(token: str) -> str:
    return hashlib.sha256(token.encode()).hexdigest()


def start_session(db: Session, customer_id: int, now: datetime) -> str:
    """Store a new session and return its token (for the cookie). Commits."""
    token = secrets.token_urlsafe(32)          # 256 random bits: unguessable
    db.add(LoginSession(customer_id=customer_id, token_hash=_token_hash(token),
                        expires_at=now + timedelta(days=settings.session_days)))
    db.commit()
    return token


def customer_for_token(db: Session, token: str | None, now: datetime) -> Customer | None:
    """The customer this token belongs to, if the session exists and hasn't expired."""
    if not token:
        return None
    return db.scalar(
        select(Customer)
        .join(LoginSession, LoginSession.customer_id == Customer.id)
        .where(LoginSession.token_hash == _token_hash(token), LoginSession.expires_at > now)
    )


def end_session(db: Session, token: str | None) -> None:
    """Log out: delete the session. Fine to call twice, or with no token. Commits."""
    if token:
        db.execute(delete(LoginSession).where(LoginSession.token_hash == _token_hash(token)))
        db.commit()


# ---------------------------------------------------------------------------
# Sign up and log in
# ---------------------------------------------------------------------------

def sign_up(db: Session, name: str, email: str, password: str,
            now: datetime) -> tuple[Customer, str]:
    """Create a customer (never an owner) and log them in. Returns the customer
    and the new session's token. Raises EmailTaken."""
    customer = Customer(name=name.strip(), email=email.strip(),
                        password_hash=hash_password(password))   # role: the default, "customer"
    db.add(customer)
    try:
        db.flush()            # the unique index on lower(email) checks it here
    except IntegrityError:
        db.rollback()
        raise EmailTaken() from None
    token = start_session(db, customer.id, now)   # commits the customer too
    return customer, token


def log_in(db: Session, email: str, password: str,
           now: datetime) -> tuple[Customer, str] | None:
    """The customer and a new session token, or None. None is the same for a
    wrong email and a wrong password, so nobody can learn which emails exist."""
    customer = db.scalar(
        # lower() on both sides, so the unique index on lower(email) is used
        # and "Ava@Maple..." finds "ava@maple...".
        select(Customer).where(func.lower(Customer.email) == email.strip().lower())
    )
    stored_hash = customer.password_hash if customer is not None else _DUMMY_HASH
    # End the read before the slow part. A password check can wait for a slot
    # (MAX_PARALLEL_HASHES); holding a database connection while it waits would
    # let a burst of logins use up the pool and stall every other endpoint.
    # Ending the transaction hands the connection back to the pool.
    db.commit()
    if customer is None:
        password_matches(stored_hash, password)     # same time as a real check
        return None
    if not password_matches(stored_hash, password):
        return None
    if _hasher.check_needs_rehash(customer.password_hash):
        # The library's recommended settings got stronger since this hash was
        # made: upgrade it now, while we have the plain password.
        customer.password_hash = hash_password(password)
    return customer, start_session(db, customer.id, now)
