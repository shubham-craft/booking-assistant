"""The account endpoints: sign up, log in, log out, and "who am I".

    POST /auth/signup   {"name", "email", "password"}  -> 201, account, cookie set
    POST /auth/login    {"email", "password"}          -> 200, account, cookie set
    POST /auth/logout                                  -> 204, cookie cleared
    GET  /me                                           -> 200, account (401 if not logged in)

The rules live in app/auth.py; this file only translates HTTP to and from them.
"""

from datetime import datetime

from fastapi import APIRouter, Cookie, Depends, Request, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator
from sqlalchemy.orm import Session

from app.api.deps import (
    SESSION_COOKIE, check_limit, client_ip, current_customer, get_now, limit,
)
from app.api.errors import ApiError
from app.auth import MAX_PASSWORD, MIN_PASSWORD, EmailTaken, end_session, log_in, sign_up
from app.config import settings
from app.db.models import Customer
from app.db.session import get_db
from app.ratelimit import LOGIN_PER_EMAIL, LOGIN_PER_IP, SIGNUP_PER_IP, hit

router = APIRouter()


# --- request and response bodies ---------------------------------------------

class SignupIn(BaseModel):
    # extra="forbid": sending {"role": "owner"} is refused, not quietly ignored.
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1, max_length=100)
    email: str = Field(min_length=3, max_length=100)
    password: str = Field(min_length=MIN_PASSWORD, max_length=MAX_PASSWORD)

    @field_validator("name", mode="before")
    @classmethod
    def strip_name(cls, value: object) -> object:
        # Strip before the length check, so a name of only spaces is too short
        # instead of being saved as "".
        return value.strip() if isinstance(value, str) else value

    @field_validator("email")
    @classmethod
    def looks_like_an_email(cls, value: str) -> str:
        # A light check only. The real proof of an address is an email to it,
        # which this project doesn't send.
        local, at, domain = value.strip().partition("@")
        if not (local and at and "." in domain):
            raise ValueError("not an email address")
        return value.strip()


class LoginIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    email: str = Field(max_length=100)
    password: str = Field(max_length=MAX_PASSWORD)


class AccountOut(BaseModel):
    """What the browser may see about an account. Never the password hash."""

    id: int
    name: str
    email: str
    role: str

    @classmethod
    def of(cls, customer: Customer) -> "AccountOut":
        return cls(id=customer.id, name=customer.name, email=customer.email, role=customer.role)


# --- the cookie ---------------------------------------------------------------

def _set_session_cookie(response: Response, token: str) -> None:
    response.set_cookie(
        SESSION_COOKIE, token,
        max_age=settings.session_days * 24 * 3600,   # the browser forgets it with the session
        httponly=True,              # JavaScript can't read it: an injected script can't steal it
        secure=settings.cookie_secure,   # sent over HTTPS only
        samesite="lax",             # other sites can't make the browser send it with their POSTs
        path="/",
    )


# --- endpoints ----------------------------------------------------------------

@router.post("/auth/signup", status_code=201)
def signup(body: SignupIn, request: Request, response: Response,
           db: Session = Depends(get_db), now: datetime = Depends(get_now)) -> AccountOut:
    # Before any hashing, so a flood costs us one small write each, not Argon2.
    limit(db, SIGNUP_PER_IP, client_ip(request), now)
    try:
        customer, token = sign_up(db, body.name, body.email, body.password, now)
    except EmailTaken:
        # This does reveal that the email has an account. Every sign-up form has
        # this trade-off; the alternative is a confirm-by-email flow.
        raise ApiError(409, "email_taken", "An account with this email already exists.") from None
    _set_session_cookie(response, token)
    return AccountOut.of(customer)


@router.post("/auth/login")
def login(body: LoginIn, request: Request, response: Response,
          session: str | None = Cookie(default=None, alias=SESSION_COOKIE),
          db: Session = Depends(get_db), now: datetime = Depends(get_now)) -> AccountOut:
    # Both checks come before Argon2, so a guesser over a limit never makes us
    # hash. Per IP, every attempt counts. Per email, only failed ones do (counted
    # below), so the owner's own logins never use it up.
    #
    # The trade-off, honestly: anyone who knows an email can send 10 wrong
    # passwords every 15 minutes and keep that account locked out for as long
    # as they keep doing it. For a salon that's acceptable; the usual next
    # steps are counting per (email, IP) pair, or a CAPTCHA after a few fails.
    email = body.email.strip().lower()
    limit(db, LOGIN_PER_IP, client_ip(request), now)
    check_limit(db, LOGIN_PER_EMAIL, email, now)
    result = log_in(db, body.email, body.password, now)
    if result is None:
        hit(db, LOGIN_PER_EMAIL, email, now)      # a failed guess counts
        # One message for a wrong email and a wrong password.
        raise ApiError(401, "invalid_login", "Wrong email or password.")
    customer, token = result
    # Logging in again from a browser that was already logged in: end the old
    # session, which no cookie would point to any more.
    end_session(db, session)
    _set_session_cookie(response, token)
    return AccountOut.of(customer)


@router.post("/auth/logout", status_code=204)
def logout(response: Response,
           session: str | None = Cookie(default=None, alias=SESSION_COOKIE),
           db: Session = Depends(get_db)) -> None:
    # Works even if not logged in: logging out twice is not an error.
    end_session(db, session)
    response.delete_cookie(SESSION_COOKIE, path="/", httponly=True,
                           secure=settings.cookie_secure, samesite="lax")


@router.get("/me")
def me(customer: Customer = Depends(current_customer)) -> AccountOut:
    return AccountOut.of(customer)
