import uuid
from datetime import datetime, time
from typing import Any

from sqlalchemy import (
    CheckConstraint, ForeignKey, Index, SmallInteger, String, UniqueConstraint, func, text,
)
from sqlalchemy.dialects.postgresql import JSONB, ExcludeConstraint
from sqlalchemy.orm import Mapped, mapped_column

from app.db.base import Base


class Business(Base):
    __tablename__ = "business"
    __table_args__ = (
        CheckConstraint("hold_minutes > 0", name="hold_minutes_positive"),
        CheckConstraint("cancel_cutoff_hours >= 0", name="cancel_cutoff_not_negative"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    time_zone: Mapped[str] = mapped_column(String(64))
    hold_minutes: Mapped[int] = mapped_column(server_default=text("5"))
    cancel_cutoff_hours: Mapped[int] = mapped_column(server_default=text("24"))


class Staff(Base):
    __tablename__ = "staff"

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("business.id"))
    name: Mapped[str] = mapped_column(String(100))
    email: Mapped[str | None] = mapped_column(String(100), unique=True)
    phone: Mapped[str | None] = mapped_column(String(20))
    is_active: Mapped[bool] = mapped_column(server_default=text("true"))


class Service(Base):
    __tablename__ = "services"
    __table_args__ = (
        CheckConstraint("duration_minutes > 0", name="duration_positive"),
        CheckConstraint("price_cents >= 0", name="price_not_negative"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    business_id: Mapped[int] = mapped_column(ForeignKey("business.id"))
    name: Mapped[str] = mapped_column(String(100))
    duration_minutes: Mapped[int]
    price_cents: Mapped[int]
    is_active: Mapped[bool] = mapped_column(server_default=text("true"))


class StaffService(Base):
    __tablename__ = "staff_services"

    staff_id: Mapped[int] = mapped_column(ForeignKey("staff.id"), primary_key=True)
    service_id: Mapped[int] = mapped_column(ForeignKey("services.id"), primary_key=True, index=True)


class Customer(Base):
    __tablename__ = "customers"
    __table_args__ = (
        CheckConstraint("role IN ('customer', 'owner')", name="valid_role"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    name: Mapped[str] = mapped_column(String(100))
    # Unique case-insensitively: see the lower(email) index below the class.
    email: Mapped[str] = mapped_column(String(100))
    phone: Mapped[str | None] = mapped_column(String(20))
    role: Mapped[str] = mapped_column(String(20), server_default=text("'customer'"))
    password_hash: Mapped[str] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


# Ana@x.com and ana@x.com are the same person. Login should look up
# lower(email) too, so it can use this index.
Index("uq_customers_email_lower", func.lower(Customer.email), unique=True)


class WorkingHours(Base):
    __tablename__ = "working_hours"
    __table_args__ = (
        CheckConstraint("end_time > start_time", name="end_after_start"),
        CheckConstraint("weekday BETWEEN 0 AND 6", name="valid_weekday"),
        Index("ix_working_hours_staff_id_weekday", "staff_id", "weekday"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    staff_id: Mapped[int] = mapped_column(ForeignKey("staff.id"))
    # Python's convention, date.weekday(): 0 = Monday ... 6 = Sunday.
    # JavaScript's getDay() and Postgres's EXTRACT(DOW) use 0 = Sunday; convert at the edge.
    weekday: Mapped[int] = mapped_column(
        SmallInteger, comment="0 = Monday ... 6 = Sunday (Python date.weekday())"
    )
    start_time: Mapped[time] = mapped_column()
    end_time: Mapped[time] = mapped_column()


class TimeOff(Base):
    __tablename__ = "time_off"
    __table_args__ = (
        CheckConstraint("ends_at > starts_at", name="end_after_start"),
        Index("ix_time_off_staff_id_starts_at", "staff_id", "starts_at"),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    staff_id: Mapped[int] = mapped_column(ForeignKey("staff.id"))
    starts_at: Mapped[datetime] = mapped_column()
    ends_at: Mapped[datetime] = mapped_column()
    reason: Mapped[str | None] = mapped_column(String(100))


class Booking(Base):
    __tablename__ = "bookings"
    __table_args__ = (
        CheckConstraint("ends_at > starts_at", name="end_after_start"),
        CheckConstraint("status <> 'held' OR hold_expires_at IS NOT NULL", name="valid_hold"),
        CheckConstraint("status IN ('held', 'confirmed', 'expired', 'released', 'cancelled')", name="valid_status"),
        CheckConstraint("price_cents >= 0", name="price_not_negative"),
        Index("ix_bookings_staff_id_starts_at", "staff_id", "starts_at"),
        Index("ix_bookings_customer_id", "customer_id"),
        # At most one held row per customer: the database backstop for the
        # one-live-hold rule in place_hold. Partial, so only 'held' rows count.
        Index(
            "one_active_hold_per_customer",
            "customer_id",
            unique=True,
            postgresql_where=text("status = 'held'"),
        ),
        # Also created by migration ff68876472a9 (which installs btree_gist first).
        # Declared here so it's visible in the model and so create_all() builds it.
        ExcludeConstraint(
            ("staff_id", "="),
            (text("tstzrange(starts_at, ends_at, '[)')"), "&&"),
            name="no_double_booking",
            using="gist",
            where=text("status IN ('held', 'confirmed')"),
        ),
    )

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"))
    staff_id: Mapped[int] = mapped_column(ForeignKey("staff.id"))
    service_id: Mapped[int] = mapped_column(ForeignKey("services.id"))
    starts_at: Mapped[datetime] = mapped_column()
    ends_at: Mapped[datetime] = mapped_column()
    status: Mapped[str] = mapped_column(String(20))
    hold_expires_at: Mapped[datetime | None] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    price_cents: Mapped[int]


class IdempotencyKey(Base):
    """One row per hold request that carried an idempotency key: the key, a
    fingerprint of what was asked, and the answer that was sent. A retry with the
    same (customer, key) gets the stored answer back. Deleted after 24 hours."""

    __tablename__ = "idempotency_keys"

    # The primary key is the pair: keys are only unique per customer, so one
    # customer's key can never match another customer's stored answer.
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), primary_key=True)
    key: Mapped[str] = mapped_column(String(200), primary_key=True)
    # sha256 of (staff, service, starts_at): catches a key reused for a different request.
    request_hash: Mapped[str] = mapped_column(String(64))
    # The success that was returned. Written in the same transaction as the hold.
    response: Mapped[dict[str, Any] | None] = mapped_column(JSONB)
    # For the 24-hour cleanup, which deletes by age.
    created_at: Mapped[datetime] = mapped_column(server_default=func.now(), index=True)


class RateLimitCount(Base):
    """How many attempts one caller made in one time window (app/ratelimit.py).

    In the database, not in memory, so the limit holds across every server
    process: with three processes, an in-memory counter would allow three times
    the limit. Old windows are deleted by the cleanup job."""

    __tablename__ = "rate_limit_counts"

    # sha256 of "<limit name>:<who>" (an email, an IP, a customer id), so the
    # table holds no emails or addresses in plain text.
    bucket: Mapped[str] = mapped_column(String(64), primary_key=True)
    window_start: Mapped[datetime] = mapped_column(primary_key=True, index=True)
    count: Mapped[int]


class Conversation(Base):
    """One chat between a customer and one salon's assistant."""

    __tablename__ = "conversations"

    # A UUID, not 1, 2, 3...: it appears in the browser and in idempotency keys,
    # so it shouldn't be guessable or reveal how many chats exist.
    id: Mapped[uuid.UUID] = mapped_column(primary_key=True, default=uuid.uuid4)
    business_id: Mapped[int] = mapped_column(ForeignKey("business.id"))
    # Indexed for "my conversations" and for checking who owns one.
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class Message(Base):
    """One entry in a conversation, in order. role says who wrote it:
    'user'  {"text": ...}
    'model' {"text": ... or null, "tool_calls": [{"id", "name", "args"}], "raw": ...}
    'tool'  {"results": [{"id", "name", "result"}]}
    "raw" is the provider's own copy of the model's turn (Gemini's carries hidden
    thought signatures that must be sent back unchanged)."""

    __tablename__ = "messages"
    __table_args__ = (
        CheckConstraint("role IN ('user', 'model', 'tool')", name="valid_role"),
        # Every read is "this conversation's messages in order".
        Index("ix_messages_conversation_id_id", "conversation_id", "id"),
        # A retried POST /conversations/{id}/messages finds its first attempt by
        # this pair. Unique, so two retries can never save the message twice.
        # NULLs don't clash in Postgres, so model and tool rows (no key) are fine.
        UniqueConstraint("conversation_id", "idempotency_key", name="one_message_per_key"),
    )

    # Ever-increasing, so ORDER BY id is the order messages were written.
    id: Mapped[int] = mapped_column(primary_key=True)
    conversation_id: Mapped[uuid.UUID] = mapped_column(ForeignKey("conversations.id"))
    role: Mapped[str] = mapped_column(String(10))
    content: Mapped[dict[str, Any]] = mapped_column(JSONB)
    # Only on 'user' rows sent through the API: the Idempotency-Key header.
    idempotency_key: Mapped[str | None] = mapped_column(String(200))
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


class LoginSession(Base):
    """One logged-in browser. Named LoginSession, not Session, so it can't be
    confused with SQLAlchemy's database Session.

    The browser holds a random token in a cookie; this table stores only a
    sha256 hash of it. If this table ever leaked, the rows couldn't be used to
    log in as anyone (the same idea as storing password hashes)."""

    __tablename__ = "sessions"

    id: Mapped[int] = mapped_column(primary_key=True)
    customer_id: Mapped[int] = mapped_column(ForeignKey("customers.id"), index=True)
    # Unique: every request looks a session up by this hash.
    token_hash: Mapped[str] = mapped_column(String(64), unique=True)
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())
    # Logging out deletes the row; a session nobody ends stops working here.
    expires_at: Mapped[datetime] = mapped_column(index=True)
