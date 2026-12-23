# Run from backend/: python -m app.seed
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.models import (
    Booking,
    Business,
    Conversation,
    Customer,
    IdempotencyKey,
    LoginSession,
    Message,
    Service,
    Staff,
    StaffService,
    TimeOff,
    WorkingHours,
)
from app.auth import hash_password
from app.db.session import SessionLocal, engine

# The password for every seeded account (Elena, Ava, Ben). Local only.
DEV_PASSWORD = "maple-dev-password"


def reset(db: Session) -> None:
    """Delete all rows, children first, so no foreign key is left pointing at nothing."""
    if engine.url.host not in ("localhost", "127.0.0.1"):
        raise RuntimeError(f"Refusing to reset {engine.url.host}: seed only runs on a local database.")

    db.execute(delete(Message))         # points at conversations
    db.execute(delete(Conversation))    # points at customers and the business
    db.execute(delete(IdempotencyKey))  # points at customers
    db.execute(delete(LoginSession))    # points at customers
    db.execute(delete(Booking))
    db.execute(delete(TimeOff))
    db.execute(delete(WorkingHours))
    db.execute(delete(Customer))
    db.execute(delete(StaffService))
    db.execute(delete(Service))
    db.execute(delete(Staff))
    db.execute(delete(Business))


def seed(db: Session) -> None:
    salon = Business(name="Maple Salon", time_zone="America/Denver")
    db.add(salon)
    db.flush()  # sends the INSERT now, so salon.id has a value

    sam = Staff(business_id=salon.id, name="Sam")
    db.add(sam)
    ana = Staff(business_id=salon.id, name="Ana", phone="+13035550123")
    db.add(ana)
    priya = Staff(business_id=salon.id, name="Priya", email="priya@maplesalon.test")
    db.add(priya)
    bob = Staff(business_id=salon.id, name="Bob", email="bob@maplesalon.test", is_active=False)
    db.add(bob)

    haircut = Service(business_id=salon.id, name="Haircut", duration_minutes=30, price_cents=4500)
    db.add(haircut)
    colour = Service(business_id=salon.id, name="Colour", duration_minutes=90, price_cents=12000)
    db.add(colour)
    beard_trim = Service(business_id=salon.id, name="Beard trim", duration_minutes=15, price_cents=2000)
    db.add(beard_trim)
    blowdry = Service(business_id=salon.id, name="Blow-dry", duration_minutes=45, price_cents=6000)
    db.add(blowdry)
    perm = Service(business_id=salon.id, name="Perm", duration_minutes=60, price_cents=5000, is_active=False)
    db.add(perm)

    db.flush()  # now every stylist and service has an id

    db.add(StaffService(staff_id=sam.id, service_id=haircut.id))
    db.add(StaffService(staff_id=sam.id, service_id=beard_trim.id))

    db.add(StaffService(staff_id=ana.id, service_id=colour.id))
    db.add(StaffService(staff_id=ana.id, service_id=blowdry.id))
    db.add(StaffService(staff_id=ana.id, service_id=perm.id))

    db.add(StaffService(staff_id=priya.id, service_id=haircut.id))
    db.add(StaffService(staff_id=priya.id, service_id=colour.id))
    db.add(StaffService(staff_id=priya.id, service_id=blowdry.id))

    db.add(StaffService(staff_id=bob.id, service_id=colour.id))
    db.add(StaffService(staff_id=bob.id, service_id=beard_trim.id))

    # Every seeded account logs in with DEV_PASSWORD (local only: reset()
    # refuses any database that isn't on this machine). Hashed once, reused.
    dev_password_hash = hash_password(DEV_PASSWORD)
    owner = Customer(
        name="Elena Owner",
        email="elena@maplesalon.test",
        phone="+13035550101",
        role="owner",
        password_hash=dev_password_hash,
    )
    db.add(owner)
    customer_ava = Customer(
        name="Ava Customer",
        email="ava@maplesalon.test",
        password_hash=dev_password_hash,
    )
    db.add(customer_ava)
    customer_ben = Customer(
        name="Ben Customer",
        email="ben@maplesalon.test",
        phone="+13035550102",
        role="customer",
        password_hash=dev_password_hash,
    )
    db.add(customer_ben)

    # --- working hours (weekday: 0 = Monday) ---
    MON, TUE, WED, THU, FRI, SAT, SUN = range(7)

    def add_hours(stylist: Staff, days: list[int], start: int, end: int) -> None:
        for day in days:
            db.add(WorkingHours(staff_id=stylist.id, weekday=day, start_time=time(start), end_time=time(end)))

    add_hours(sam, [TUE, WED, THU, FRI, SAT], 9, 17)
    add_hours(ana, [MON, TUE, THU], 9, 13)    # split shift: morning...
    add_hours(ana, [MON, TUE, THU], 14, 18)   # ...and afternoon
    add_hours(ana, [FRI], 12, 20)
    add_hours(priya, [MON, TUE, WED, THU, FRI], 10, 18)
    add_hours(bob, [MON, TUE, WED, THU, FRI], 9, 17)

    # --- time off (real moments, so always zone-aware) ---
    local = ZoneInfo(salon.time_zone)
    today = datetime.now(local).date()
    next_monday = today + timedelta(days=7 - today.weekday())  # 1 to 7 days ahead, never today
    next_wednesday = next_monday + timedelta(days=2)

    def at(day: date, hour: int, minute: int = 0) -> datetime:
        return datetime.combine(day, time(hour, minute), tzinfo=local)

    # Inside Ana's afternoon block.
    db.add(TimeOff(
        staff_id=ana.id,
        starts_at=at(next_monday, 14),
        ends_at=at(next_monday, 16),
        reason="Dentist",
    ))
    # Starts inside Priya's shift and runs past her 18:00 end.
    db.add(TimeOff(
        staff_id=priya.id,
        starts_at=at(next_wednesday, 16),
        ends_at=at(next_wednesday, 20),
        reason="Leaving early",
    ))
    # Whole days: Thursday and Friday.
    db.add(TimeOff(
        staff_id=sam.id,
        starts_at=at(date(2026, 12, 24), 0),
        ends_at=at(date(2026, 12, 26), 0),
        reason="Holiday",
    ))

    # --- bookings: Priya, next Tuesday, one of each case availability must handle ---
    db.flush()  # the customers were added after the last flush, so they need ids
    next_tuesday = next_monday + timedelta(days=1)
    now = datetime.now(local)

    def book(stylist: Staff, customer: Customer, service: Service, day: date,
             hour: int, minute: int, status: str,
             hold_expires_at: datetime | None = None) -> None:
        # Convert to UTC before adding the duration: our rule is arithmetic in UTC.
        start = at(day, hour, minute).astimezone(timezone.utc)
        db.add(Booking(
            customer_id=customer.id,
            staff_id=stylist.id,
            service_id=service.id,
            starts_at=start,
            ends_at=start + timedelta(minutes=service.duration_minutes),
            status=status,
            hold_expires_at=hold_expires_at,
            price_cents=service.price_cents,  # the price is snapshotted at booking time
        ))

    # Blocks 10:00-11:30. A haircut at 11:30 touches it, so it must still be offered.
    book(priya, customer_ava, colour, next_tuesday, 10, 0, "confirmed")
    # Active hold. It expires when the appointment starts, so it stays active however
    # long after seeding you test. (A real hold lasts business.hold_minutes.)
    book(priya, customer_ben, haircut, next_tuesday, 13, 0, "held",
         hold_expires_at=at(next_tuesday, 13))
    # Expired an hour before the seed ran: still says 'held', but must count as free.
    book(priya, customer_ava, blowdry, next_tuesday, 15, 0, "held",
         hold_expires_at=now - timedelta(hours=1))
    # Cancelled: must never block anything.
    book(priya, customer_ben, haircut, next_tuesday, 16, 30, "cancelled")


def main() -> None:
    with SessionLocal() as db:
        reset(db)
        seed(db)
        db.commit()
    print(f"Seeded Maple Salon. Log in as ava@maplesalon.test with {DEV_PASSWORD!r}.")


if __name__ == "__main__":
    main()
