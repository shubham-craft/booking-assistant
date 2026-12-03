# Run from backend/: python -m app.seed
from sqlalchemy import delete
from sqlalchemy.orm import Session

from app.db.models import Business, Service, Staff, StaffService
from app.db.session import SessionLocal, engine


def reset(db: Session) -> None:
    """Delete all rows, children first, so no foreign key is left pointing at nothing."""
    if engine.url.host not in ("localhost", "127.0.0.1"):
        raise RuntimeError(f"Refusing to reset {engine.url.host}: seed only runs on a local database.")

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


def main() -> None:
    with SessionLocal() as db:
        reset(db)
        seed(db)
        db.commit()
    print("Seeded Maple Salon.")


if __name__ == "__main__":
    main()