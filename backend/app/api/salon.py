"""What the salon offers, for the booking page. Anyone can read these: a visitor
should see the menu and free times before signing up.

    GET /services                                      -> 200, the menu
    GET /availability?service_id=6                     -> 200, free slots, next 7 days
    GET /availability?service_id=6&date_from=2026-12-29&date_to=2026-12-31
                                                       -> 200, free slots on those days

The rules live in app/catalog.py, shared with the chat's tools, so the page
and the chat always agree.
"""

from datetime import date, datetime
from zoneinfo import ZoneInfo

from fastapi import APIRouter, Depends
from pydantic import BaseModel
from sqlalchemy.orm import Session

from app.api.deps import current_business, get_now
from app.api.errors import ApiError
from app.catalog import (
    active_services, days_to_search, format_price, free_slots, local_text, offers, own_service,
    own_stylist,
)
from app.db.models import Business, Service
from app.db.session import get_db

router = APIRouter()


# --- response bodies -----------------------------------------------------------

class ServiceOut(BaseModel):
    id: int
    name: str
    duration_minutes: int
    price_cents: int    # for sums and sorting
    price: str          # for showing: "$45.00"

    @classmethod
    def of(cls, service: Service) -> "ServiceOut":
        return cls(id=service.id, name=service.name, duration_minutes=service.duration_minutes,
                   price_cents=service.price_cents, price=format_price(service.price_cents))


class ServicesOut(BaseModel):
    # An object, not a bare list, so fields can be added later without
    # breaking the page.
    services: list[ServiceOut]


class SlotOut(BaseModel):
    staff_id: int
    stylist: str
    # Salon-local text with no offset, "2026-12-29T10:00" (the CLAUDE.md rule):
    # React shows it as it is and sends it back unchanged to hold the slot.
    # It must not go through new Date(...), which would read it as the
    # visitor's own time zone.
    starts_at: str
    ends_at: str


class AvailabilityOut(BaseModel):
    service: ServiceOut
    date_from: date         # the days actually searched, so the page can say
    date_to: date           # "nothing free Dec 23 to Dec 29"
    slots: list[SlotOut]


# --- endpoints -------------------------------------------------------------------

@router.get("/services")
def services(business: Business = Depends(current_business),
             db: Session = Depends(get_db)) -> ServicesOut:
    return ServicesOut(services=[ServiceOut.of(s) for s in active_services(db, business)])


@router.get("/availability")
def availability(service_id: int, date_from: date | None = None, date_to: date | None = None,
                 staff_id: int | None = None,
                 business: Business = Depends(current_business),
                 db: Session = Depends(get_db),
                 now: datetime = Depends(get_now)) -> AvailabilityOut:
    # Parameters that aren't in the path and aren't a model are read from the
    # query string: ?service_id=6&date_from=2026-12-29. FastAPI checks their
    # types; "date_from=next tuesday" is a 400 before this line runs.
    tz = ZoneInfo(business.time_zone)
    today = now.astimezone(tz).date()
    try:
        first_day, last_day = days_to_search(date_from, date_to, today)
    except ValueError as e:
        raise ApiError(400, "invalid_request", str(e)) from None

    service = own_service(db, business, service_id)
    if service is None:
        raise ApiError(404, "not_found", "No such service.")
    if staff_id is not None:
        staff = own_stylist(db, business, staff_id)
        if staff is None or not offers(db, staff, service):
            raise ApiError(404, "not_found", "No such stylist for this service.")

    # No cap, unlike the chat tool's 20: that cap keeps the model's context
    # small, and a page can show a few hundred slots (14 days at most). If a
    # page ever feels heavy, cap it here then.
    slots = free_slots(db, business, service, first_day, last_day, now, staff_id=staff_id)
    return AvailabilityOut(
        service=ServiceOut.of(service),
        date_from=first_day,
        date_to=last_day,
        slots=[SlotOut(staff_id=s.staff_id, stylist=s.staff_name,
                       starts_at=local_text(s.starts_at, tz), ends_at=local_text(s.ends_at, tz))
               for s in slots],
    )
