"""What the salon offers and when: shared by the chat tools and the web API.

The chat's list_services and search_availability tools, and GET /services and
GET /availability, all call these functions, so the chat and the page can never
disagree about the menu or about which times are free.

No web code and no tool code here: each caller turns a problem into its own
kind of error (a ToolInputError for the model, an ApiError for the browser).
"""

from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.availability import Slot, search_availability
from app.db.models import Business, Service, Staff, StaffService

MAX_DAYS = 14       # the product rule; availability.py keeps a looser 15-day safety cap
DEFAULT_DAYS = 7    # no day asked for: today and the next 6 days


def format_price(cents: int) -> str:
    """4550 -> "$45.50". Whole-number arithmetic only: no floats for money."""
    assert cents >= 0, "prices are never negative (services.price_not_negative)"
    dollars, rest = divmod(cents, 100)
    return f"${dollars}.{rest:02d}"  # every salon is in US dollars for now


def local_text(moment: datetime, tz: ZoneInfo) -> str:
    """"2026-12-29T10:00": salon-local, no offset, for people, React and the
    model (CLAUDE.md, time handling). Whoever sends one back gets the salon's
    zone attached by the server, so nobody outside it does time-zone math."""
    return f"{moment.astimezone(tz):%Y-%m-%dT%H:%M}"


def active_services(db: Session, business: Business) -> list[Service]:
    """This salon's menu: active services, by name."""
    return list(db.scalars(
        select(Service)
        .where(Service.business_id == business.id, Service.is_active)
        .order_by(Service.name)
    ))


def own_service(db: Session, business: Business, service_id: int) -> Service | None:
    """This salon's active service, or None. Another salon's service and a
    retired one look exactly like a missing one."""
    service = db.get(Service, service_id)
    if service is None or service.business_id != business.id or not service.is_active:
        return None
    return service


def own_stylist(db: Session, business: Business, staff_id: int) -> Staff | None:
    """This salon's active stylist, or None."""
    staff = db.get(Staff, staff_id)
    if staff is None or staff.business_id != business.id or not staff.is_active:
        return None
    return staff


def offers(db: Session, staff: Staff, service: Service) -> bool:
    return db.get(StaffService, (staff.id, service.id)) is not None


def days_to_search(date_from: date | None, date_to: date | None,
                   today: date) -> tuple[date, date]:
    """The first and last salon-local day to search, both included.

    No dates: the next DEFAULT_DAYS days, starting today. Only date_from: that
    one day. Raises ValueError, in words a person or the model can act on."""
    if date_from is None:
        if date_to is not None:
            raise ValueError("date_to needs a date_from")
        return today, today + timedelta(days=DEFAULT_DAYS - 1)
    last = date_to or date_from
    if last < date_from:
        raise ValueError("date_to is before date_from")
    if (last - date_from).days + 1 > MAX_DAYS:
        raise ValueError(f"search at most {MAX_DAYS} days at a time")
    if last < today:
        raise ValueError(f"those dates are in the past; today is {today.isoformat()}")
    return date_from, last


def free_slots(db: Session, business: Business, service: Service, first_day: date,
               last_day: date, now: datetime, staff_id: int | None = None,
               earliest_start: str | None = None,
               latest_start: str | None = None) -> list[Slot]:
    """Free start times for the service, earliest first, from midnight on
    first_day to midnight after last_day, salon time.

    earliest_start and latest_start are "HH:MM" and apply on every day, so
    "after 5" means after 5 on each day, not only the first."""
    tz = ZoneInfo(business.time_zone)
    window_start = datetime.combine(first_day, time(0), tz)
    window_end = datetime.combine(last_day + timedelta(days=1), time(0), tz)
    slots = search_availability(db, service.id, window_start, window_end,
                                staff_id=staff_id, now=now)
    kept = []
    for slot in slots:
        clock = f"{slot.starts_at.astimezone(tz):%H:%M}"   # zero-padded, so strings compare
        if earliest_start and clock < earliest_start:
            continue
        if latest_start and clock > latest_start:
            continue
        kept.append(slot)
    return kept
