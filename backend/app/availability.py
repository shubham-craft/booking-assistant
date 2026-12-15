"""Availability search: which start times are free for a service.

Rules for this whole file:
- Every datetime is timezone-aware. A naive datetime (no zone) is a bug.
- Every interval is half-open: [start, end). The start counts, the end
  does not. So 16:00-18:00 and 18:00-19:00 touch but do NOT overlap.
- Working hours are clock times ("14:00") in the salon's zone.
- Every time is converted to UTC as it enters: the window in
  _normalise_window, working hours in _to_interval, time off in _time_off,
  bookings in _bookings.
  After that, all arithmetic happens in UTC, which has no daylight-saving jumps.
"""

# defaultdict: a dict that creates an empty list the first time you use a new key.
from collections import defaultdict

# dataclass: writes __init__, __repr__ and __eq__ for the Slot class for us.
from dataclasses import dataclass

# date = a calendar day, datetime = a moment, time = a clock reading,
# timedelta = a length of time, timezone.utc = the UTC zone object.
from datetime import date, datetime, time, timedelta, timezone

# ZoneInfo("America/Denver") knows Denver's rules, including when DST starts.
from zoneinfo import ZoneInfo

# select() builds a SELECT statement in SQLAlchemy 2.x style.
# and_() and or_() combine conditions inside .where() (used in _bookings).
from sqlalchemy import and_, or_, select

# Session is the type of the db object passed in (used for type hints).
from sqlalchemy.orm import Session

# The tables this file reads. Nothing here writes to the database.
from app.db.models import Booking, Business, Service, Staff, StaffService, TimeOff, WorkingHours

# Slots start on :00, :15, :30, :45.
STEP = timedelta(minutes=15)

# Safety limit, not the product rule. The wrapper enforces "14 local days";
# this is a looser ceiling (DST hour + midnight end) so a direct caller can't
# request a year. Keep it above 14 days.
MAX_WINDOW = timedelta(days=15)

# A type alias: "Interval" just means a (start, end) pair of datetimes.
# It's only a label for readers and type checkers; Python doesn't enforce it.
Interval = tuple[datetime, datetime]


# frozen=True makes Slot read-only after creation, so nothing can change a
# slot by accident after it's been computed.
@dataclass(frozen=True)
class Slot:
    staff_id: int  # who would do the service
    staff_name: str  # shown to the customer and the LLM
    starts_at: datetime  # aware, in UTC
    ends_at: datetime  # aware, in UTC; = starts_at + service duration


# ---------------------------------------------------------------------------
# Pure functions: no database. Tested alone in test_availability.py.
# ---------------------------------------------------------------------------


def subtract(free: list[Interval], busy: list[Interval]) -> list[Interval]:
    """Return what is left of `free` after removing every range in `busy`."""
    # Copy the input so we never modify the caller's list.
    result = list(free)

    # Outer loop: apply one busy range at a time to everything left so far.
    for busy_start, busy_end in busy:
        # The blocks that survive THIS busy range. Built fresh each time.
        pieces = []

        # Inner loop: test this busy range against every remaining block.
        for free_start, free_end in result:
            # General overlap test for half-open ranges (works in any order).
            # "not" flips it: this branch runs when they do NOT overlap.
            if not (free_start < busy_end and busy_start < free_end):
                # No overlap, or only touching: the block survives whole.
                pieces.append((free_start, free_end))
                # Skip the cutting below and go to the next block.
                continue

            # They overlap. Is there free time BEFORE the busy range?
            if free_start < busy_start:
                # Yes: keep from the block's start up to where busy begins.
                pieces.append((free_start, busy_start))

            # Separate "if", not "elif": in the "inside" case both are true,
            # which is how one block becomes two.
            # Is there free time AFTER the busy range?
            if free_end > busy_end:
                # Yes: keep from where busy ends up to the block's end.
                pieces.append((busy_end, free_end))

            # If neither "if" ran, busy covered the whole block, and nothing
            # was appended, so the block simply disappears.

        # Step 8 from the walkthrough: the next busy range cuts what's LEFT,
        # not the original list. Forgetting this brings removed time back.
        result = pieces

    # Every busy range has been applied.
    return result


def _round_up(moment: datetime, step: timedelta) -> datetime:
    """Round a moment up to the next step mark: 16:10 -> 16:15, 16:15 -> 16:15."""
    # Step length in whole minutes (15). Assumes step divides an hour evenly.
    step_minutes = int(step.total_seconds() // 60)

    # How far past the last mark we are. For 16:10:00 that's 10 minutes.
    # Seconds and microseconds count too, so 16:15:30 rounds up to 16:30.
    extra = timedelta(
        minutes=moment.minute % step_minutes,
        seconds=moment.second,
        microseconds=moment.microsecond,
    )

    # Already exactly on a mark: leave it alone.
    if extra == timedelta(0):
        return moment

    # Go back to the previous mark (16:00), then forward one step (16:15).
    return moment - extra + step


def slice_block(block: Interval, duration: timedelta, step: timedelta = STEP) -> list[datetime]:
    """Every start time in `block` where the whole service fits."""
    # Unpack the pair into two names.
    block_start, block_end = block

    # Begin at the first clean mark inside the block.
    start = _round_up(block_start, step)

    # Collected start times.
    starts = []

    # Keep going while the WHOLE service fits. "<=" because the service may
    # end exactly at block_end (half-open: the end isn't part of the block).
    # With "<" you would lose 16:30 for a 90-minute Colour in 16:00-18:00.
    while start + duration <= block_end:
        # This start fits: record it.
        starts.append(start)
        # Move to the next mark.
        start += step

    # Empty list if even the first start didn't fit (block too short).
    return starts


def clip(block: Interval, window_start: datetime, window_end: datetime) -> Interval | None:
    """Cut a block down to the search window. None if nothing is left."""
    # The later of the two starts.
    start = max(block[0], window_start)
    # The earlier of the two ends.
    end = min(block[1], window_end)
    # Start at or after end means the block and window don't overlap.
    if start >= end:
        return None
    # Otherwise, the overlapping part.
    return (start, end)


# ---------------------------------------------------------------------------
# Time-zone helpers
# ---------------------------------------------------------------------------


def _normalise_window(window_start: datetime, window_end: datetime) -> Interval | None:
    """Validate the window and return it in UTC. None if it's empty."""
    # Reject naive times; we couldn't know which moment they mean.
    if window_start.tzinfo is None or window_end.tzinfo is None:
        raise ValueError("window_start and window_end must be timezone-aware")

    # Convert both ends to UTC, so every later "+ step" and "+ duration"
    # (and every max/min in clip) works on UTC datetimes.
    window_start = window_start.astimezone(timezone.utc)
    window_end = window_end.astimezone(timezone.utc)

    # Empty or backwards window: nothing can fit.
    if window_end <= window_start:
        return None

    # Too long (see MAX_WINDOW). The message is built from the constant so
    # the two can't drift apart.
    if window_end - window_start > MAX_WINDOW:
        raise ValueError(f"window is longer than {MAX_WINDOW.days} days")

    return (window_start, window_end)


def _local_days(window_start: datetime, window_end: datetime, tz: ZoneInfo) -> list[date]:
    """Every salon-local calendar date the window touches."""
    # Convert the window's start to salon time, then keep just the date.
    # (A window starting 2026-12-08 03:00 UTC is still Dec 7 in Denver.)
    first = window_start.astimezone(tz).date()
    # Same for the end.
    last = window_end.astimezone(tz).date()
    # Collected dates.
    days = []
    # Walk from the first date to the last, inclusive.
    d = first
    while d <= last:
        days.append(d)
        # Dates have no zone, so adding a day is always exact.
        d += timedelta(days=1)
    return days


def _to_interval(day: date, start: time, end: time, tz: ZoneInfo) -> Interval:
    """A clock-time rule on a given date -> a real Interval in UTC.

    Ana, Mon 2026-12-07, 14:00-18:00, Denver -> 21:00-01:00(next day) UTC.
    """
    # combine glues date + clock time and attaches the zone: "Dec 7, 14:00
    # Denver". ZoneInfo works out whether that date is UTC-7 or UTC-6.
    # astimezone(timezone.utc) then converts to the same moment in UTC.
    start_utc = datetime.combine(day, start, tzinfo=tz).astimezone(timezone.utc)
    # Same for the end of the shift.
    end_utc = datetime.combine(day, end, tzinfo=tz).astimezone(timezone.utc)
    # Why convert to UTC here? Python's "aware datetime + timedelta" adds
    # wall-clock time within the same zone. On a DST-change day in Denver,
    # that can be an hour off. In UTC there are no jumps, so every later
    # "+ duration" and "+ step" is exact.
    return (start_utc, end_utc)


# ---------------------------------------------------------------------------
# Database queries: each returns plain data so the main loop stays simple.
# ---------------------------------------------------------------------------


def _staff_offering(db: Session, service_id: int, staff_id: int | None) -> list[Staff]:
    """Step 1: active staff linked to this service (or just one, if asked)."""
    # SELECT staff.* FROM staff JOIN staff_services ON staff_id = staff.id
    stmt = (
        select(Staff)
        .join(StaffService, StaffService.staff_id == Staff.id)
        # WHERE staff_services.service_id = :service_id AND staff.is_active
        # .is_(True) writes "IS true" in SQL; == True also works but linters complain.
        .where(StaffService.service_id == service_id, Staff.is_active.is_(True))
        # Fixed order so results are the same every run.
        .order_by(Staff.id)
    )
    # The customer asked for a specific stylist: add one more filter.
    if staff_id is not None:
        stmt = stmt.where(Staff.id == staff_id)
    # scalars() gives Staff objects (not rows of tuples); list() runs the query.
    return list(db.scalars(stmt))


def _working_hours(db: Session, staff_ids: list[int]) -> dict[int, list[WorkingHours]]:
    """Step 2: all working_hours rows for these staff, grouped by staff_id."""
    # One query for everyone: WHERE staff_id IN (1, 2, 3). Uses the
    # (staff_id, weekday) index via the leftmost-prefix rule.
    stmt = select(WorkingHours).where(WorkingHours.staff_id.in_(staff_ids))
    # staff_id -> list of their rows. New keys start as an empty list.
    grouped: dict[int, list[WorkingHours]] = defaultdict(list)
    # Run the query and sort each row into its person's list.
    for row in db.scalars(stmt):
        grouped[row.staff_id].append(row)
    return grouped


def _time_off(
    db: Session, staff_ids: list[int], window_start: datetime, window_end: datetime
) -> dict[int, list[Interval]]:
    """Time off that overlaps the window, as Intervals, grouped by staff_id."""
    stmt = select(TimeOff).where(
        # Only these staff.
        TimeOff.staff_id.in_(staff_ids),
        # The same overlap test as subtract, done by Postgres:
        # starts before the window ends AND ends after the window starts.
        TimeOff.starts_at < window_end,
        TimeOff.ends_at > window_start,
    )
    grouped: dict[int, list[Interval]] = defaultdict(list)
    for row in db.scalars(stmt):
        # timestamptz columns come back aware, but in the connection's time
        # zone, which isn't always UTC. A time-off end can become the start
        # of a free block, so convert to UTC to keep all arithmetic in UTC.
        grouped[row.staff_id].append(
            (row.starts_at.astimezone(timezone.utc), row.ends_at.astimezone(timezone.utc))
        )
    return grouped


def _bookings(
    db: Session, staff_ids: list[int], window_start: datetime, window_end: datetime, now: datetime
) -> dict[int, list[Interval]]:
    """Live bookings (confirmed, or held and not yet expired) that overlap the window."""
    stmt = select(Booking).where(
        # Only these staff. Together with starts_at, this can use the
        # (staff_id, starts_at) index.
        Booking.staff_id.in_(staff_ids),
        # The same overlap test as _time_off: starts before the window
        # ends AND ends after the window starts.
        Booking.starts_at < window_end,
        Booking.ends_at > window_start,
        # Which bookings still take up the stylist's time:
        or_(
            # A confirmed booking always does, until it's cancelled or moved.
            Booking.status == "confirmed",
            # A hold does only while its clock is running. Once hold_expires_at
            # has passed it counts as free, even if the row still says 'held'
            # because the cleanup job hasn't marked it 'expired' yet.
            # ">" not ">=": at the exact expiry moment the hold is already gone,
            # matching confirm's "hold_expires_at > now()" check.
            and_(Booking.status == "held", Booking.hold_expires_at > now),
        ),
        # Everything else (expired, released, cancelled) is left out, so it
        # never blocks a slot.
    )
    grouped: dict[int, list[Interval]] = defaultdict(list)
    for row in db.scalars(stmt):
        # As in _time_off: timestamptz comes back in the connection's zone,
        # so convert to UTC before these become edges of free blocks.
        grouped[row.staff_id].append(
            (row.starts_at.astimezone(timezone.utc), row.ends_at.astimezone(timezone.utc))
        )
    return grouped


# ---------------------------------------------------------------------------
# The function the API and the LLM tool will call
# ---------------------------------------------------------------------------


def search_availability(
    db: Session,
    service_id: int,
    window_start: datetime,
    window_end: datetime,
    staff_id: int | None = None,
    now: datetime | None = None,
) -> list[Slot]:
    # Naive check, UTC conversion and 15-day safety cap, all before touching the db.
    window = _normalise_window(window_start, window_end)
    if window is None:
        return []
    window_start, window_end = window

    # "now" decides which holds are still running (see _bookings).
    # Tests pass a fixed moment; real callers leave it out and get the current time.
    if now is None:
        now = datetime.now(timezone.utc)
    # A naive now would reach Postgres as a zoneless timestamp and be read in the
    # session's zone, so the hold check would be silently off by hours. Refuse it.
    elif now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    else:
        now = now.astimezone(timezone.utc)  # same rule as every other input: UTC inside

    # Never offer times that have already passed. Both values are UTC here.
    # Moving the window's start is enough: clip cuts earlier working hours
    # off, and slice_block rounds the new start up to the grid (14:07 -> 14:15).
    window_start = max(window_start, now)
    # The whole window was in the past: nothing to offer.
    if window_end <= window_start:
        return []

    # Look up the service by primary key. None if the id doesn't exist.
    service = db.get(Service, service_id)
    # Unknown or retired service (like Perm): no slots.
    if service is None or not service.is_active:
        return []
    # Minutes from the table -> a timedelta we can add to datetimes.
    duration = timedelta(minutes=service.duration_minutes)

    # The salon this service belongs to (not "the only salon": there can be many).
    # The foreign key guarantees the row exists.
    business = db.get(Business, service.business_id)
    if business is None:
        raise RuntimeError(f"Service {service_id} has no business")
    # The zone used to turn clock times into moments.
    tz = ZoneInfo(business.time_zone)

    # Step 1: who offers this service.
    staff_list = _staff_offering(db, service_id, staff_id)
    # Nobody: stop before running more queries.
    if not staff_list:
        return []
    # Just the ids, for the IN (...) filters.
    staff_ids = [s.id for s in staff_list]

    # Fetch everything once, for all staff together (4 queries total, not 4 per person).
    hours = _working_hours(db, staff_ids)
    time_off = _time_off(db, staff_ids, window_start, window_end)
    bookings = _bookings(db, staff_ids, window_start, window_end, now)

    # The salon-local dates the window touches. Same for every stylist (it uses
    # the salon's zone), so work it out once here, not once per person.
    days = _local_days(window_start, window_end, tz)

    # Collected results for everyone.
    slots: list[Slot] = []

    # Work out each person's slots separately.
    for staff in staff_list:
        # This person's free blocks, as real UTC intervals.
        # Reset per PERSON (not per day), so a multi-day window keeps every day.
        free: list[Interval] = []

        # Steps 2-3: for each salon-local date in the window...
        for day in days:
            # ...look at each of this person's weekly rules...
            # (.get(..., []) gives an empty list for someone with no hours.)
            for rule in hours.get(staff.id, []):
                # ...and keep the ones for this weekday (0 = Monday, same as Python).
                if rule.weekday == day.weekday():
                    # Turn "Monday 14:00-18:00" into "Dec 7 21:00 - Dec 8 01:00 UTC".
                    free.append(_to_interval(day, rule.start_time, rule.end_time, tz))

        # Step 4: cut every block to the window; clip returns None for blocks
        # fully outside it, and the "if b is not None" drops those.
        free = [b for b in (clip(b, window_start, window_end) for b in free) if b is not None]

        # Step 5: remove time off.
        free = subtract(free, time_off.get(staff.id, []))

        # Step 6: remove live bookings (confirmed, or held and not expired).
        free = subtract(free, bookings.get(staff.id, []))

        # Step 7: slice each remaining block into start times.
        for block in free:
            for start in slice_block(block, duration):
                # Positional arguments, in the order the dataclass fields are declared.
                slots.append(Slot(staff.id, staff.name, start, start + duration))

    # Step 8: earliest first; same time -> alphabetical, so output is stable.
    slots.sort(key=lambda s: (s.starts_at, s.staff_name))
    return slots
