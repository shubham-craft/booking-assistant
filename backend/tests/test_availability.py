"""Unit tests for the pure availability functions. No database needed."""

# date/time for _to_interval tests; datetime/timedelta/timezone for the rest.
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

import pytest

# Importing a _private helper in tests is normal: tests are allowed to look inside.
from app.availability import (
    _local_days,
    _normalise_window,
    _to_interval,
    clip,
    search_availability,
    slice_block,
    subtract,
)

DENVER = ZoneInfo("America/Denver")
UTC = timezone.utc


def t(hour: int, minute: int = 0) -> datetime:
    """A Denver moment on Monday Dec 7, so tests read like the salon's clock."""
    return datetime(2026, 12, 7, hour, minute, tzinfo=DENVER)


# --- subtract: one test per case -------------------------------------------

def test_subtract_no_overlap():
    assert subtract([(t(14), t(18))], [(t(19), t(20))]) == [(t(14), t(18))]


def test_subtract_touching_is_not_overlap():
    # Half-open: a range starting exactly at 18:00 doesn't overlap 14-18.
    assert subtract([(t(14), t(18))], [(t(18), t(19))]) == [(t(14), t(18))]


def test_subtract_covers_start():
    assert subtract([(t(14), t(18))], [(t(13), t(15))]) == [(t(15), t(18))]


def test_subtract_covers_end():
    assert subtract([(t(14), t(18))], [(t(16), t(20))]) == [(t(14), t(16))]


def test_subtract_inside_splits():
    assert subtract([(t(14), t(18))], [(t(15), t(16))]) == [(t(14), t(15)), (t(16), t(18))]


def test_subtract_covers_everything():
    assert subtract([(t(14), t(18))], [(t(8), t(20))]) == []


def test_subtract_ana_monday():
    free = [(t(12), t(13)), (t(14), t(18))]
    assert subtract(free, [(t(14), t(16))]) == [(t(12), t(13)), (t(16), t(18))]


def test_subtract_two_busy_ranges():
    # Catches the "forgot result = pieces" bug.
    free = [(t(9), t(13)), (t(14), t(18))]
    busy = [(t(10), t(11)), (t(15), t(16))]
    assert subtract(free, busy) == [
        (t(9), t(10)), (t(11), t(13)), (t(14), t(15)), (t(16), t(18)),
    ]


def test_subtract_does_not_modify_input():
    free = [(t(14), t(18))]
    subtract(free, [(t(15), t(16))])
    assert free == [(t(14), t(18))]


def test_subtract_piece_after_takes_busy_zone():
    # Why _time_off converts to UTC: the "piece after" starts at busy_end,
    # so it carries the busy range's zone into the free block.
    busy_utc = (t(14).astimezone(UTC), t(16).astimezone(UTC))
    (piece,) = subtract([(t(14), t(18))], [busy_utc])
    assert piece[0].tzinfo is UTC


# --- slice_block -------------------------------------------------------------

def test_slice_colour_in_ana_afternoon():
    starts = slice_block((t(16), t(18)), timedelta(minutes=90))
    # 16:30 is in (ends exactly 18:00); 16:45 is out.
    assert starts == [t(16), t(16, 15), t(16, 30)]


def test_slice_block_too_short():
    assert slice_block((t(12), t(13)), timedelta(minutes=90)) == []


def test_slice_rounds_up_odd_start():
    starts = slice_block((t(16, 10), t(17)), timedelta(minutes=30))
    assert starts == [t(16, 15), t(16, 30)]


def test_slice_priya_wednesday_haircut():
    starts = slice_block((t(10), t(16)), timedelta(minutes=30))
    assert starts[0] == t(10)
    assert starts[-1] == t(15, 30)
    assert len(starts) == 23  # 10:00 to 15:30 every 15 minutes


# --- clip --------------------------------------------------------------------

def test_clip_cuts_to_window():
    assert clip((t(9), t(13)), t(12), t(20)) == (t(12), t(13))


def test_clip_outside_window_is_none():
    assert clip((t(9), t(11)), t(12), t(20)) is None


# --- _local_days ---------------------------------------------------------------

def test_local_days_uses_salon_dates_not_utc_dates():
    # 12:00-20:00 Denver on Dec 7 ends at 03:00 UTC on Dec 8, but it's one Denver day.
    assert _local_days(t(12), t(20), DENVER) == [date(2026, 12, 7)]


def test_local_days_two_day_window():
    end = datetime(2026, 12, 8, 20, tzinfo=DENVER)
    assert _local_days(t(12), end, DENVER) == [date(2026, 12, 7), date(2026, 12, 8)]


def test_local_days_midnight_end_includes_next_date():
    # Harmless (clip drops the next day's shifts), but it's why the wrapper
    # counts days itself instead of using len(_local_days(...)).
    end = datetime(2026, 12, 8, 0, tzinfo=DENVER)
    assert _local_days(t(0), end, DENVER) == [date(2026, 12, 7), date(2026, 12, 8)]


# --- _to_interval: the daylight-saving check -----------------------------------

def test_to_interval_winter_is_utc_minus_7():
    start, end = _to_interval(date(2026, 12, 7), time(9), time(17), DENVER)
    assert start == datetime(2026, 12, 7, 16, tzinfo=UTC)
    assert end == datetime(2026, 12, 8, 0, tzinfo=UTC)


def test_to_interval_summer_is_utc_minus_6():
    start, _ = _to_interval(date(2026, 7, 6), time(9), time(17), DENVER)
    assert start == datetime(2026, 7, 6, 15, tzinfo=UTC)


# --- _normalise_window ---------------------------------------------------------

def test_normalise_rejects_naive():
    with pytest.raises(ValueError):
        _normalise_window(datetime(2026, 12, 7, 12), t(18))


def test_normalise_converts_to_utc_same_moment():
    window = _normalise_window(t(12), t(18))
    assert window is not None
    start, end = window
    assert start.tzinfo is UTC and end.tzinfo is UTC
    assert (start, end) == (t(12), t(18))  # aware == compares moments
    assert start == datetime(2026, 12, 7, 19, tzinfo=UTC)


def test_normalise_empty_window_is_none():
    assert _normalise_window(t(12), t(12)) is None


def test_normalise_backwards_window_is_none():
    assert _normalise_window(t(18), t(12)) is None


def test_normalise_exactly_15_days_is_allowed():
    assert _normalise_window(t(12), t(12) + timedelta(days=15)) is not None


def test_normalise_over_15_days_raises():
    with pytest.raises(ValueError, match="15 days"):
        _normalise_window(t(12), t(12) + timedelta(days=15, minutes=1))


# --- search_availability's input checks (they run before any query) ------------

def test_search_rejects_naive_now():
    # A valid window, so the call reaches the now check; db=None proves no query ran.
    # match: the window's error also says "timezone-aware", so match the now message itself.
    with pytest.raises(ValueError, match="^now must be timezone-aware"):
        search_availability(None, 1, t(12), t(18), now=datetime(2026, 12, 15, 9, 0))  # type: ignore[arg-type]
