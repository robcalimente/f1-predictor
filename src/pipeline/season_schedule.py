"""Season calendar lookup and conservative race-week gates.

The provider's current calendar is preferred. A dated official-calendar
snapshot covers the period before FastF1 exposes a new season. Published
qualifying and race start times are normalized to UTC.
"""
from pathlib import Path
import fastf1
import pandas as pd

SCHEDULE_DIR = Path(__file__).resolve().parents[2] / "data" / "season_schedules"


def utc_now(as_of=None):
    now = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    if now.tzinfo is None:
        raise ValueError("as_of must include a timezone")
    return now.tz_convert("UTC")


def active_events(schedule):
    if schedule is None or schedule.empty:
        raise RuntimeError("No race schedule returned")
    events = schedule.loc[
        schedule["RoundNumber"].gt(0)
        & ~schedule["EventFormat"].astype(str).str.lower().isin({"testing", "cancelled", "canceled"})
    ].copy().sort_values("RoundNumber")
    if events.empty or events["RoundNumber"].duplicated().any():
        raise RuntimeError("No usable, unique race schedule returned")
    return events


def session_time(event, label):
    for slot in range(1, 6):
        if str(event.get(f"Session{slot}", "")).lower() == label.lower():
            return pd.to_datetime(event.get(f"Session{slot}DateUtc"), utc=True)
    return pd.NaT


def normalize(schedule):
    events = active_events(schedule)
    starts = events.apply(lambda row: session_time(row, "Race"), axis=1)
    qualifying = events.apply(lambda row: session_time(row, "Qualifying"), axis=1)
    if starts.isna().any():
        raise RuntimeError("Race start times missing from provider schedule")
    events["race_start"] = starts
    events["race_ready"] = starts + pd.Timedelta(hours=6)
    events["forecast_open"] = starts - pd.Timedelta(days=5)
    events["forecast_close"] = qualifying.fillna(starts - pd.Timedelta(days=1))
    if events[["race_ready", "forecast_open", "forecast_close"]].isna().any().any():
        raise RuntimeError("Incomplete calendar dates")
    return events


def get_schedule(year):
    try:
        return normalize(fastf1.get_event_schedule(year, include_testing=False))
    except Exception as exc:
        fallback = SCHEDULE_DIR / f"{year}.csv"
        if not fallback.is_file():
            raise RuntimeError(f"No race calendar available for {year}: {exc}") from exc
        print(f"{year}: provider calendar unavailable; using official calendar snapshot")
        return normalize(pd.read_csv(fallback))


def completed_events(schedule, as_of=None):
    return schedule.loc[schedule["race_ready"].le(utc_now(as_of))]


def forecast_event(schedule, as_of=None):
    now = utc_now(as_of)
    matches = schedule.loc[schedule["forecast_open"].le(now) & schedule["forecast_close"].gt(now)]
    return None if matches.empty else matches.iloc[0]
