"""Check completed race coverage before publishing a new forecast."""
import pandas as pd


def official_qatar_backfill(raw, official_path):
    """Add the official classification only when FastF1 omitted the main race.

    Qualifying supplies driver/team IDs and event metadata, not race outcomes.
    The CSV supplies the FIA classification, fastest laps and F1 starting grid.
    Unknown race telemetry is left null. Native race results take precedence.
    """
    if raw.empty:
        return raw
    qatar = raw["round"].eq(22) & raw["event_name"].eq("Qatar Grand Prix")
    if (qatar & raw["session"].eq("race") & raw["finish_position"].eq(1)).any():
        return raw
    qualifying = raw.loc[qatar & raw["session"].eq("quali")].copy()
    if qualifying.empty:
        return raw
    official = pd.read_csv(official_path)
    if not qualifying["driver"].is_unique or set(qualifying["driver"]) != set(official["driver"]):
        raise ValueError("Qatar backfill: official driver list does not match the qualifying data")
    inherited = qualifying.drop(columns=official.columns.drop("driver").tolist())
    race = inherited.merge(official, on="driver", validate="one_to_one")
    race["session"] = "race"
    for name in ("q_time_seconds", "rained", "avg_track_temp", "safety_car", "speed_trap_median"):
        race[name] = None
    return pd.concat(
        [raw.loc[~(qatar & raw["session"].eq("race"))], race.reindex(columns=raw.columns)],
        ignore_index=True,
    )


def missing_completed_races(raw, schedule, as_of=None):
    """List scheduled races at least six hours past start without a winner row."""
    now = pd.Timestamp.now(tz="UTC") if as_of is None else pd.Timestamp(as_of)
    if now.tzinfo is None:
        raise ValueError("as_of must include a timezone")
    found = set()
    if not raw.empty:
        winners = raw["session"].eq("race") & raw["finish_position"].eq(1)
        found = set(raw.loc[winners, "round"])
    missing = []
    for _, event in schedule.iterrows():
        if int(event["RoundNumber"]) <= 0 or str(event["EventFormat"]).lower() in {"testing", "cancelled", "canceled"}:
            continue
        for slot in range(1, 6):
            if str(event.get(f"Session{slot}", "")).lower() != "race":
                continue
            start = pd.to_datetime(event.get(f"Session{slot}DateUtc"), utc=True)
            if pd.notna(start) and now >= start + pd.Timedelta(hours=6) and event["RoundNumber"] not in found:
                missing.append(f"R{event['RoundNumber']} {event['EventName']}")
            break
    return missing
