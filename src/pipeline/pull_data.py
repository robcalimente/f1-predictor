"""Incrementally ingest missing, completed F1 rounds without replacing good history.
Scheduled runs emit a GitHub Actions gate; idle weeks do not rebuild artifacts.
"""
import argparse
import os
import time
from pathlib import Path

import fastf1
import pandas as pd

from result_coverage import official_qatar_backfill
from season_schedule import SCHEDULE_DIR, completed_events, forecast_event, get_schedule, normalize, utc_now

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".fastf1_cache"
RAW_DIR = REPO_ROOT / "data" / "raw"
PROCESSED_DIR = REPO_ROOT / "data" / "processed"

CACHE_DIR.mkdir(exist_ok=True)
RAW_DIR.mkdir(parents=True, exist_ok=True)
fastf1.Cache.enable_cache(str(CACHE_DIR))

# Track-status codes from FastF1's race control feed. Safety car / VSC
# periods are what makes a race's finishing order diverge from grid order --
# a circuit-level history of how often that happens is a genuine predictive
# signal, not just trivia.
SAFETY_CAR_STATUS_CODES = {"4", "5", "6"}  # Safety Car, Red Flag, VSC deployed

# A single stray "Rainfall: True" sample out of a whole session is sensor
# noise, not a wet race (verified: 2018 French GP shows 1/102 samples True
# despite being a dry race). Requiring rain across a meaningful fraction of
# the session filters that out while still catching real wet races (2023
# Dutch GP: 0.23, 2021 Belgian GP washout: 0.84).
RAIN_FRACTION_THRESHOLD = 0.05

# Weather/safety-car data needs a much heavier per-session API load (laps +
# messages, not just results) than the rest of the pull, and FastF1's public
# API caps at 500 calls/hour. Backfilling all 9 seasons in one pass reliably
# blows through that. Circuit-level rain/SC tendency doesn't need a full
# decade of history to be a meaningful prior, so it's scoped to recent
# seasons only -- 2018-2020 rows simply have these fields as null and fall
# back to the calendar-wide average in feature engineering.
WEATHER_MIN_SEASON = 2021


def race_conditions(session) -> dict:
    """Weather + safety-car summary for one race session. Requires the
    session to have been loaded with laps=True (track_status needs it) and
    weather=True. Any field FastF1 could not load comes back None (unknown)
    rather than raising or defaulting to a fabricated "dry, no safety car"."""
    rained = None
    avg_track_temp = None
    try:
        weather = session.weather_data
        if weather is not None and not weather.empty:
            rained = bool(weather["Rainfall"].mean() > RAIN_FRACTION_THRESHOLD)
            avg_track_temp = float(weather["TrackTemp"].mean())
    except Exception:
        # session.load() only *warns* when a fetch fails -- the attribute
        # access is what raises. Unguarded, that propagated out of
        # pull_season() and made main() abandon the entire season. Leave the
        # field unknown (null) rather than asserting a dry race; feature
        # engineering already falls back to the circuit/global prior.
        pass

    safety_car = None
    try:
        if session.track_status is not None and not session.track_status.empty:
            safety_car = bool(session.track_status["Status"].isin(SAFETY_CAR_STATUS_CODES).any())
    except Exception:
        pass  # track_status not available for some older/incomplete sessions

    return {"rained": rained, "avg_track_temp": avg_track_temp, "safety_car": safety_car}


def session_speeds(session) -> dict:
    """Per-driver pace summary from the lap data we already load for
    track_status -- speed trap and best lap. Costs no extra API calls.

    Raw values only; they are meaningless across circuits until normalized
    within a race (340 km/h at Monza and 300 at Monaco can say the same thing
    about a car relative to its field), which build_features does.
    """
    speeds = {}
    try:
        laps = session.laps
    except Exception:
        return speeds
    if laps is None or laps.empty or "Driver" not in laps.columns:
        return speeds

    for drv, g in laps.groupby("Driver"):
        trap = g["SpeedST"].median() if "SpeedST" in g.columns else None
        lap_times = g["LapTime"].dropna() if "LapTime" in g.columns else []
        speeds[str(drv)] = {
            "speed_trap_median": float(trap) if trap is not None and pd.notna(trap) else None,
            "best_lap_seconds": (
                float(lap_times.min().total_seconds()) if len(lap_times) else None
            ),
        }
    return speeds


def pull_season(year: int, schedule=None) -> pd.DataFrame:
    if schedule is None:
        schedule = fastf1.get_event_schedule(year, include_testing=False)
    rows = []
    for _, event in schedule.iterrows():
        round_num = event["RoundNumber"]
        event_name = event["EventName"]
        is_sprint = "sprint" in str(event.get("EventFormat", "")).lower()

        pull_weather = year >= WEATHER_MIN_SEASON

        for session_code, session_label in [("Q", "quali"), ("R", "race")]:
            try:
                session = fastf1.get_session(year, round_num, session_code)
                if session_label == "race" and pull_weather:
                    # laps=True is needed for track_status (safety car);
                    # telemetry stays off, that's the expensive part we
                    # don't need for this.
                    session.load(laps=True, telemetry=False, weather=True, messages=True)
                else:
                    session.load(laps=False, telemetry=False, weather=False, messages=False)
            except Exception as exc:
                print(f"  skip {year} R{round_num} {event_name} {session_label}: {exc}")
                continue

            results = session.results
            if results is None or results.empty:
                continue

            conditions = (
                race_conditions(session)
                if session_label == "race" and pull_weather
                else {"rained": None, "avg_track_temp": None, "safety_car": None}
            )

            speeds = (
                session_speeds(session)
                if session_label == "race" and pull_weather
                else {}
            )

            for _, r in results.iterrows():
                rows.append(
                    {
                        "season": year,
                        "round": round_num,
                        "event_name": event_name,
                        "circuit": event.get("Location", event_name),
                        "country": event.get("Country", ""),
                        "is_sprint_weekend": is_sprint,
                        "session": session_label,
                        "driver": r.get("Abbreviation", ""),
                        "driver_full_name": r.get("FullName", ""),
                        "team": r.get("TeamName", ""),
                        "grid_position": r.get("GridPosition", None),
                        "finish_position": r.get("Position", None),
                        "classified_status": r.get("Status", ""),
                        "points": r.get("Points", None),
                        "q_time_seconds": (
                            r.get("Q3").total_seconds()
                            if session_label == "quali" and pd.notna(r.get("Q3", None))
                            else (
                                r.get("Q2").total_seconds()
                                if session_label == "quali" and pd.notna(r.get("Q2", None))
                                else (
                                    r.get("Q1").total_seconds()
                                    if session_label == "quali" and pd.notna(r.get("Q1", None))
                                    else None
                                )
                            )
                        ),
                        "rained": conditions["rained"],
                        "avg_track_temp": conditions["avg_track_temp"],
                        "safety_car": conditions["safety_car"],
                        "speed_trap_median": speeds.get(
                            str(r.get("Abbreviation", "")), {}
                        ).get("speed_trap_median"),
                        "best_lap_seconds": speeds.get(
                            str(r.get("Abbreviation", "")), {}
                        ).get("best_lap_seconds"),
                    }
                )
            time.sleep(0.5)  # be polite to the API

    return pd.DataFrame(rows)


def complete_rounds(raw):
    """Completed rounds in an existing trusted snapshot."""
    if raw.empty:
        return set()
    race = raw.loc[raw["session"].eq("race")]
    quali = raw.loc[raw["session"].eq("quali")]
    return {
        int(rnd) for rnd, group in race.groupby("round")
        if group["finish_position"].eq(1).sum() == 1
        and group["driver"].is_unique
        and group["driver"].notna().all()
        and len(group) >= 18
        and quali.loc[quali["round"].eq(rnd), "finish_position"].eq(1).any()
    }


def validate_round(rows, year, round_number, expected_drivers):
    if rows.empty or not rows["season"].eq(year).all() or not rows["round"].eq(round_number).all():
        raise RuntimeError(f"{year} R{round_number}: empty or wrong round returned")
    race = rows.loc[rows["session"].eq("race")]
    quali = rows.loc[rows["session"].eq("quali")]
    for frame in (race, quali):
        if frame["driver"].isna().any() or frame["driver"].astype(str).str.strip().eq("").any() or not frame["driver"].is_unique:
            raise RuntimeError(f"{year} R{round_number}: invalid driver IDs")
    # Q can legitimately omit drivers who did not take part. Require the
    # complete race entry list and genuine qualifying evidence.
    if (len(race) != expected_drivers or race["finish_position"].eq(1).sum() != 1
        or race["points"].isna().any() or len(quali) < expected_drivers - 3
        or quali["finish_position"].eq(1).sum() != 1):
        raise RuntimeError(
            f"{year} R{round_number}: incomplete results "
            f"({len(quali)} qualifying, {len(race)} race; expected {expected_drivers} race)"
        )


def expected_field(year, existing):
    grid = REPO_ROOT / "data" / "season_grids" / f"{year}.csv"
    if grid.exists():
        return len(pd.read_csv(grid))
    if not existing.empty:
        complete = complete_rounds(existing)
        if complete:
            return int(existing.loc[existing["round"].eq(max(complete)) & existing["session"].eq("race"), "driver"].nunique())
    return 22 if year >= 2026 else 20


def update_season(year, schedule, as_of=None):
    """Append/replace only incomplete rounds, validate and write atomically."""
    path = RAW_DIR / f"results_{year}.parquet"
    existing = pd.read_parquet(path) if path.exists() else pd.DataFrame()
    due = completed_events(schedule, as_of)
    needed = due.loc[~due["RoundNumber"].isin(complete_rounds(existing))]
    if needed.empty:
        print(f"{year}: all completed rounds already on disk")
        return False
    print(f"{year}: fetching only missing completed rounds {needed['RoundNumber'].tolist()}")
    field = expected_field(year, existing)
    incoming = []
    for _, event in needed.iterrows():
        rnd = int(event["RoundNumber"])
        rows = pull_season(year, needed.loc[needed["RoundNumber"].eq(rnd)])
        if year == 2026 and rnd == 22:
            rows = official_qatar_backfill(rows, REPO_ROOT / "data" / "official_results" / "qatar_2026.csv")
        validate_round(rows, year, rnd, field)
        incoming.append(rows)
    keep = existing.loc[~existing["round"].isin(needed["RoundNumber"])] if not existing.empty else existing
    updated = pd.concat([keep, *incoming], ignore_index=True)
    if not set(due["RoundNumber"]).issubset(complete_rounds(updated)):
        raise RuntimeError(f"{year}: missing completed race results; preserving existing file")
    tmp = path.with_suffix(".tmp.parquet")
    updated.to_parquet(tmp, index=False)
    tmp.replace(path)
    print(f"{year}: added {len(needed)} round(s), {len(updated)} total rows")
    return True


def workflow_needed(changed, schedule, as_of=None):
    current = PROCESSED_DIR / "next_race_predictions.parquet"
    if current.exists():
        forecast = pd.read_parquet(current)
        ids = forecast[["season", "round"]].drop_duplicates()
        if len(ids) != 1:
            raise RuntimeError("Live forecast has invalid season/round identity")
        ident = tuple(int(x) for x in ids.iloc[0])
        raw_path = RAW_DIR / f"results_{ident[0]}.parquet"
        if raw_path.exists() and ident[1] in complete_rounds(pd.read_parquet(raw_path)):
            return True  # archive original after scoring, including rollover
    else:
        ident = None
    event = forecast_event(schedule, as_of)
    if event is not None and ident != (utc_now(as_of).year, int(event["RoundNumber"])):
        return True
    return changed


def main(as_of=None, scheduled=False):
    now = utc_now(as_of)
    current_year = now.year
    changed = False
    # Check the previous year too so an unfinished finale is not abandoned
    # at midnight Jan 1; older existing snapshots remain untouched.
    for year in range(2018, current_year + 1):
        path = RAW_DIR / f"results_{year}.parquet"
        if (year < 2026 or year < current_year - 1) and path.exists():
            continue
        prior_snapshot = SCHEDULE_DIR / f"{year}.csv"
        schedule = (normalize(pd.read_csv(prior_snapshot)) if year < current_year and prior_snapshot.exists()
                    else get_schedule(year))
        changed = update_season(year, schedule, now) or changed
        if year == current_year:
            current_schedule = schedule
    run = workflow_needed(changed, current_schedule, now)
    print("Pipeline needed" if run else "No completed race or upcoming forecast due; skipping rebuild")
    if scheduled and os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"run_pipeline={str(run).lower()}\n")
    return run


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduled", action="store_true", help="Emit workflow gate")
    args = parser.parse_args()
    main(scheduled=args.scheduled)
