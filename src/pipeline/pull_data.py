"""Pull race + qualifying results for all seasons in SEASON_RANGE via FastF1.

Writes one row per driver per race to data/raw/results_<year>.parquet.
Safe to re-run: skips a PAST season's file if it already exists (those are
final and won't change). The current calendar year is always re-pulled in
full, since new races keep completing throughout its season -- otherwise a
weekly automation run would never pick up that week's new result once the
file exists once. Set FORCE=1 to re-pull every season regardless.
"""
import datetime
import os
import time
from pathlib import Path

import fastf1
import pandas as pd

from result_coverage import missing_completed_races, official_qatar_backfill

REPO_ROOT = Path(__file__).resolve().parents[2]
CACHE_DIR = REPO_ROOT / ".fastf1_cache"
RAW_DIR = REPO_ROOT / "data" / "raw"
SEASON_RANGE = range(2018, 2027)  # 2018-2026 inclusive
CURRENT_SEASON = datetime.date.today().year
FORCE = os.environ.get("FORCE") == "1"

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
        is_sprint = "Sprint" in str(event.get("EventFormat", ""))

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


def main():
    current_ok = False
    current_note = "not attempted"

    for year in SEASON_RANGE:
        out_path = RAW_DIR / f"results_{year}.parquet"
        is_current_season = year == CURRENT_SEASON
        if out_path.exists() and not FORCE and not is_current_season:
            print(f"{year}: already pulled, skipping (set FORCE=1 to refresh)")
            continue

        print(f"{year}: pulling...")
        try:
            schedule = fastf1.get_event_schedule(year, include_testing=False)
            df = pull_season(year, schedule)
            if year == 2026:
                df = official_qatar_backfill(
                    df, REPO_ROOT / "data" / "official_results" / "qatar_2026.csv"
                )
            if is_current_season:
                missing = missing_completed_races(df, schedule)
                if missing:
                    current_note = "missing completed race results: " + ", ".join(missing)
                    print(f"{year}: {current_note}; keeping existing file")
                    continue
        except Exception as exc:
            print(f"{year}: failed entirely: {exc}")
            if is_current_season:
                current_note = f"pull raised {type(exc).__name__}: {exc}"
            continue

        if df.empty:
            print(f"{year}: no data returned (season may not have started yet)")
            if is_current_season:
                # Only legitimate before the season's opening race.
                current_ok = not out_path.exists()
                current_note = "pull returned no rows"
            continue

        if out_path.exists():
            existing_rows = len(pd.read_parquet(out_path))
            # A rate-limited or otherwise partial re-pull of the current
            # season must never clobber a more-complete previous pull --
            # this happened once already (a CI run got rate-limited and
            # silently overwrote a full season with a handful of rows).
            if len(df) < existing_rows:
                print(
                    f"{year}: new pull has fewer rows ({len(df)}) than the existing "
                    f"file ({existing_rows}) -- keeping the existing file, not overwriting"
                )
                if is_current_season:
                    current_note = (
                        f"pull returned {len(df)} rows vs {existing_rows} already on disk"
                    )
                continue

        df.to_parquet(out_path, index=False)
        print(f"{year}: wrote {len(df)} rows to {out_path}")
        if is_current_season:
            current_ok = True
            current_note = f"wrote {len(df)} rows"

    check_current_season(current_ok, current_note)


def check_current_season(ok: bool, note: str) -> None:
    """Fail the run rather than let a stale current season through.

    Everything downstream -- features, models, predictions, dashboard -- is
    rebuilt unconditionally and republished with a fresh "Updated" timestamp.
    So a swallowed pull failure doesn't show up as a broken build; it shows up
    as a dashboard that confidently displays last month's data. Exiting
    non-zero here is what makes that failure visible.
    """
    if CURRENT_SEASON not in SEASON_RANGE:
        print(
            f"{CURRENT_SEASON} is outside SEASON_RANGE {SEASON_RANGE.start}-"
            f"{SEASON_RANGE.stop - 1}; extend it to keep pulling current results."
        )
        return
    if not ok:
        raise SystemExit(
            f"ERROR {CURRENT_SEASON}: {note}. Refusing to continue -- the rest of the "
            "pipeline would rebuild from the previous pull and republish the dashboard "
            "with a fresh timestamp, hiding the fact that no new data arrived."
        )


if __name__ == "__main__":
    main()
