"""Generate predictions for the next unraced event on the calendar, using the
final models (trained on all available data) and the current as-of-now
feature snapshot (data/processed/feature_state.pkl from build_features.py).

The opener uses the confirmed season grid; subsequent forecasts use the most
recent completed race as a proxy for the current driver/team lineup.

Output: data/processed/next_race_predictions.parquet, moved to
last_pre_race_predictions.parquet once the season is complete.
"""
import pickle
import shutil
from pathlib import Path

import fastf1
import pandas as pd

from build_features import driver_archetype_blend, team_form_blend, circuit_conditions_blend, era_for_season
from circuit_lookup import event_to_circuit_key
from train_model import FEATURE_COLS
from season_schedule import forecast_event, get_schedule, utc_now

REPO_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DIR = REPO_ROOT / "data" / "processed"
MODELS_DIR = REPO_ROOT / "models"
ARCHETYPE_CSV = REPO_ROOT / "data" / "circuit_archetypes.csv"
CACHE_DIR = REPO_ROOT / ".fastf1_cache"

GRID_DIR = REPO_ROOT / "data" / "season_grids"


def find_next_race(features_df, as_of=None, schedule=None):
    now = utc_now(as_of)
    year = now.year
    CACHE_DIR.mkdir(exist_ok=True)
    fastf1.Cache.enable_cache(str(CACHE_DIR))
    schedule = get_schedule(year) if schedule is None else schedule
    event = forecast_event(schedule, now)
    if event is None:
        return None
    round_number = int(event["RoundNumber"])
    if ((features_df["season"].eq(year)) & (features_df["round"].eq(round_number))).any():
        return None
    return {
        "season": year,
        "round": round_number,
        "event_name": event["EventName"],
        "circuit_key": event_to_circuit_key(event["EventName"], year),
        "is_sprint_weekend": "sprint" in str(event.get("EventFormat", "")).lower(),
    }


def current_grid(features_df, year):
    """Use the verified new-season grid before its first completed race."""
    if not features_df["season"].eq(year).any():
        path = GRID_DIR / f"{year}.csv"
        if not path.exists():
            raise RuntimeError(f"Missing verified season-opening grid for {year}")
        grid = pd.read_csv(path)
        if grid.empty or not grid["driver"].is_unique or grid.isna().any().any():
            raise RuntimeError(f"Invalid season-opening grid for {year}")
        return grid
    latest = features_df.loc[features_df["season"].eq(year)]
    latest = latest.loc[latest["race_order"].eq(latest["race_order"].max())]
    return latest[["driver", "driver_full_name", "team"]].drop_duplicates("driver")


def forecast_identity(path):
    ids = pd.read_parquet(path)[["season", "round"]].drop_duplicates()
    if len(ids) != 1:
        raise RuntimeError(f"Invalid forecast identity: {path}")
    return tuple(int(x) for x in ids.iloc[0])


def archive_completed_forecast(features_df):
    """Archive the actual original parquet bytes, never a regenerated forecast."""
    live = PROCESSED_DIR / "next_race_predictions.parquet"
    if not live.exists():
        return
    year, rnd = forecast_identity(live)
    if not (features_df["season"].eq(year) & features_df["round"].eq(rnd)).any():
        return
    directory = PROCESSED_DIR / "forecasts"
    directory.mkdir(exist_ok=True)
    archive = directory / f"{year}_R{rnd:02d}.parquet"
    if archive.exists() and archive.read_bytes() != live.read_bytes():
        raise RuntimeError(f"Refusing to overwrite original archived forecast {archive}")
    shutil.copyfile(live, archive)
    latest = PROCESSED_DIR / "last_pre_race_predictions.parquet"
    if not latest.exists() or forecast_identity(latest) <= (year, rnd):
        shutil.copyfile(live, latest)
    live.unlink()
    print(f"Archived original pre-race forecast for {year} R{rnd}")


def build_snapshot_rows(
    grid: pd.DataFrame,
    archetype: str,
    era: str,
    season: int,
    circuit_key: str,
    is_sprint_weekend: bool,
    feature_state: dict,
) -> pd.DataFrame:
    driver_history = feature_state["driver_history"]
    debut_prior = feature_state["debut_prior"]
    team_history = feature_state["team_history"]
    circuit_history = feature_state["circuit_history"]
    circuit_global_prior = feature_state["circuit_global_prior"]

    wet_prob, sc_prob, _ = circuit_conditions_blend(
        circuit_history.get(circuit_key, []), circuit_global_prior
    )

    rows = []
    for _, r in grid.iterrows():
        d_key = (r["driver"], archetype)
        skill = driver_archetype_blend(
            driver_history.get(d_key, []), debut_prior, season
        )

        t_key = (r["team"], era)
        t_stats = team_form_blend(team_history.get(t_key, []))

        rows.append(
            {
                "driver": r["driver"],
                "driver_full_name": r["driver_full_name"],
                "team": r["team"],
                "archetype": archetype,
                "is_sprint_weekend": int(is_sprint_weekend),
                "driver_archetype_teammate_finish_delta": skill["finish_delta"],
                "driver_archetype_teammate_quali_delta": skill["quali_delta"],
                "driver_archetype_teammate_points_delta": skill["points_delta"],
                "driver_archetype_race_count": skill["n"],
                "team_form_avg_finish": t_stats["avg_finish"],
                "team_form_avg_points": t_stats["avg_points"],
                "team_form_avg_quali_gap": t_stats["avg_quali_gap"],
                "team_form_trend_slope": t_stats["trend_finish"],
                "team_form_quali_trend_slope": t_stats["trend_quali"],
                "team_form_avg_speed_trap_pct": t_stats["avg_speed_trap_pct"],
                "team_form_avg_best_lap_pct_off": t_stats["avg_best_lap_pct_off"],
                "team_form_speed_trap_trend": t_stats["trend_speed_trap"],
                "team_form_race_count": t_stats["n"],
                "circuit_wet_probability": wet_prob,
                "circuit_safety_car_probability": sc_prob,
            }
        )
    return pd.DataFrame(rows)


def main(as_of=None, schedule=None):
    features_df = pd.read_parquet(PROCESSED_DIR / "features.parquet")
    archive_completed_forecast(features_df)
    next_race = find_next_race(features_df, as_of, schedule)
    out_path = PROCESSED_DIR / "next_race_predictions.parquet"
    if next_race is None:
        print("No race forecast due in the current pre-race window")
        return
    if out_path.exists():
        if forecast_identity(out_path) == (next_race["season"], next_race["round"]):
            print("Original forecast already exists; retaining it unchanged")
            return
        raise RuntimeError("Previous forecast remains unscored; refusing to overwrite it")

    with open(PROCESSED_DIR / "feature_state.pkl", "rb") as f:
        feature_state = pickle.load(f)

    archetypes = pd.read_csv(ARCHETYPE_CSV)
    archetype_row = archetypes[archetypes["circuit_key"] == next_race["circuit_key"]]
    if archetype_row.empty:
        raise ValueError(f"No archetype mapping for circuit_key {next_race['circuit_key']!r}")
    archetype = archetype_row.iloc[0]["archetype"]
    era = era_for_season(next_race["season"])

    grid = current_grid(features_df, next_race["season"])
    snapshot = build_snapshot_rows(
        grid, archetype, era, next_race["season"], next_race["circuit_key"],
        next_race["is_sprint_weekend"], feature_state
    )

    snapshot["archetype"] = snapshot["archetype"].astype("category")

    for target in ["quali_pace", "finish_position", "points"]:
        with open(MODELS_DIR / f"{target}.pkl", "rb") as f:
            model = pickle.load(f)
        predictions = model.predict(snapshot[FEATURE_COLS])
        if target == "points":
            # points can't be negative; an unconstrained regressor can drift
            # slightly below zero for a clearly-backmarker prediction
            predictions = predictions.clip(min=0)
        snapshot[f"predicted_{target}"] = predictions

    # rank-derive a clean predicted finishing order from the raw regressor
    # output so two drivers can't literally tie for the same position
    snapshot["predicted_finish_position_rank"] = (
        snapshot["predicted_finish_position"].rank(method="first").astype(int)
    )
    snapshot["predicted_quali_rank"] = (
        snapshot["predicted_quali_pace"].rank(method="first").astype(int)
    )

    team_points = (
        snapshot.groupby("team")["predicted_points"].sum().rename("predicted_team_points")
    )
    snapshot = snapshot.join(team_points, on="team")

    snapshot["season"] = next_race["season"]
    snapshot["round"] = next_race["round"]
    snapshot["event_name"] = next_race["event_name"]
    snapshot["circuit_key"] = next_race["circuit_key"]

    tmp_path = out_path.with_suffix(".tmp.parquet")
    snapshot.to_parquet(tmp_path, index=False)
    tmp_path.replace(out_path)
    print(f"Next race: {next_race['event_name']} ({archetype})")
    print(
        snapshot[
            ["driver", "team", "predicted_quali_rank", "predicted_finish_position_rank", "predicted_points"]
        ]
        .sort_values("predicted_finish_position_rank")
        .to_string(index=False)
    )
    print(f"Wrote {out_path}")


if __name__ == "__main__":
    main()
