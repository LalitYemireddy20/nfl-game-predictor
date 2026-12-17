"""
Step 4: Predict upcoming games with the saved model.

Run from the repo root (after `python -m src.train`):
    python -m src.predict            # next unplayed week
    python -m src.predict --week 8   # a specific week of the current season
"""
import argparse
from pathlib import Path

import joblib
import pandas as pd

# Project folder (one level up from src/)
ROOT = Path(__file__).resolve().parent.parent


def main():
    # Lets you add "--week 8" when running the script. Without it, use the next week.
    parser = argparse.ArgumentParser()
    parser.add_argument("--week", type=int, default=None)
    args = parser.parse_args()

    # Load the model and the game features that train.py saved
    bundle = joblib.load(ROOT / "models" / "model.joblib")
    df = pd.read_csv(ROOT / "data" / "processed" / "game_features.csv", parse_dates=["gameday"])
    # Find games in the latest season that have not been played yet
    season = df["season"].max()
    today = pd.Timestamp.today().normalize()
    upcoming = df[(df["season"] == season) & df["home_win"].isna() & (df["gameday"] >= today)]
    # Use the week you asked for, or the earliest one still to be played
    week = args.week or int(upcoming["week"].min())
    games = df[(df["season"] == season) & (df["week"] == week)].dropna(subset=bundle["features"]).copy()

    # predict_proba gives two chances per game: [home loses, home wins]. Keep the second.
    games["home_win_prob"] = bundle["model"].predict_proba(games[bundle["features"]])[:, 1]
    # Pick the home team if its chance is 50% or higher, otherwise the away team
    games["pick"] = games.apply(lambda r: r.home_team if r.home_win_prob >= 0.5 else r.away_team, axis=1)
    # Chance that the PICKED team wins, so a 30% home chance becomes 70% for the away team
    games["confidence"] = (games["home_win_prob"] - 0.5).abs() + 0.5

    # Show the most confident picks first, then save them to results/
    out = games[["gameday", "away_team", "home_team", "pick", "confidence", "spread_line"]]
    out = out.sort_values("confidence", ascending=False)
    print(f"{season} Week {week} predictions ({bundle['name']})\n")
    print(out.to_string(index=False, formatters={"confidence": "{:.0%}".format,
                                                 "gameday": lambda d: d.strftime("%a %b %d")}))
    out.to_csv(ROOT / "results" / f"predictions_{season}_week{week}.csv", index=False)

    # Injury reports come out Wed-Fri; until then only injured-reserve players count as missing
    inj_file = ROOT / "data" / "raw" / f"injuries_{season}.parquet"
    if inj_file.exists() and week not in set(pd.read_parquet(inj_file, columns=["week"])["week"]):
        print(f"\nNote: the Week {week} injury report isn't out yet, so only players on injured reserve "
              "are counted as missing. Re-run `python -m src.train` and this script on Friday/Saturday "
              "for predictions that include the final injury report.")


if __name__ == "__main__":
    main()