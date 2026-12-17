"""
Roster availability: how much of each team's regular lineup is missing?

Three nflverse datasets, all known BEFORE kickoff:
  - snap_counts:    share of snaps each player played in each game -> who the starters are
  - weekly_rosters: each player's status that week (RES = injured reserve, PUP, suspended...)
  - injuries:       the official injury report (Out / Doubtful), released before the game

For every team-game:
  1. "Core players" = non-QB players who averaged >= 50% of offensive (or defensive)
     snaps over the team's previous 4 games. Their average snap share is their weight,
     so losing an every-down player counts more than losing a rotational one.
  2. A core player is "unavailable" if he is on a reserve list that week or is listed
     Out/Doubtful on that week's injury report.
  3. off_missing / def_missing = summed weight of unavailable core players
     (roughly "starter-equivalents" missing).

QBs are excluded because the QB rating feature already tracks who is starting.
"""
import re

import numpy as np
import pandas as pd

from src.data import TEAM_FIXES, cached_parquet

# ---------------------------------------------------------------- settings
# One file per season. {year} gets replaced with the season, such as 2024
SNAP_URL = "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{year}.parquet"
ROSTER_URL = "https://github.com/nflverse/nflverse-data/releases/download/weekly_rosters/roster_weekly_{year}.parquet"
INJURY_URL = "https://github.com/nflverse/nflverse-data/releases/download/injuries/injuries_{year}.parquet"

# A "core player" averaged at least half the snaps over the last 4 games
LOOKBACK_GAMES = 4
CORE_SNAP_SHARE = 0.5
# Roster codes for players who cannot play: RES = injured reserve,
# PUP = physically unable to perform, SUS = suspended, and similar lists
RESERVE_STATUSES = {"RES", "PUP", "SUS", "EXE", "RSN", "RSR", "NWT"}  # not INA: that's set on game day
# "Questionable" is left out because those players often end up playing
INJURY_STATUSES = {"Out", "Doubtful"}


def norm_name(name: pd.Series) -> pd.Series:
    """Datasets use different player IDs, so match on cleaned-up names within a team."""
    # Lowercase, then drop punctuation, so "A.J. Brown" and "AJ Brown" match
    s = name.fillna("").str.lower().str.replace(r"[^a-z ]", "", regex=True)
    # Drop suffixes such as Jr. or III, since not every dataset includes them
    s = s.str.replace(r"\b(jr|sr|ii|iii|iv|v)\b", "", regex=True)
    return s.str.replace(r"\s+", " ", regex=True).str.strip()


# Use one abbreviation per team, same as in data.py (OAK -> LV)
def _fix_teams(df, cols=("team",)):
    for c in cols:
        df[c] = df[c].replace(TEAM_FIXES)
    return df


def load_roster_data(seasons, current_season):
    # Load the three datasets season by season, then stack each into one table
    snaps, rosters, injuries = [], [], []
    for year in seasons:
        # Only re-download the season being played now
        fresh = year == current_season
        snaps.append(cached_parquet(SNAP_URL, year, fresh,
                     ["game_id", "team", "player", "position", "offense_pct", "defense_pct"]))
        rosters.append(cached_parquet(ROSTER_URL, year, fresh, ["season", "week", "team", "full_name", "status"]))
        try:
            injuries.append(cached_parquet(INJURY_URL, year, fresh,
                            ["season", "week", "team", "full_name", "report_status"]))
        except Exception:
            pass  # current season's file may not exist yet in the preseason
    snaps = _fix_teams(pd.concat(snaps, ignore_index=True))
    rosters = _fix_teams(pd.concat(rosters, ignore_index=True))
    injuries = _fix_teams(pd.concat(injuries, ignore_index=True))
    # Add a cleaned-up name to each table so players can be matched across them
    snaps["name"] = norm_name(snaps["player"])
    rosters["name"] = norm_name(rosters["full_name"])
    injuries["name"] = norm_name(injuries["full_name"])
    return snaps, rosters, injuries


def unavailable_players(rosters, injuries) -> set:
    """Set of (season, week, team, name) for players who can't play that week."""
    # Two ways to be unavailable: on a reserve list, or Out/Doubtful on the injury report
    res = rosters[rosters["status"].isin(RESERVE_STATUSES)]
    inj = injuries[injuries["report_status"].isin(INJURY_STATUSES)]
    keys = pd.concat([res[["season", "week", "team", "name"]], inj[["season", "week", "team", "name"]]])
    keys["week"] = keys["week"].astype(int)
    # A set makes "is this player out this week?" a very fast check
    return set(map(tuple, keys.drop_duplicates().itertuples(index=False)))


def roster_features(team_games: pd.DataFrame, snaps, rosters, injuries) -> pd.DataFrame:
    """
    team_games: one row per (game_id, team) with season, week, gameday.
    Returns game_id, team, off_missing, def_missing.
    """
    out_set = unavailable_players(rosters, injuries)
    snaps = snaps[snaps["position"] != "QB"]
    # Look up any team's snap counts for a game instantly: by_game[(game_id, team)]
    by_game = {gid: g for gid, g in snaps.groupby(["game_id", "team"])}

    rows = []
    # Go through each team's games from oldest to newest
    for team, tg in team_games.sort_values("gameday").groupby("team"):
        played = []  # this team's previous game_ids that have snap data
        for r in tg.itertuples(index=False):
            off_missing = def_missing = 0.0
            # Only games already played, so nothing from the current game leaks in
            recent = played[-LOOKBACK_GAMES:]
            if recent:
                hist = pd.concat([by_game[(gid, team)] for gid in recent])
                # missing game = 0% snaps, so divide by number of games, not mean()
                avg = hist.groupby("name")[["offense_pct", "defense_pct"]].sum() / len(recent)
                for side, col in [("off", "offense_pct"), ("def", "defense_pct")]:
                    # Regular starters on this side of the ball, then the ones who are out this week
                    core = avg[avg[col] >= CORE_SNAP_SHARE][col]
                    missing = [w for name, w in core.items() if (r.season, r.week, team, name) in out_set]
                    if side == "off":
                        off_missing = float(np.sum(missing))
                    else:
                        def_missing = float(np.sum(missing))
            rows.append((r.game_id, team, off_missing, def_missing))
            # Add this game to the history AFTER using it, so it only affects later games
            if (r.game_id, team) in by_game:
                played.append(r.game_id)
    return pd.DataFrame(rows, columns=["game_id", "team", "off_missing", "def_missing"])