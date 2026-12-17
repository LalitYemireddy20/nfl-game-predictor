"""
Step 2: Feature engineering.

Turn play-by-play into per-team and per-QB ratings that are known BEFORE
each game, then combine them into one row per game (home vs. away).

Key rule (no data leakage): a game's features may only use games played
strictly before it. Everything below is shifted / looked up "as of" the
game date for that reason.
"""
import numpy as np
import pandas as pd

# ---------------------------------------------------------------- settings
EWM_SPAN = 8          # recent games matter more; span ~ half a season
QB_WINDOW = 10        # QB rating uses his last 10 games
QB_PRIOR_EPA = -0.05  # unknown/new QBs start a bit below league average
QB_PRIOR_DROPBACKS = 100  # how strongly to shrink small samples toward the prior

# Stats we track for every team. off_ = when they have the ball, def_ = when they defend.
# epa = expected points added per play. High is good on offense, low is good on defense.
TEAM_STATS = [
    "off_epa", "off_pass_epa", "off_rush_epa", "off_success", "giveaways",
    "def_epa", "def_pass_epa", "def_rush_epa", "def_success", "takeaways",
]


# ---------------------------------------------------------------- team stats
def team_game_stats(pbp: pd.DataFrame) -> pd.DataFrame:
    """One row per (game, team) with offensive and defensive efficiency."""
    # Keep only real pass and run plays (no punts, kicks, penalties or timeouts)
    plays = pbp[pbp["play_type"].isin(["pass", "run"]) & pbp["epa"].notna()].copy()
    # Label each play as a pass attempt (dropback) or a planned run
    plays["is_dropback"] = plays["qb_dropback"] == 1
    plays["is_designed_rush"] = (plays["rush"] == 1) & ~plays["is_dropback"]
    plays["turnover"] = plays["interception"].fillna(0) + plays["fumble_lost"].fillna(0)

    # Grouping by the team with the ball gives offense stats. Grouping the same plays
    # by the defending team gives defense stats, so one function handles both.
    def summarize(side: str, team_col: str) -> pd.DataFrame:
        g = plays.groupby(["game_id", team_col])
        out = pd.DataFrame({
            f"{side}_epa": g["epa"].mean(),
            f"{side}_success": g["success"].mean(),
            f"{side}_pass_epa": plays[plays.is_dropback].groupby(["game_id", team_col])["epa"].mean(),
            f"{side}_rush_epa": plays[plays.is_designed_rush].groupby(["game_id", team_col])["epa"].mean(),
            # The same turnover is a giveaway for the offense and a takeaway for the defense
            ("giveaways" if side == "off" else "takeaways"): g["turnover"].sum(),
        })
        return out.rename_axis(["game_id", "team"]).reset_index()

    offense = summarize("off", "posteam")
    defense = summarize("def", "defteam")
    return offense.merge(defense, on=["game_id", "team"], how="outer")


def team_long_format(games: pd.DataFrame) -> pd.DataFrame:
    """Every game appears twice: once from each team's point of view."""
    cols = ["game_id", "season", "week", "gameday"]
    # Rename the home/away columns to the same names so the two halves can be stacked
    home = games[cols + ["home_team", "home_qb_id", "home_rest"]].rename(
        columns={"home_team": "team", "home_qb_id": "qb_id", "home_rest": "rest"})
    away = games[cols + ["away_team", "away_qb_id", "away_rest"]].rename(
        columns={"away_team": "team", "away_qb_id": "qb_id", "away_rest": "rest"})
    return pd.concat([home, away], ignore_index=True)


def add_pregame_team_ratings(long: pd.DataFrame, stats: pd.DataFrame) -> pd.DataFrame:
    """Exponentially weighted average of each team's PREVIOUS games."""
    df = long.merge(stats, on=["game_id", "team"], how="left")
    # Oldest to newest within each team, so "previous game" really is the one before
    df = df.sort_values(["team", "gameday"]).reset_index(drop=True)
    for col in TEAM_STATS:
        # shift(1) => only games before this one; ewm carries form across seasons
        df[f"pre_{col}"] = df.groupby("team")[col].transform(
            lambda s: s.shift(1).ewm(span=EWM_SPAN, min_periods=1).mean())
    return df


# ---------------------------------------------------------------- QB ratings
def qb_game_stats(pbp: pd.DataFrame, games: pd.DataFrame) -> pd.DataFrame:
    """Per QB per game: dropbacks and total EPA on those dropbacks."""
    # Only dropbacks where we know who the passer was
    db = pbp[(pbp["qb_dropback"] == 1) & pbp["epa"].notna() & pbp["passer_player_id"].notna()]
    qb = (db.groupby(["game_id", "posteam", "passer_player_id"])
            .agg(dropbacks=("epa", "size"), epa_sum=("epa", "sum"))
            .reset_index()
            .rename(columns={"posteam": "team", "passer_player_id": "qb_id"}))
    return qb.merge(games[["game_id", "gameday"]], on="game_id")


def qb_rating_table(qb_games: pd.DataFrame) -> pd.DataFrame:
    """
    Rating of each QB *after* each of his games: EPA per dropback over his
    last QB_WINDOW games, shrunk toward QB_PRIOR_EPA when the sample is small.
    """
    q = qb_games.sort_values(["qb_id", "gameday"]).copy()
    grp = q.groupby("qb_id")
    # Totals over his last QB_WINDOW games (fewer if he has not played that many)
    roll_epa = grp["epa_sum"].transform(lambda s: s.rolling(QB_WINDOW, min_periods=1).sum())
    roll_db = grp["dropbacks"].transform(lambda s: s.rolling(QB_WINDOW, min_periods=1).sum())
    # Act as if every QB also had 100 slightly below average dropbacks. That barely moves
    # a veteran, but stops a backup with 12 lucky throws from looking like a superstar.
    q["qb_rating"] = (roll_epa + QB_PRIOR_EPA * QB_PRIOR_DROPBACKS) / (roll_db + QB_PRIOR_DROPBACKS)
    return q[["qb_id", "gameday", "qb_rating"]]


def add_pregame_qb_rating(df: pd.DataFrame, qb_games: pd.DataFrame) -> pd.DataFrame:
    """
    Look up the starting QB's rating as of his most recent game BEFORE this one
    (merge_asof with allow_exact_matches=False). If the schedule doesn't list a
    starter, fall back to the team's most recent primary passer.
    """
    # Primary passer = whoever had the most dropbacks for the team in that game
    primary = (qb_games.sort_values("dropbacks")
                       .drop_duplicates(["game_id", "team"], keep="last")
                       [["game_id", "team", "qb_id"]]
                       .rename(columns={"qb_id": "primary_qb"}))
    df = df.merge(primary, on=["game_id", "team"], how="left")
    df = df.sort_values(["team", "gameday"])
    # Backup plan when no starter is listed: the QB from the team's previous game
    df["last_qb"] = df.groupby("team")["primary_qb"].transform(lambda s: s.shift(1).ffill())
    df["qb_id"] = df["qb_id"].fillna(df["last_qb"])

    # merge_asof finds the latest rating dated BEFORE each game. allow_exact_matches=False
    # blocks same-day ratings, which would already include the game we want to predict.
    ratings = qb_rating_table(qb_games).sort_values("gameday")
    df = df.sort_values("gameday")
    known = df[df["qb_id"].notna()]
    known = pd.merge_asof(known, ratings.rename(columns={"gameday": "rating_date"}),
                          left_on="gameday", right_on="rating_date", by="qb_id",
                          direction="backward", allow_exact_matches=False)
    df = pd.concat([known, df[df["qb_id"].isna()]], ignore_index=True)
    df["pre_qb_rating"] = df["qb_rating"].fillna(QB_PRIOR_EPA)  # no history => prior
    return df.drop(columns=["primary_qb", "last_qb", "qb_rating", "rating_date"])


# ---------------------------------------------------------------- game rows
# The columns the model learns from. diff_ means home team minus away team.
BASE_FEATURES = [f"diff_{c}" for c in TEAM_STATS] + ["diff_qb_rating", "rest_diff", "div_game"]
ROSTER_FEATURES = ["diff_off_missing", "diff_def_missing"]
FEATURES = BASE_FEATURES + ROSTER_FEATURES


def build_game_features(games: pd.DataFrame, pbp: pd.DataFrame, roster_data=None) -> pd.DataFrame:
    """One row per game: home-minus-away differences + target (home_win)."""
    games = games[games["season"] >= pbp["season"].min()].copy()
    # 1. Rate every team and QB going into each game
    stats = team_game_stats(pbp)
    long = team_long_format(games)
    team_df = add_pregame_team_ratings(long, stats)
    team_df = add_pregame_qb_rating(team_df, qb_game_stats(pbp, games))

    # 2. Optional: add how many regular starters each team is missing
    if roster_data is not None:
        from src.roster import roster_features
        avail = roster_features(long, *roster_data)
        team_df = team_df.merge(avail.rename(columns={"off_missing": "pre_off_missing",
                                                      "def_missing": "pre_def_missing"}),
                                on=["game_id", "team"], how="left")

    # 3. Go back to one row per game, with the home and away ratings side by side
    pre_cols = [c for c in team_df.columns if c.startswith("pre_")]
    side = team_df[["game_id", "team"] + pre_cols]
    home = side.rename(columns={"team": "home_team", **{c: f"home_{c}" for c in pre_cols}})
    away = side.rename(columns={"team": "away_team", **{c: f"away_{c}" for c in pre_cols}})
    out = games.merge(home, on=["game_id", "home_team"]).merge(away, on=["game_id", "away_team"])

    # 4. Subtract away from home. A positive diff_off_epa means the home offense is better.
    extra = ["off_missing", "def_missing"] if roster_data is not None else []
    for col in TEAM_STATS + ["qb_rating"] + extra:
        out[f"diff_{col}"] = out[f"home_pre_{col}"] - out[f"away_pre_{col}"]
    # Extra days of rest for the home team, capped at a week either way
    out["rest_diff"] = (out["home_rest"] - out["away_rest"]).clip(-7, 7)
    out["div_game"] = out["div_game"].fillna(0)

    # Target: did the home team win? (ties are dropped later)
    # result = home score minus away score
    out["home_win"] = np.where(out["result"] > 0, 1, np.where(out["result"] < 0, 0, np.nan))
    out.loc[out["result"].isna(), "home_win"] = np.nan  # future games
    return out.sort_values(["gameday", "game_id"]).reset_index(drop=True)