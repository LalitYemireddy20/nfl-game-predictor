"""
Step 1: Download raw data from nflverse (free, public NFL data).

- games.csv: one row per game (teams, scores, rest days, starting QBs, Vegas lines)
- play_by_play_<year>.parquet: one row per play (EPA, success, passer, turnovers...)

Files are cached in data/raw/ so we only download once.
(Parquet is a compressed table format. It's smaller and faster to read than CSV.)
"""
from pathlib import Path
import urllib.request

import pandas as pd

# ---------------------------------------------------------------- settings
# Folder where downloads are saved: <project folder>/data/raw
# __file__ is this file, so .parent.parent goes up from src/ to the project folder
RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

# Where the data comes from. {year} gets replaced with a season, such as 2024
GAMES_URL = "https://raw.githubusercontent.com/nflverse/nfldata/master/data/games.csv"
PBP_URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{year}.parquet"

# Play-by-play files have hundreds of columns, so only read the ones we use.
#   posteam / defteam = team with the ball / team on defense
#   epa               = expected points added: how much the play helped the offense
#   success           = 1 if the play had positive EPA, else 0
#   qb_dropback       = 1 if the QB dropped back to pass (includes sacks and scrambles)
PBP_COLS = [
    "game_id", "season", "week", "season_type", "posteam", "defteam",
    "play_type", "epa", "success", "qb_dropback", "rush",
    "interception", "fumble_lost", "passer_player_id", "passer_player_name",
]

# Some teams moved cities and changed abbreviations (Raiders: OAK -> LV).
# Use one name for all seasons so a team's history isn't split in two.
TEAM_FIXES = {"OAK": "LV", "SD": "LAC", "STL": "LA"}


# ---------------------------------------------------------------- helpers
# The leading underscore means "only meant to be used inside this file"
def _download(url: str, dest: Path, refresh: bool = False) -> Path:
    """Save the file at url to dest. Skips the download if we already have it."""
    # refresh=True downloads again even if the file exists
    if refresh or not dest.exists():
        dest.parent.mkdir(parents=True, exist_ok=True)  # create data/raw/ if needed
        print(f"Downloading {url}")
        urllib.request.urlretrieve(url, dest)
    return dest


# ---------------------------------------------------------------- schedule and scores
def load_games(refresh: bool = True) -> pd.DataFrame:
    """Schedule + results. Refreshed by default so new weekly scores show up."""
    path = _download(GAMES_URL, RAW_DIR / "games.csv", refresh=refresh)
    games = pd.read_csv(path)

    # Turn text dates into real dates so games can be sorted and compared by time
    games["gameday"] = pd.to_datetime(games["gameday"])

    # Apply the one-name-per-team rule
    for col in ["home_team", "away_team"]:
        games[col] = games[col].replace(TEAM_FIXES)
    return games


# ---------------------------------------------------------------- play-by-play
def cached_parquet(url_template: str, year: int, refresh: bool, columns=None) -> pd.DataFrame:
    """Download one season's parquet file (if needed) and read the given columns."""
    url = url_template.format(year=year)      # put the season into the URL
    dest = RAW_DIR / url.rsplit("/", 1)[-1]   # file name = everything after the last "/"
    _download(url, dest, refresh=refresh)
    return pd.read_parquet(dest, columns=columns)


def load_pbp(seasons, current_season: int | None = None) -> pd.DataFrame:
    """Play-by-play for the given seasons. The in-progress season is re-downloaded."""
    # Load one table per season. "year == current_season" is True only for the
    # season being played now, so finished seasons are downloaded just once.
    frames = [cached_parquet(PBP_URL, year, year == current_season, PBP_COLS) for year in seasons]

    # Stack all the seasons into one big table
    pbp = pd.concat(frames, ignore_index=True)

    for col in ["posteam", "defteam"]:
        pbp[col] = pbp[col].replace(TEAM_FIXES)
    return pbp