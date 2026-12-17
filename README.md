# NFL Game Outcome Predictor

Predicts the winner of NFL games from historical team performance, quarterback play and roster availability, using play-by-play, snap count, roster and injury data from [nflverse](https://github.com/nflverse) and models built with pandas and scikit-learn.

**Status:** working end-to-end pipeline (data → features → models → weekly predictions). Ideas for what's next are listed at the bottom.

## Results

Trained on the 2016–2023 seasons, tested on 2024–2025 (games the model never saw), and checked on the 207 decided 2026 games played as of December 15, 2026.

| Model | Accuracy (2024–25) | Log loss | Brier | Accuracy (2026 to date) |
|---|---|---|---|---|
| Always pick home team | 54.1% | 0.690 | 0.248 | 52.7% |
| Logistic Regression, no roster data | 64.7% | 0.619 | 0.215 | 65.2% |
| **Logistic Regression** | **65.2%** | **0.618** | **0.215** | 64.7% |
| Random Forest | 64.7% | 0.624 | 0.217 | 64.3% |
| Gradient Boosting | 63.8% | 0.629 | 0.219 | 67.1% |
| *Vegas spread (benchmark)* | *68.2%* | *0.603* | *0.208* | *67.6%* |

- Adding roster availability made little difference: test accuracy went from 64.7% to 65.2% (about 3 games out of 569), and it did not help on 2026 games.
- The model beats the home-team baseline by about 11 points of accuracy on the test seasons and is well calibrated: when it says 70%, the home team wins about 70% of the time (`results/calibration.png`).
- It still trails the Vegas line, which is expected. Sportsbooks use injury news, weather, and market information that this model doesn't have.
- Logistic regression is the selected model because it has the best log loss (probability quality), not just accuracy, and it's the easiest to interpret.

![Feature importance](results/feature_importance.png)

## How it works

```
nflverse play-by-play ─► team-game stats ─► pre-game ratings ─► home − away features ─► model ─► win probability
```

1. **Data (`src/data.py`)**: downloads the schedule/results file plus play-by-play, snap counts, weekly rosters and injury reports for each season (2015–2026), caching them in `data/raw/`.
2. **Features (`src/features.py`)**
   - **Team efficiency per game:** offensive and defensive EPA per play (overall, passing, rushing), success rate, giveaways and takeaways.
   - **Recent form:** an exponentially weighted average of each team's *previous* games (span of 8), so recent games count more. It carries over between seasons.
   - **Quarterback rating:** the starting QB's EPA per dropback over his last 10 games, shrunk toward slightly below average when he has few dropbacks. This follows the QB, not the team, so a backup starting or a QB changing teams is handled correctly.
   - **Roster availability (`src/roster.py`):** how much of each team's regular lineup is missing. "Core players" are non-QB players who averaged at least 50% of snaps over the team's last 4 games (from snap counts). A core player counts as missing if he's on injured reserve or another reserve list that week (weekly rosters) or listed Out/Doubtful on the official injury report. Each missing player is weighted by his snap share, so losing an every-down starter counts more than losing a rotational player. Offense and defense are tracked separately.
   - **Game context:** rest-day difference and whether it's a division game.
   - Every feature is the **home team minus the away team**, so the model learns from matchups.
3. **Models (`src/train.py`)**: logistic regression, random forest, and gradient boosting, evaluated on accuracy, log loss and Brier score against two baselines (always pick home, and the Vegas spread).
4. **Predictions (`src/predict.py`)**: win probabilities for the next week's games.

### Avoiding data leakage
- Features for a game use **only games played before it** (`shift(1)` on rolling stats, and `merge_asof` with no exact matches for QB ratings).
- Train and test sets are split **by season**, not randomly, so the model is always evaluated on the future.

## Run it

```bash
pip install -r requirements.txt
python -m src.train      # downloads data (~250 MB first time), trains, writes results/
python -m src.predict    # predictions for the next week of games
```

Injury reports are released Wednesday to Friday, so for the most accurate picks, re-run both commands on Friday or Saturday. Before then, only players on injured reserve are counted as missing.

Example output (2026 Week 15):

```
   gameday away_team home_team pick confidence  spread_line
Sun Dec 20       MIA        GB   GB        89%         13.5
Thu Dec 17        SF       LAC   SF        87%        -10.5
Mon Dec 21        NE        KC   KC        78%         10.5
...
```

## Project structure

```
src/
  data.py       download + cache nflverse data
  features.py   team ratings, QB ratings, game-level features
  roster.py     roster availability (missing starters) from snap counts, rosters, injuries
  train.py      train/evaluate models, save best model and charts
  predict.py    predict upcoming games
results/        metrics.csv, charts, weekly predictions
```

## Limitations and next steps
- Pass offense EPA and QB rating overlap heavily (they measure similar things), which makes individual coefficients harder to interpret. Next step: drop or combine correlated features and compare.
- Roster availability treats all positions equally by snap share. Weighting by position value (e.g. left tackle vs. a slot corner) could help.
- Game-day inactives aren't used, since they're announced only 90 minutes before kickoff.
- The final model was chosen by comparing log loss on the 2024–25 test seasons, so that score may be slightly optimistic. The 2026 results are a cleaner check. Next step: choose the model on a separate validation season.
- No weather data yet.
- Ratings carry fully across seasons. Regressing them toward average in the offseason should help early-season predictions.
- Tune the EWM span and QB window with time-series cross-validation.
- Predict point margin (regression) as well as the winner.

Data: [nflverse](https://github.com/nflverse) (CC-BY 4.0).