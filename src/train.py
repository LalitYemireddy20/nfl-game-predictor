"""
Step 3: Train and evaluate models.

Split by SEASON (time), never randomly - a random split would let the model
"see the future" and inflate accuracy.

    train: 2016-2023 seasons
    test:  2024-2025 seasons (never touched during training)
    live:  2026 season games played so far

Run from the repo root:  python -m src.train
"""
from pathlib import Path

import joblib
import matplotlib
# Save charts straight to files instead of opening a window
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import norm
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.data import load_games, load_pbp
from src.features import BASE_FEATURES, FEATURES, build_game_features
from src.roster import load_roster_data

# ---------------------------------------------------------------- settings
ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
MODELS = ROOT / "models"
FIRST_SEASON, CURRENT_SEASON = 2015, 2026  # 2015 is only a warm-up for ratings
# range() stops before the last number, so this is 2016 through 2023
TRAIN = range(2016, 2024)
TEST = [2024, 2025]

# Chart colors
BLUE, TEXT, MUTED = "#2a78d6", "#0b0b0b", "#52514e"


# ---------------------------------------------------------------- models
def get_models():
    return {
        # Simple and easy to explain. StandardScaler puts every feature on the same scale first.
        # C=0.1 keeps the weights small, which helps avoid overfitting.
        "Logistic Regression": make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=1000)),
        # Averages 500 decision trees, each trained on a random sample of the games
        "Random Forest": RandomForestClassifier(n_estimators=500, min_samples_leaf=25, random_state=42, n_jobs=-1),
        # Builds small trees one after another, each fixing mistakes left by the ones before it
        "Gradient Boosting": HistGradientBoostingClassifier(max_depth=3, learning_rate=0.03, max_iter=300,
                                                            min_samples_leaf=40, random_state=42),
    }


# ---------------------------------------------------------------- scoring
# accuracy = share of winners picked correctly (higher is better)
# log_loss = how good the probabilities are; confident wrong picks cost most (lower is better)
# brier    = average squared error of the probabilities (lower is better)
def score(name, y, p):
    return {"model": name, "games": len(y), "accuracy": accuracy_score(y, p > 0.5),
            "log_loss": log_loss(y, np.clip(p, 1e-6, 1 - 1e-6)), "brier": brier_score_loss(y, p)}


def vegas_prob(df):
    """Benchmark: turn the betting spread into a win probability (std dev ~13.5 pts)."""
    return norm.cdf(df["spread_line"] / 13.5)


# ---------------------------------------------------------------- charts
def plot_coefficients(model, path):
    # Bigger bar = more influence. Right of zero helps the home team, left hurts it.
    coefs = pd.Series(model[-1].coef_[0], index=FEATURES).sort_values()
    labels = [c.replace("diff_", "").replace("_", " ") for c in coefs.index]
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.barh(labels, coefs.values, color=BLUE, height=0.6)
    ax.axvline(0, color=MUTED, lw=1)
    ax.set_title("What drives the prediction (logistic regression, standardized)", color=TEXT, loc="left")
    ax.set_xlabel("Coefficient (home minus away; + favors home team)", color=MUTED)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


def plot_calibration(y, p, path):
    # Sort games into 8 groups by predicted chance, then compare each with what happened.
    # On a perfect model, the dots sit on the dashed line.
    frac, mean_pred = calibration_curve(y, p, n_bins=8, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], ls="--", color=MUTED, lw=1, label="Perfect calibration")
    ax.plot(mean_pred, frac, marker="o", ms=8, lw=2, color=BLUE, label="Model (2024-25 test)")
    ax.set_xlabel("Predicted home win probability", color=MUTED)
    ax.set_ylabel("Actual home win rate", color=MUTED)
    ax.set_title("Calibration on held-out seasons", color=TEXT, loc="left")
    ax.legend(frameon=False); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)


# ---------------------------------------------------------------- run everything
def main():
    RESULTS.mkdir(exist_ok=True); MODELS.mkdir(exist_ok=True)
    # 1. Load all the data and build one row of features per game
    games = load_games()
    seasons = range(FIRST_SEASON, CURRENT_SEASON + 1)
    pbp = load_pbp(seasons, current_season=CURRENT_SEASON)
    roster_data = load_roster_data(seasons, current_season=CURRENT_SEASON)
    df = build_game_features(games, pbp, roster_data)
    (ROOT / "data" / "processed").mkdir(parents=True, exist_ok=True)
    df.to_csv(ROOT / "data" / "processed" / "game_features.csv", index=False)

    # 2. Keep finished games only (ties have no winner), then split them by season
    played = df[df["home_win"].notna()].dropna(subset=FEATURES)
    train = played[played["season"].isin(TRAIN)]
    test = played[played["season"].isin(TEST)]
    live = played[played["season"] == CURRENT_SEASON]
    print(f"Train games: {len(train)} | Test games: {len(test)} | 2026 games so far: {len(live)}")

    # 3. Score two simple benchmarks: always picking the home team, and the Vegas favorite
    rows, fitted = [], {}
    for split_name, split in [("test 2024-25", test), ("live 2026", live)]:
        rows.append({"split": split_name, **score("Always pick home team", split["home_win"],
                                                  np.full(len(split), train["home_win"].mean()))})
        rows.append({"split": split_name, **score("Vegas spread (benchmark)", split["home_win"],
                                                  vegas_prob(split))})
    # Same logistic regression WITHOUT roster features, to measure what they add
    no_roster = get_models()["Logistic Regression"].fit(train[BASE_FEATURES], train["home_win"])
    for split_name, split in [("test 2024-25", test), ("live 2026", live)]:
        rows.append({"split": split_name, **score("Logistic Regression (no roster data)", split["home_win"],
                                                  no_roster.predict_proba(split[BASE_FEATURES])[:, 1])})

    # 4. Train each model on the training seasons and score it on games it has not seen
    for name, model in get_models().items():
        model.fit(train[FEATURES], train["home_win"])
        fitted[name] = model
        for split_name, split in [("test 2024-25", test), ("live 2026", live)]:
            rows.append({"split": split_name, **score(name, split["home_win"],
                                                      model.predict_proba(split[FEATURES])[:, 1])})

    metrics = pd.DataFrame(rows).round(3)
    metrics.to_csv(RESULTS / "metrics.csv", index=False)
    print(metrics.to_string(index=False))

    # Pick the model with the best (lowest) log loss on the test seasons
    test_models = metrics[(metrics["split"] == "test 2024-25") & metrics["model"].isin(fitted)]
    best = test_models.sort_values("log_loss").iloc[0]["model"]
    print(f"\nBest model on test seasons: {best}")

    # Refit the chosen model on train + test for predicting upcoming games
    final = get_models()[best].fit(pd.concat([train, test])[FEATURES], pd.concat([train, test])["home_win"])
    # Save the model so predict.py can use it without training again
    joblib.dump({"model": final, "name": best, "features": FEATURES}, MODELS / "model.joblib")

    # Save the charts
    plot_coefficients(fitted["Logistic Regression"], RESULTS / "feature_importance.png")
    plot_calibration(test["home_win"], fitted[best].predict_proba(test[FEATURES])[:, 1],
                     RESULTS / "calibration.png")


if __name__ == "__main__":
    main()