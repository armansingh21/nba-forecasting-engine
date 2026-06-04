import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, brier_score_loss
from sklearn.preprocessing import StandardScaler
import pickle
from models import engine
from features import load_games, compute_rolling_stats, build_feature_matrix

FEATURE_COLS = [
    "home_roll_win_rate",
    "away_roll_win_rate",
    "home_roll_pts_scored",
    "away_roll_pts_scored",
    "home_roll_pts_allowed",
    "away_roll_pts_allowed",
    "home_specific_win_rate",   # home team's win rate specifically at home
    "away_specific_win_rate",   # away team's win rate specifically on the road
    "pts_diff",
    "win_rate_diff",
    "home_court_edge",          # difference between home win rate and away win rate
]

def prepare_features(features):
    df = features.copy()
    df["pts_diff"] = df["home_roll_pts_scored"] - df["away_roll_pts_scored"]
    df["win_rate_diff"] = df["home_roll_win_rate"] - df["away_roll_win_rate"]
    df["home_court_edge"] = df["home_specific_win_rate"] - df["away_specific_win_rate"]  # key new feature
    X = df[FEATURE_COLS]
    y = df["home_win"].astype(int)
    return X, y

def train():
    df = load_games()
    team_log = compute_rolling_stats(df)
    features = build_feature_matrix(df, team_log)
    X, y = prepare_features(features)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, shuffle=False)

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    lr = LogisticRegression()
    lr.fit(X_train_scaled, y_train)
    lr_probs = lr.predict_proba(X_test_scaled)[:, 1]
    lr_preds = lr.predict(X_test_scaled)

    print("=== Logistic Regression ===")
    print(f"  Accuracy:    {accuracy_score(y_test, lr_preds):.3f}")
    print(f"  Brier Score: {brier_score_loss(y_test, lr_probs):.3f}")

    gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, learning_rate=0.05)
    gb.fit(X_train_scaled, y_train)
    gb_probs = gb.predict_proba(X_test_scaled)[:, 1]
    gb_preds = gb.predict(X_test_scaled)

    print("\n=== Gradient Boosting ===")
    print(f"  Accuracy:    {accuracy_score(y_test, gb_preds):.3f}")
    print(f"  Brier Score: {brier_score_loss(y_test, gb_probs):.3f}")

    ensemble_probs = (lr_probs + gb_probs) / 2
    ensemble_preds = (ensemble_probs >= 0.5).astype(int)

    print("\n=== Ensemble (LR + GB averaged) ===")
    print(f"  Accuracy:    {accuracy_score(y_test, ensemble_preds):.3f}")
    print(f"  Brier Score: {brier_score_loss(y_test, ensemble_probs):.3f}")

    with open("model_lr.pkl", "wb") as f: pickle.dump(lr, f)
    with open("model_gb.pkl", "wb") as f: pickle.dump(gb, f)
    with open("scaler.pkl", "wb") as f: pickle.dump(scaler, f)

    print("\nModels saved.")

if __name__ == "__main__":
    train()
