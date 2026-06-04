import pandas as pd
import numpy as np
import pickle
from models import engine
from features import load_games, compute_rolling_stats, build_feature_matrix
from model import prepare_features, FEATURE_COLS

def load_models():
    with open("model_lr.pkl", "rb") as f: lr = pickle.load(f)
    with open("model_gb.pkl", "rb") as f: gb = pickle.load(f)
    with open("scaler.pkl", "rb") as f: scaler = pickle.load(f)
    return lr, gb, scaler

def run_backtest(ev_threshold=0.03):
    # Load Kalshi data — use settlement price to determine winner
    kalshi = pd.read_csv("kalshi_markets.csv")
    kalshi = kalshi[(kalshi["home_price"] <= 0.02) | (kalshi["home_price"] >= 0.98)]

    # Derive actual outcome: home_price >= 0.98 means home team won
    kalshi["home_won"] = kalshi["home_price"] >= 0.98
    print(f"Kalshi settled markets: {len(kalshi)}")

    # Load game features and generate model probabilities
    df = load_games()
    team_log = compute_rolling_stats(df)
    features = build_feature_matrix(df, team_log)
    X, y = prepare_features(features)

    lr, gb, scaler = load_models()
    X_scaled = scaler.transform(X)
    lr_probs = lr.predict_proba(X_scaled)[:, 1]
    gb_probs = gb.predict_proba(X_scaled)[:, 1]
    ensemble_probs = (lr_probs + gb_probs) / 2

    features = features.copy()
    features["model_prob"] = ensemble_probs
    features["game_date"] = features["game_date"].astype(str)

    # Merge on date + teams
    merged = features.merge(
        kalshi[["game_date", "home_team", "away_team", "home_won"]],
        on=["game_date", "home_team", "away_team"],
        how="inner"
    )
    print(f"Matched games: {len(merged)}")

    if len(merged) == 0:
        print("No matches found.")
        return

    # Simulate market price as 0.5 (fair coin) — model edge is vs a naive market
    # This shows: if the market priced every game at 50/50, would our model make money?
    merged["simulated_market_price"] = 0.50
    merged["ev"] = merged["model_prob"] - merged["simulated_market_price"]
    merged["bet_home"] = merged["ev"] > ev_threshold
    merged["bet_away"] = (-merged["ev"]) > ev_threshold

    # P&L — pay 0.50 per contract, collect 1.00 if correct
    merged["pnl"] = 0.0
    cost = 0.50

    home_win = merged["bet_home"] & merged["home_won"]
    home_loss = merged["bet_home"] & ~merged["home_won"]
    away_win = merged["bet_away"] & ~merged["home_won"]
    away_loss = merged["bet_away"] & merged["home_won"]

    merged.loc[home_win, "pnl"] = 1 - cost
    merged.loc[home_loss, "pnl"] = -cost
    merged.loc[away_win, "pnl"] = 1 - cost
    merged.loc[away_loss, "pnl"] = -cost

    bets = merged[merged["bet_home"] | merged["bet_away"]]
    total_bets = len(bets)
    wins = ((bets["bet_home"] & bets["home_won"]) | (bets["bet_away"] & ~bets["home_won"])).sum()
    total_pnl = bets["pnl"].sum()
    roi = total_pnl / (total_bets * cost) if total_bets > 0 else 0

    print(f"\n=== Backtest Results (EV threshold: {ev_threshold}) ===")
    print(f"  Total matched games:      {len(merged)}")
    print(f"  Games with edge flagged:  {total_bets}")
    print(f"  Win rate on flagged:      {wins/total_bets:.3f}" if total_bets > 0 else "  No bets")
    print(f"  Total P&L (units):        {total_pnl:.2f}")
    print(f"  ROI:                      {roi:.3f}")

    print("\n--- Sample flagged games ---")
    print(bets[["game_date", "home_team", "away_team",
                "model_prob", "ev", "home_won", "pnl"]].head(10).to_string(index=False))

    return merged

if __name__ == "__main__":
    run_backtest(ev_threshold=0.03)
