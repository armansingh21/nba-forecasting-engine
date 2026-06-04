import pickle
import pandas as pd
import numpy as np
import os, time, base64, requests
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from dotenv import load_dotenv
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding
from features import load_games, compute_rolling_stats, build_feature_matrix
from models import engine

load_dotenv()

app = FastAPI(title="NBA Forecasting Engine")

# Load models at startup
with open("model_lr.pkl", "rb") as f: lr = pickle.load(f)
with open("model_gb.pkl", "rb") as f: gb = pickle.load(f)
with open("scaler.pkl", "rb") as f: scaler = pickle.load(f)

# Load feature data at startup
df = load_games()
team_log = compute_rolling_stats(df)

class PredictRequest(BaseModel):
    home_team: str   # e.g. "SAS"
    away_team: str   # e.g. "NYK"
    kalshi_event_ticker: str | None = None  # e.g. "KXNBAGAME-26JUN03NYKSAS"

def get_team_features(team, is_home):
    rows = team_log[team_log["team"] == team]
    if rows.empty:
        raise HTTPException(status_code=404, detail=f"Team {team} not found")
    row = rows.iloc[-1]
    home_wr = row["home_win_rate"] if not pd.isna(row.get("home_win_rate")) else row["roll_win_rate"]
    away_wr = row["away_win_rate"] if not pd.isna(row.get("away_win_rate")) else row["roll_win_rate"]
    return row, home_wr, away_wr

def get_kalshi_prices(event_ticker):
    API_KEY_ID = os.getenv("KALSHI_API_KEY_ID")
    PRIVATE_KEY_PATH = os.getenv("KALSHI_PRIVATE_KEY_PATH")
    BASE_URL = os.getenv("KALSHI_BASE_URL")

    with open(PRIVATE_KEY_PATH, "rb") as f:
        private_key = serialization.load_pem_private_key(f.read(), password=None)

    path = f"/trade-api/v2/events/{event_ticker}"
    timestamp = str(int(time.time() * 1000))
    message = timestamp + "GET" + path
    signature = private_key.sign(message.encode(), padding.PKCS1v15(), hashes.SHA256())
    headers = {
        "KALSHI-ACCESS-KEY": API_KEY_ID,
        "KALSHI-ACCESS-TIMESTAMP": timestamp,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        "Content-Type": "application/json"
    }
    r = requests.get(BASE_URL + path, headers=headers)
    if r.status_code != 200:
        return None
    markets = r.json().get("markets", [])
    prices = {}
    for m in markets:
        ticker = m["ticker"]
        team_abbr = ticker.split("-")[-1]  # e.g. "SAS" from "KXNBAGAME-26JUN03NYKSAS-SAS"
        prices[team_abbr] = float(m.get("last_price_dollars", 0))
    return prices

@app.get("/")
def root():
    return {"status": "NBA Forecasting Engine is running"}

@app.post("/predict")
def predict(req: PredictRequest):
    home_row, home_wr, _ = get_team_features(req.home_team, is_home=True)
    away_row, _, away_wr = get_team_features(req.away_team, is_home=False)

    input_data = pd.DataFrame([{
        "home_roll_win_rate":     home_row["roll_win_rate"],
        "away_roll_win_rate":     away_row["roll_win_rate"],
        "home_roll_pts_scored":   home_row["roll_pts_scored"],
        "away_roll_pts_scored":   away_row["roll_pts_scored"],
        "home_roll_pts_allowed":  home_row["roll_pts_allowed"],
        "away_roll_pts_allowed":  away_row["roll_pts_allowed"],
        "home_specific_win_rate": home_wr,
        "away_specific_win_rate": away_wr,
        "pts_diff":               home_row["roll_pts_scored"] - away_row["roll_pts_scored"],
        "win_rate_diff":          home_row["roll_win_rate"] - away_row["roll_win_rate"],
        "home_court_edge":        home_wr - away_wr,
    }])

    X_scaled = scaler.transform(input_data)
    lr_prob = lr.predict_proba(X_scaled)[0][1]
    gb_prob = gb.predict_proba(X_scaled)[0][1]
    ensemble = float((lr_prob + gb_prob) / 2)

    result = {
        "home_team": req.home_team,
        "away_team": req.away_team,
        "model_prob_home_win": round(ensemble, 3),
        "model_prob_away_win": round(1 - ensemble, 3),
        "kalshi_prices": None,
        "ev_home": None,
        "ev_away": None,
    }

    # Fetch Kalshi prices if ticker provided
    if req.kalshi_event_ticker:
        prices = get_kalshi_prices(req.kalshi_event_ticker)
        if prices:
            home_price = prices.get(req.home_team)
            away_price = prices.get(req.away_team)
            result["kalshi_prices"] = prices
            if home_price:
                result["ev_home"] = round(ensemble - home_price, 3)
            if away_price:
                result["ev_away"] = round((1 - ensemble) - away_price, 3)

    return result

@app.get("/teams")
def list_teams():
    teams = sorted(team_log["team"].unique().tolist())
    return {"teams": teams}

