import os, time, base64, requests, re
import pandas as pd
from dotenv import load_dotenv
from cryptography.hazmat.primitives import hashes, serialization
from cryptography.hazmat.primitives.asymmetric import padding

load_dotenv()

API_KEY_ID = os.getenv("KALSHI_API_KEY_ID")
PRIVATE_KEY_PATH = os.getenv("KALSHI_PRIVATE_KEY_PATH")
BASE_URL = os.getenv("KALSHI_BASE_URL")

def get_auth_headers(method, path):
    with open(PRIVATE_KEY_PATH, "rb") as f:
        private_key = serialization.load_pem_private_key(f.read(), password=None)
    timestamp = str(int(time.time() * 1000))
    message = timestamp + method.upper() + path
    signature = private_key.sign(message.encode(), padding.PKCS1v15(), hashes.SHA256())
    return {
        "KALSHI-ACCESS-KEY": API_KEY_ID,
        "KALSHI-ACCESS-TIMESTAMP": timestamp,
        "KALSHI-ACCESS-SIGNATURE": base64.b64encode(signature).decode(),
        "Content-Type": "application/json"
    }

def fetch_all_nba_events():
    """Paginate through all KXNBAGAME events."""
    all_events = []
    cursor = None
    while True:
        path = "/trade-api/v2/events?limit=100&series_ticker=KXNBAGAME"
        if cursor:
            path += f"&cursor={cursor}"
        headers = get_auth_headers("GET", path)
        r = requests.get(BASE_URL + path, headers=headers)
        data = r.json()
        events = data.get("events", [])
        all_events.extend(events)
        cursor = data.get("cursor")
        if not cursor or not events:
            break
        time.sleep(0.2)  # be polite to the API
    return all_events

def fetch_event_markets(event_ticker):
    """Fetch market prices for a specific event."""
    path = f"/trade-api/v2/events/{event_ticker}"
    headers = get_auth_headers("GET", path)
    r = requests.get(BASE_URL + path, headers=headers)
    if r.status_code != 200:
        return None
    return r.json().get("markets", [])

def parse_teams_from_ticker(event_ticker):
    """
    Extract team abbreviations from ticker.
    e.g. KXNBAGAME-26JAN04MINWAS -> home=MIN, away=WAS
    Ticker format: KXNBAGAME-YYMMMDDhomeaway
    """
    match = re.search(r"\d{2}[A-Z]{3}\d{2}([A-Z]{2,3})([A-Z]{2,3})$", event_ticker)
    if match:
        return match.group(1), match.group(2)
    return None, None

def build_kalshi_market_table():
    """
    Build a DataFrame of all NBA game events with their Kalshi market prices.
    Columns: event_ticker, home_team, away_team, home_price, away_price
    """
    print("Fetching all NBA events from Kalshi...")
    events = fetch_all_nba_events()
    print(f"Found {len(events)} events. Fetching market prices...")

    rows = []
    for i, event in enumerate(events):
        ticker = event["event_ticker"]
        home_team, away_team = parse_teams_from_ticker(ticker)
        if not home_team or not away_team:
            continue

        markets = fetch_event_markets(ticker)
        if not markets:
            continue

        prices = {}
        for m in markets:
            team_abbr = m["ticker"].split("-")[-1]
            prices[team_abbr] = float(m.get("last_price_dollars", 0))

        home_price = prices.get(home_team)
        away_price = prices.get(away_team)

        if home_price is None or away_price is None:
            continue

        rows.append({
            "event_ticker": ticker,
            "home_team": home_team,
            "away_team": away_team,
            "home_price": home_price,
            "away_price": away_price,
        })

        if i % 50 == 0:
            print(f"  Processed {i}/{len(events)}...")
        time.sleep(0.1)

    df = pd.DataFrame(rows)
    df.to_csv("kalshi_markets.csv", index=False)
    print(f"Saved {len(df)} markets to kalshi_markets.csv")
    return df

if __name__ == "__main__":
    df = build_kalshi_market_table()
    print(df.head(10))
