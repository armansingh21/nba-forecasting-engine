# NBA Event-Contract Forecasting Engine

A data engineering and probabilistic modeling system that ingests NBA game data, engineers team-level features, and generates probability estimates for binary outcome contracts on [Kalshi](https://kalshi.com) — a CFTC-regulated prediction market exchange.

Built as a finance-adjacent portfolio project targeting quant and software engineering roles.

---

## Architecture

```
NBA Stats API          Kalshi API
     │                     │
     ▼                     ▼
Raw game data        Market prices
(scores, teams)      (implied probs)
     │                     │
     ▼                     │
Feature Engineering        │
(rolling stats,            │
 home/away splits)         │
     │                     │
     ▼                     │
Ensemble ML Model          │
(LR + Gradient Boosting)   │
     │                     │
     └──────────┬──────────┘
                ▼
         EV Calculation
     (model prob - market prob)
                │
                ▼
          FastAPI Service
       (/predict, /teams)
```

## Tech Stack

- **Python** — data pipeline, feature engineering, modeling
- **FastAPI** — REST API exposing model predictions and EV signals
- **PostgreSQL** — storage for historical game data and team stats
- **Docker Compose** — containerized local development environment
- **scikit-learn** — logistic regression and gradient boosting ensemble
- **nba_api** — ingestion from official NBA stats endpoint
- **Kalshi API** — live event-contract market prices (RSA-signed auth)

---

## Project Structure

```
nba-forecasting-engine/
├── docker-compose.yml   # PostgreSQL container
├── models.py            # SQLAlchemy schema (games, team_stats)
├── ingest.py            # NBA data ingestion pipeline
├── features.py          # Feature engineering (rolling stats, home/away splits)
├── model.py             # Ensemble model training (LR + Gradient Boosting)
├── backtest.py          # Backtesting pipeline with EV calculation
├── main.py              # FastAPI service
└── .env                 # API credentials (not committed)
```

---

## Setup

**Prerequisites:** Docker Desktop, Python 3.12+

```bash
# Clone the repo
git clone https://github.com/armansingh21/nba-forecasting-engine
cd nba-forecasting-engine

# Start PostgreSQL
docker compose up -d

# Create virtual environment
python -m venv venv
source venv/bin/activate

# Install dependencies
pip install nba_api psycopg2-binary sqlalchemy pandas scikit-learn fastapi uvicorn python-dotenv cryptography

# Configure credentials
cp .env.example .env
# Add your Kalshi API key ID and private key path

# Run data pipeline
python models.py       # create tables
python ingest.py       # ingest NBA game data

# Train model
python model.py

# Start API
uvicorn main:app --reload
```

---

## API Endpoints

### `POST /predict`
Generate a win probability estimate and EV signal for a matchup.

**Request:**
```json
{
  "home_team": "SAS",
  "away_team": "NYK",
  "kalshi_event_ticker": "KXNBAGAME-26JUN03NYKSAS"
}
```

**Response:**
```json
{
  "home_team": "SAS",
  "away_team": "NYK",
  "model_prob_home_win": 0.412,
  "model_prob_away_win": 0.588,
  "kalshi_prices": {"SAS": 0.64, "NYK": 0.37},
  "ev_home": -0.228,
  "ev_away": 0.218
}
```

### `GET /teams`
Returns all team abbreviations available in the model.

Interactive docs available at `http://localhost:8000/docs`.

---

## Model

The ensemble combines two models:

- **Logistic Regression** — interpretable, strong baseline, captures linear relationships between features
- **Gradient Boosting** — picks up non-linear patterns in team momentum and scoring trends

Final probability = average of both model outputs.

**Features:**
- Rolling win rate (last 10 games)
- Rolling points scored / allowed (last 10 games)
- Home-specific win rate
- Away-specific win rate
- Home court edge (home win rate − away opponent win rate)
- Points differential
- Win rate differential

**Results on 2025-26 holdout set (20%):**

| Model | Accuracy | Brier Score |
|---|---|---|
| Logistic Regression | 70.8% | 0.195 |
| Gradient Boosting | 69.7% | 0.201 |
| **Ensemble** | **71.6%** | **0.196** |

---

## EV Calculation

Expected Value measures whether a contract is mispriced relative to model probability:

```
EV = model_probability - market_implied_probability
```

A positive EV indicates the contract is underpriced by the market. Example from 2026 NBA Finals Game 1 (SAS vs NYK):

```
Model:  SAS 41.2%  |  NYK 58.8%
Kalshi: SAS 64.0%  |  NYK 37.0%

EV bet NYK: +0.218  ← model identifies NYK as underpriced
EV bet SAS: -0.228
```

---

## Resume Bullets

```
Event-Contract Forecasting Engine | Python, FastAPI, PostgreSQL, scikit-learn, Docker
github.com/armansingh21/nba-forecasting-engine

- Built an NBA event-contract forecasting engine that ingests game data via nba_api,
  engineers team-level rolling features, and generates win probability estimates for
  binary outcome contracts on Kalshi, a CFTC-regulated prediction market exchange.

- Trained an ensemble model (logistic regression + gradient boosting) achieving 71.6%
  accuracy on a held-out test set, with a calibrated Brier score of 0.196.

- Implemented home/away win rate splits after identifying that a constant home-court
  feature had zero predictive power, improving ensemble accuracy by 0.6%.

- Built a FastAPI service exposing /predict and /teams endpoints that fetch live Kalshi
  market prices via RSA-signed API calls and return model probability, market implied
  probability, and expected value per contract.

- Containerized the PostgreSQL backend with Docker Compose storing 2,779 games across
  two NBA seasons, with a data ingestion pipeline that hydrates the database on demand.
```
