import time
import pandas as pd
from sqlalchemy.orm import Session
from nba_api.stats.endpoints import leaguegamefinder, boxscoretraditionalv2
from models import engine, Game, TeamStats

def fetch_games(season="2025-26"):
    print(f"Fetching games for season {season}...")
    gamefinder = leaguegamefinder.LeagueGameFinder(season_nullable=season)
    games_df = gamefinder.get_data_frames()[0]
    return games_df

def get_unique_games(games_df):
    # Each game appears twice (once per team), deduplicate by game_id
    seen = set()
    unique = []
    for _, row in games_df.iterrows():
        if row["GAME_ID"] not in seen:
            seen.add(row["GAME_ID"])
            unique.append(row)
    return unique

def ingest_games(season="2025-26"):
    games_df = fetch_games(season)
    unique_games = get_unique_games(games_df)

    # Build a lookup: game_id -> both team rows
    game_map = {}
    for _, row in games_df.iterrows():
        gid = row["GAME_ID"]
        if gid not in game_map:
            game_map[gid] = []
        game_map[gid].append(row)

    with Session(engine) as session:
        inserted = 0
        for game_id, rows in game_map.items():
            # Skip if already in db
            exists = session.query(Game).filter_by(game_id=game_id).first()
            if exists:
                continue

            if len(rows) != 2:
                continue

            # Figure out home vs away from MATCHUP column (e.g. "LAL vs. GSW" = home, "LAL @ GSW" = away)
            home_row = next((r for r in rows if "vs." in r["MATCHUP"]), None)
            away_row = next((r for r in rows if "@" in r["MATCHUP"]), None)

            if home_row is None or away_row is None:
                continue

            game = Game(
                game_id=game_id,
                game_date=pd.to_datetime(home_row["GAME_DATE"]).date(),
                season=season,
                home_team=home_row["TEAM_ABBREVIATION"],
                away_team=away_row["TEAM_ABBREVIATION"],
                home_score=int(home_row["PTS"]),
                away_score=int(away_row["PTS"]),
                home_win=bool(home_row["WL"] == "W")
            )
            session.add(game)
            inserted += 1

        session.commit()
        print(f"Inserted {inserted} new games.")

if __name__ == "__main__":
    ingest_games("2025-26")
