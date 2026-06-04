import pandas as pd
from sqlalchemy import text
from models import engine

def load_games():
    with engine.connect() as conn:
        df = pd.read_sql(text("SELECT * FROM games ORDER BY game_date ASC"), conn)
    return df

def compute_rolling_stats(df, window=10):
    home = df[["game_id", "game_date", "season", "home_team", "home_score", "away_score", "home_win"]].copy()
    home.columns = ["game_id", "game_date", "season", "team", "team_score", "opp_score", "win"]
    home["is_home"] = True

    away = df[["game_id", "game_date", "season", "away_team", "away_score", "home_score", "home_win"]].copy()
    away["home_win"] = ~df["home_win"]
    away.columns = ["game_id", "game_date", "season", "team", "team_score", "opp_score", "win"]
    away["is_home"] = False

    team_log = pd.concat([home, away]).sort_values("game_date").reset_index(drop=True)

    # Overall rolling stats
    team_log["roll_win_rate"] = (
        team_log.groupby("team")["win"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
    )
    team_log["roll_pts_scored"] = (
        team_log.groupby("team")["team_score"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
    )
    team_log["roll_pts_allowed"] = (
        team_log.groupby("team")["opp_score"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
    )

    # Home-specific win rate
    home_only = team_log[team_log["is_home"]].copy()
    home_only["home_win_rate"] = (
        home_only.groupby("team")["win"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
    )
    team_log = team_log.merge(
        home_only[["game_id", "team", "home_win_rate"]],
        on=["game_id", "team"], how="left"
    )

    # Away-specific win rate
    away_only = team_log[~team_log["is_home"]].copy()
    away_only["away_win_rate"] = (
        away_only.groupby("team")["win"]
        .transform(lambda x: x.shift(1).rolling(window, min_periods=3).mean())
    )
    team_log = team_log.merge(
        away_only[["game_id", "team", "away_win_rate"]],
        on=["game_id", "team"], how="left"
    )

    return team_log

def build_feature_matrix(df, team_log):
    home_stats = team_log[["game_id", "team", "roll_win_rate", "roll_pts_scored",
                            "roll_pts_allowed", "home_win_rate"]].copy()
    home_stats.columns = ["game_id", "home_team", "home_roll_win_rate",
                          "home_roll_pts_scored", "home_roll_pts_allowed", "home_specific_win_rate"]

    away_stats = team_log[["game_id", "team", "roll_win_rate", "roll_pts_scored",
                            "roll_pts_allowed", "away_win_rate"]].copy()
    away_stats.columns = ["game_id", "away_team", "away_roll_win_rate",
                          "away_roll_pts_scored", "away_roll_pts_allowed", "away_specific_win_rate"]

    features = df.merge(home_stats, on=["game_id", "home_team"], how="left")
    features = features.merge(away_stats, on=["game_id", "away_team"], how="left")

    features = features.dropna(subset=[
        "home_roll_win_rate", "home_roll_pts_scored", "home_roll_pts_allowed",
        "away_roll_win_rate", "away_roll_pts_scored", "away_roll_pts_allowed",
        "home_specific_win_rate", "away_specific_win_rate"
    ])

    return features

if __name__ == "__main__":
    df = load_games()
    print(f"Loaded {len(df)} games from database.")
    team_log = compute_rolling_stats(df)
    features = build_feature_matrix(df, team_log)
    print(f"Feature matrix shape: {features.shape}")
    print(features[["game_date", "home_team", "away_team",
                     "home_specific_win_rate", "away_specific_win_rate",
                     "home_win"]].tail(10))
