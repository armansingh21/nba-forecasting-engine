from sqlalchemy import create_engine, Column, Integer, String, Float, Date, Boolean
from sqlalchemy.orm import declarative_base

DATABASE_URL = "postgresql://nba_user:nba_pass@localhost:5432/nba_db"

engine = create_engine(DATABASE_URL)
Base = declarative_base()

class Game(Base):
    __tablename__ = "games"

    id = Column(Integer, primary_key=True, autoincrement=True)
    game_id = Column(String, unique=True, nullable=False)  # NBA's internal game ID
    game_date = Column(Date, nullable=False)
    season = Column(String, nullable=False)                # e.g. "2023-24"
    home_team = Column(String, nullable=False)
    away_team = Column(String, nullable=False)
    home_score = Column(Integer)
    away_score = Column(Integer)
    home_win = Column(Boolean)                             # True if home team won

class TeamStats(Base):
    __tablename__ = "team_stats"

    id = Column(Integer, primary_key=True, autoincrement=True)
    game_id = Column(String, nullable=False)
    team = Column(String, nullable=False)
    points = Column(Integer)
    assists = Column(Integer)
    rebounds = Column(Integer)
    fg_pct = Column(Float)                                 # field goal percentage
    three_pct = Column(Float)                              # 3 point percentage
    ft_pct = Column(Float)                                 # free throw percentage
    off_rating = Column(Float)                             # offensive rating
    def_rating = Column(Float)                             # defensive rating

if __name__ == "__main__":
    Base.metadata.create_all(engine)
    print("Tables created successfully.")
