import os
import pandas as pd

LEAGUES = {
    "E0": "England", "SP1": "Spain", "I1": "Italy", "D1": "Germany", "F1": "France",
    "P1": "Portugal", "N1": "Netherlands", "B1": "Belgium",
    "T1": "Turkey", "G1": "Greece", "SC0": "Scotland",
}
START_YEARS = range(2005, 2027)        # 2005/06 ... 2026/27 (current season)
CURRENT_SEASON = 2026                   # always re-download this one (new matches every week)
RAW_DIR = "data/raw"
os.makedirs(RAW_DIR, exist_ok=True)

cols = ["Date", "HomeTeam", "AwayTeam", "FTHG", "FTAG", "FTR", "B365H", "B365D", "B365A"]
num_cols = ["FTHG", "FTAG", "B365H", "B365D", "B365A"]

# =====================================================================
# 1. DOWNLOAD
# =====================================================================
frames = []
for code, country in LEAGUES.items():
    for y in START_YEARS:
        season_code = f"{y % 100:02d}{(y + 1) % 100:02d}"
        path = f"{RAW_DIR}/{code}_{season_code}.csv"

        if not os.path.exists(path) or y == CURRENT_SEASON:
            url = f"https://football-data.co.uk/mmz4281/{season_code}/{code}.csv"
            try:
                raw = pd.read_csv(url, encoding="latin1", on_bad_lines="skip")
                raw.to_csv(path, index=False)
                print(f"Downloaded {country} {y}/{y + 1}")
            except Exception as e:
                print(f"FAILED {country} {y}/{y + 1} -> {e}")
                if not os.path.exists(path):
                    continue

        df = pd.read_csv(path, low_memory=False)
        if not set(cols).issubset(df.columns):
            print(f"Missing columns, skipping {country} {y}")
            continue

        df = df[cols].copy()
        for c in num_cols:
            df[c] = pd.to_numeric(df[c], errors="coerce")
        df = df.dropna()
        df["League"] = country
        df["Season"] = y
        frames.append(df)

data = pd.concat(frames, ignore_index=True)
data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, format="mixed")
data = data.sort_values("Date").reset_index(drop=True)
data["match_id"] = data.index
print(f"\nTotal matches downloaded: {len(data)}")
print(f"Latest match in data: {data['Date'].max().date()}")

# =====================================================================
# 2. FORM FEATURES
# =====================================================================
home = pd.DataFrame({
    "match_id": data["match_id"], "Date": data["Date"], "League": data["League"],
    "team": data["HomeTeam"], "goals_for": data["FTHG"], "goals_against": data["FTAG"],
    "points": data["FTR"].map({"H": 3, "D": 1, "A": 0}),
})
away = pd.DataFrame({
    "match_id": data["match_id"], "Date": data["Date"], "League": data["League"],
    "team": data["AwayTeam"], "goals_for": data["FTAG"], "goals_against": data["FTHG"],
    "points": data["FTR"].map({"A": 3, "D": 1, "H": 0}),
})
tg = pd.concat([home, away]).sort_values(["League", "team", "Date"]).reset_index(drop=True)

N = 5
feat_cols = ["form_points", "form_goals_for", "form_goals_against"]

# --- NEW: current form of every team (last 5 matches INCLUDING the latest one) ---
last5 = tg.groupby(["League", "team"]).tail(N)
current_form = last5.groupby(["League", "team"]).agg(
    form_points=("points", "mean"),
    form_goals_for=("goals_for", "mean"),
    form_goals_against=("goals_against", "mean"),
    games=("points", "size"),
    last_match=("Date", "max"),
).reset_index()

# Form BEFORE each match (for training) - same as before
for col in ["points", "goals_for", "goals_against"]:
    tg[f"form_{col}"] = (tg.groupby(["League", "team"])[col]
                         .transform(lambda s: s.shift(1).rolling(N, min_periods=N).mean()))

tg = tg[["match_id", "team"] + feat_cols]
data = data.merge(tg.rename(columns={"team": "HomeTeam", **{c: "home_" + c for c in feat_cols}}),
                  on=["match_id", "HomeTeam"])
data = data.merge(tg.rename(columns={"team": "AwayTeam", **{c: "away_" + c for c in feat_cols}}),
                  on=["match_id", "AwayTeam"])
data["form_points_diff"] = data["home_form_points"] - data["away_form_points"]

# =====================================================================
# 3. ELO RATINGS
# =====================================================================
data = data.sort_values("Date").reset_index(drop=True)
K, HOME_ADV = 20, 60
first_season = data["Season"].min()
ratings = {}
home_elo, away_elo = [], []

for row in data.itertuples():
    start = 1500 if row.Season == first_season else 1450
    kh, ka = (row.League, row.HomeTeam), (row.League, row.AwayTeam)
    rh, ra = ratings.get(kh, start), ratings.get(ka, start)
    home_elo.append(rh)
    away_elo.append(ra)

    expected_home = 1 / (1 + 10 ** ((ra - (rh + HOME_ADV)) / 400))
    actual_home = {"H": 1.0, "D": 0.5, "A": 0.0}[row.FTR]
    change = K * (actual_home - expected_home)
    ratings[kh] = rh + change
    ratings[ka] = ra - change

data["home_elo"] = home_elo
data["away_elo"] = away_elo
data["elo_diff"] = data["home_elo"] + HOME_ADV - data["away_elo"]

# =====================================================================
# 4. SAVE training data
# =====================================================================
data = data.dropna().reset_index(drop=True)
data.to_csv("data/features_all.csv", index=False)
print(f"Matches with all features: {len(data)}")

# =====================================================================
# 5. NEW: SAVE CURRENT STATE OF EVERY TEAM (for predicting upcoming matches)
# =====================================================================
elo_now = pd.DataFrame([(lg, tm, r) for (lg, tm), r in ratings.items()],
                       columns=["League", "team", "elo"])
state = elo_now.merge(current_form, on=["League", "team"], how="left")
state.to_csv("data/team_state.csv", index=False)

print("\nCurrent top 5 teams per league (sample - England):")
eng = state[(state["League"] == "England") & (state["last_match"] >= "2026-08-01")]
print(eng.sort_values("elo", ascending=False).head(5)[["team", "elo", "form_points", "last_match"]]
      .round(2).to_string(index=False))