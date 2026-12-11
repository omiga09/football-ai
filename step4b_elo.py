import pandas as pd

matches = pd.read_csv("data/epl.csv")
matches["Date"] = pd.to_datetime(matches["Date"], dayfirst=True, format="mixed")
matches = matches.sort_values("Date").reset_index(drop=True)

K = 20          # how fast ratings change after each match
HOME_ADV = 60   # extra points for playing at home
START = 1500    # every team starts here

ratings = {}
home_elo, away_elo = [], []

for row in matches.itertuples():
    rh = ratings.get(row.HomeTeam, START)
    ra = ratings.get(row.AwayTeam, START)

    # Save ratings BEFORE the match (no data leakage!)
    home_elo.append(rh)
    away_elo.append(ra)

    # Expected result for the home team (between 0 and 1)
    expected_home = 1 / (1 + 10 ** ((ra - (rh + HOME_ADV)) / 400))
    actual_home = {"H": 1.0, "D": 0.5, "A": 0.0}[row.FTR]

    # Update ratings AFTER the match
    change = K * (actual_home - expected_home)
    ratings[row.HomeTeam] = rh + change
    ratings[row.AwayTeam] = ra - change

matches["home_elo"] = home_elo
matches["away_elo"] = away_elo
matches["elo_diff"] = matches["home_elo"] + HOME_ADV - matches["away_elo"]

# ---------- Add Elo to our features file ----------
feats = pd.read_csv("data/features.csv", parse_dates=["Date"])
feats = feats.drop(columns=["home_elo", "away_elo", "elo_diff"], errors="ignore")  # safe to run twice
feats = feats.merge(matches[["Date", "HomeTeam", "AwayTeam", "home_elo", "away_elo", "elo_diff"]],
                    on=["Date", "HomeTeam", "AwayTeam"])
feats.to_csv("data/features.csv", index=False)
print("Matches with features + Elo:", len(feats))

# ---------- Current top teams (teams in the latest season) ----------
latest_teams = set(matches[matches["Season"] == matches["Season"].max()]["HomeTeam"])
table = (pd.Series(ratings)[list(latest_teams)]
         .sort_values(ascending=False).round(0))
print("\nElo ratings at end of data:")
print(table.to_string())

# ---------- Does Elo predict results? ----------
feats["elo_group"] = pd.cut(feats["elo_diff"], bins=[-1000, -150, -50, 50, 150, 1000],
                            labels=["away much stronger", "away stronger", "equal",
                                    "home stronger", "home much stronger"])
print("\nResults by Elo difference:")
print(feats.groupby("elo_group", observed=True)["FTR"]
      .value_counts(normalize=True).unstack().round(3))