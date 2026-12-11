import pandas as pd

data = pd.read_csv("data/epl.csv")

# Convert dates and sort matches in time order (very important!)
data["Date"] = pd.to_datetime(data["Date"], dayfirst=True, format="mixed")
data = data.sort_values("Date").reset_index(drop=True)
data["match_id"] = data.index

# ---------- 1. One row per TEAM per match ----------
# Each match becomes 2 rows: one from the home team's view, one from the away team's view
home = pd.DataFrame({
    "match_id": data["match_id"], "Date": data["Date"], "team": data["HomeTeam"],
    "goals_for": data["FTHG"], "goals_against": data["FTAG"],
    "points": data["FTR"].map({"H": 3, "D": 1, "A": 0}),
})
away = pd.DataFrame({
    "match_id": data["match_id"], "Date": data["Date"], "team": data["AwayTeam"],
    "goals_for": data["FTAG"], "goals_against": data["FTHG"],
    "points": data["FTR"].map({"A": 3, "D": 1, "H": 0}),
})
team_games = pd.concat([home, away]).sort_values(["team", "Date"]).reset_index(drop=True)

# ---------- 2. Form over the last 5 matches (ONLY past matches) ----------
N = 5
for col in ["points", "goals_for", "goals_against"]:
    team_games[f"form_{col}"] = (
        team_games.groupby("team")[col]
        .transform(lambda s: s.shift(1).rolling(N, min_periods=N).mean())
    )
# shift(1) = ignore the current match, use only matches BEFORE it

# ---------- 3. Put the features back onto each match ----------
feat_cols = ["form_points", "form_goals_for", "form_goals_against"]
tg = team_games[["match_id", "team"] + feat_cols]

data = data.merge(
    tg.rename(columns={"team": "HomeTeam", **{c: "home_" + c for c in feat_cols}}),
    on=["match_id", "HomeTeam"])
data = data.merge(
    tg.rename(columns={"team": "AwayTeam", **{c: "away_" + c for c in feat_cols}}),
    on=["match_id", "AwayTeam"])

# Difference between the two teams (one of the most useful features)
data["form_points_diff"] = data["home_form_points"] - data["away_form_points"]

# Remove matches where a team has not yet played 5 games
data = data.dropna().reset_index(drop=True)
data.to_csv("data/features.csv", index=False)

print("Matches with features:", len(data))
print("\nExample (last 3 matches):")
print(data[["Date", "HomeTeam", "AwayTeam", "FTR",
            "home_form_points", "away_form_points", "form_points_diff"]].tail(3))

# ---------- 4. Does form actually matter? ----------
data["diff_group"] = pd.cut(data["form_points_diff"],
                            bins=[-3.1, -1, -0.3, 0.3, 1, 3.1],
                            labels=["away much better", "away better", "equal",
                                    "home better", "home much better"])
print("\nResults by form difference:")
print(data.groupby("diff_group", observed=True)["FTR"]
      .value_counts(normalize=True).unstack().round(3))