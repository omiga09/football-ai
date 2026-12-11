import os
import pandas as pd

LEAGUES = {
    "E0": "England", "SP1": "Spain", "I1": "Italy", "D1": "Germany", "F1": "France",
    "P1": "Portugal", "N1": "Netherlands", "B1": "Belgium",
    "T1": "Turkey", "G1": "Greece", "SC0": "Scotland",
}
START_YEARS = range(2005, 2026)
RAW_DIR = "data/raw"

# Bookmaker column prefixes in football-data files (+ market maximum columns)
PREFIXES = ["B365", "BW", "IW", "LB", "PS", "WH", "SJ", "VC", "GB", "BS", "SB", "Max", "BbMx"]

# ---------- 1. Find the best odds for every match ----------
rows = []
for code, country in LEAGUES.items():
    for y in START_YEARS:
        season_code = f"{y % 100:02d}{(y + 1) % 100:02d}"
        path = f"{RAW_DIR}/{code}_{season_code}.csv"
        if not os.path.exists(path):
            print(f"Missing file: {country} {y}")
            continue

        df = pd.read_csv(path, low_memory=False)
        out = df[["Date", "HomeTeam", "AwayTeam"]].copy()
        for side in ["H", "D", "A"]:
            cols = [p + side for p in PREFIXES if p + side in df.columns]
            odds = df[cols].apply(pd.to_numeric, errors="coerce")
            out["best_" + side] = odds.max(axis=1)        # highest odds across bookmakers
        out["League"] = country
        out["Season"] = y
        rows.append(out)

best = pd.concat(rows, ignore_index=True)
best["Date"] = pd.to_datetime(best["Date"], dayfirst=True, format="mixed")
best = best.dropna(subset=["Date", "HomeTeam", "AwayTeam"])

# ---------- 2. Add best odds to our features ----------
feats = pd.read_csv("data/features_all.csv", parse_dates=["Date"])
feats = feats.drop(columns=["best_H", "best_D", "best_A"], errors="ignore")   # safe to run twice
feats = feats.merge(best, on=["League", "Season", "Date", "HomeTeam", "AwayTeam"], how="left")

# ---------- 3. Safety check: remove typing errors in the data ----------
# If "best" odds are more than 25% above Bet365, it is probably a data error -> use Bet365
fixed = 0
for side in ["H", "D", "A"]:
    b365 = feats[f"B365{side}"]
    bad = feats[f"best_{side}"] > b365 * 1.25
    fixed += bad.sum()
    feats.loc[bad, f"best_{side}"] = b365[bad]
    feats[f"best_{side}"] = feats[f"best_{side}"].fillna(b365)
print(f"Suspicious odds replaced with Bet365: {fixed}")

feats.to_csv("data/features_all.csv", index=False)

# ---------- 4. Compare margins: Bet365 vs best odds ----------
feats["margin_b365"] = 1 / feats["B365H"] + 1 / feats["B365D"] + 1 / feats["B365A"] - 1
feats["margin_best"] = 1 / feats["best_H"] + 1 / feats["best_D"] + 1 / feats["best_A"] - 1

table = feats.groupby("League")[["margin_b365", "margin_best"]].mean().mul(100).round(2)
table = table.sort_values("margin_best")
print("\nAverage bookmaker margin (%) per league:")
print(table.to_string())
print(f"\nALL LEAGUES:  Bet365 = {feats['margin_b365'].mean() * 100:.2f}%   "
      f"Best odds = {feats['margin_best'].mean() * 100:.2f}%")