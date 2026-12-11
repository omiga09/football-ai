import os
import pandas as pd

LEAGUES = {
    "E0": "England", "SP1": "Spain", "I1": "Italy", "D1": "Germany", "F1": "France",
    "P1": "Portugal", "N1": "Netherlands", "B1": "Belgium",
    "T1": "Turkey", "G1": "Greece", "SC0": "Scotland",
}
START_YEARS = range(2005, 2027)
RAW_DIR = "data/raw"

# ---------- 1. Read Pinnacle odds from every raw file ----------
rows = []
for code, country in LEAGUES.items():
    for y in START_YEARS:
        season_code = f"{y % 100:02d}{(y + 1) % 100:02d}"
        path = f"{RAW_DIR}/{code}_{season_code}.csv"
        if not os.path.exists(path):
            continue
        df = pd.read_csv(path, low_memory=False)
        if not {"PSH", "PSD", "PSA"}.issubset(df.columns):
            continue                                   # older seasons: no Pinnacle
        out = df[["Date", "HomeTeam", "AwayTeam", "PSH", "PSD", "PSA"]].copy()
        out.columns = ["Date", "HomeTeam", "AwayTeam", "pin_H", "pin_D", "pin_A"]
        out["League"] = country
        out["Season"] = y
        rows.append(out)

pin = pd.concat(rows, ignore_index=True)
pin["Date"] = pd.to_datetime(pin["Date"], dayfirst=True, format="mixed")
for c in ["pin_H", "pin_D", "pin_A"]:
    pin[c] = pd.to_numeric(pin[c], errors="coerce")
pin = pin.dropna()
pin = pin[(pin[["pin_H", "pin_D", "pin_A"]] > 1.0).all(axis=1)]    # remove broken odds

# ---------- 2. Add to features ----------
feats = pd.read_csv("data/features_all.csv", parse_dates=["Date"])
feats = feats.drop(columns=["pin_H", "pin_D", "pin_A"], errors="ignore")   # safe to run twice
feats = feats.merge(pin, on=["League", "Season", "Date", "HomeTeam", "AwayTeam"], how="left")
feats.to_csv("data/features_all.csv", index=False)

# ---------- 3. Report coverage ----------
has_pin = feats["pin_H"].notna()
print(f"Matches with Pinnacle odds: {has_pin.sum()} of {len(feats)}")
print("\nFirst season with Pinnacle odds, per league:")
print(feats[has_pin].groupby("League")["Season"].min().to_string())