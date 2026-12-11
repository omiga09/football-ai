import pandas as pd

LEAGUES = {
    "E0": "England", "SP1": "Spain", "I1": "Italy", "D1": "Germany", "F1": "France",
    "P1": "Portugal", "N1": "Netherlands", "B1": "Belgium",
    "T1": "Turkey", "G1": "Greece", "SC0": "Scotland",
}

url = "https://football-data.co.uk/fixtures.csv"
fx = pd.read_csv(url, encoding="utf-8-sig")
fx.columns = fx.columns.str.replace("ï»¿", "").str.strip()   # clean hidden characters
print("Columns found:", list(fx.columns)[:10])

# --- NEW: what is inside the file right now? ---
print("\nLeagues in file right now:\n", fx["Div"].value_counts().to_string(), "\n")
print("Dates in file:", fx["Date"].min(), "to", fx["Date"].max(), "\n")

# Keep only the leagues our AI knows
fx = fx[fx["Div"].isin(LEAGUES.keys())].copy()
fx["League"] = fx["Div"].map(LEAGUES)
fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
fx = fx.sort_values(["Date", "League"])

print(f"Upcoming matches in our 11 leagues: {len(fx)}\n")
cols = ["Date", "Time", "League", "HomeTeam", "AwayTeam", "B365H", "B365D", "B365A"]
cols = [c for c in cols if c in fx.columns]
print(fx[cols].to_string(index=False))