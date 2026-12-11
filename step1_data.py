import os
import pandas as pd

# Seasons: "2021" = 2020/21 ... "2526" = 2025/26
seasons = ["2021", "2122", "2223", "2324", "2425", "2526"]

dfs = []
for s in seasons:
    url = f"https://www.football-data.co.uk/mmz4281/{s}/E0.csv"   # E0 = Premier League
    print("Downloading season", s, "...")
    df = pd.read_csv(url, encoding="latin1")
    df["Season"] = s
    dfs.append(df)

# Combine all seasons into one table
data = pd.concat(dfs, ignore_index=True)

# Keep only the important columns
cols = ["Season", "Date", "HomeTeam", "AwayTeam",
        "FTHG", "FTAG", "FTR",
        "B365H", "B365D", "B365A"]
data = data[cols].dropna()

# Save to disk so we don't download again every time
os.makedirs("data", exist_ok=True)
data.to_csv("data/epl.csv", index=False)

print("\nNumber of matches and columns:", data.shape)
print("\nFirst 5 matches:")
print(data.head())
print("\nResult percentages (H = home win, D = draw, A = away win):")
print(data["FTR"].value_counts(normalize=True).round(3))