import pandas as pd

# Read the data we saved in step 1 (no downloading again)
data = pd.read_csv("data/epl.csv")

# ---------- 1. Implied probabilities from odds ----------
# Odds 2.00 means the bookmaker thinks the chance is 1/2.00 = 50%
data["pH"] = 1 / data["B365H"]
data["pD"] = 1 / data["B365D"]
data["pA"] = 1 / data["B365A"]

# The three probabilities should add up to 1.0 (100%)... but they don't
data["overround"] = data["pH"] + data["pD"] + data["pA"]
margin = (data["overround"].mean() - 1) * 100
print(f"Average bookmaker margin: {margin:.2f}%")

# Remove the margin to get the bookmaker's "fair" probabilities
for c in ["pH", "pD", "pA"]:
    data[c + "_fair"] = data[c] / data["overround"]

# ---------- 2. Home advantage per season ----------
print("\nResults per season:")
print(data.groupby("Season")["FTR"].value_counts(normalize=True).unstack().round(3))

# ---------- 3. Are bookmakers accurate? (calibration) ----------
data["home_win"] = (data["FTR"] == "H").astype(int)
data["bucket"] = pd.cut(data["pH_fair"], bins=[0, .2, .3, .4, .5, .6, .7, .8, 1])

calib = data.groupby("bucket", observed=True).agg(
    matches=("home_win", "size"),
    bookmaker_said=("pH_fair", "mean"),
    actually_happened=("home_win", "mean"),
).round(3)

print("\nBookmaker home-win probability vs reality:")
print(calib)