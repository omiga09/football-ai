import numpy as np
import pandas as pd

PATH = "data/paper_bets.csv"

bets = pd.read_csv(PATH, parse_dates=["Date"])
bets["result"] = bets["result"].fillna("").astype(str)

# Fresh results from step 8 data (run step8_bigdata.py first!)
results = pd.read_csv("data/features_all.csv", parse_dates=["Date"],
                      usecols=["Date", "HomeTeam", "AwayTeam", "FTR"])

key = ["Date", "HomeTeam", "AwayTeam"]
merged = bets.merge(results, on=key, how="left")

# Only settle bets that are still open AND whose match now has a result
open_mask = (merged["result"] == "") & merged["FTR"].notna()
won = merged["pick"] == merged["FTR"]

merged.loc[open_mask, "result"] = np.where(won[open_mask], "WON", "LOST")
merged.loc[open_mask, "profit"] = np.where(won[open_mask],
                                           merged.loc[open_mask, "odds"] - 1, -1.0)
print(f"Bets settled now: {open_mask.sum()}")

merged = merged.drop(columns="FTR")
merged.to_csv(PATH, index=False)

# ---------- Running totals ----------
done = merged[merged["result"].isin(["WON", "LOST"])]
pending = (merged["result"] == "").sum()
if len(done):
    print(f"\nSettled bets: {len(done)}   Won: {(done['result'] == 'WON').sum()}   "
          f"Pending: {pending}")
    print(f"Profit: {done['profit'].sum():+.2f} units   ROI: {done['profit'].mean():+.1%}")
else:
    print(f"No settled bets yet. Pending: {pending}")