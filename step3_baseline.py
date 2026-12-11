import numpy as np
import pandas as pd

data = pd.read_csv("data/epl.csv")

def backtest(name, pick):
    """Bet 1 unit on every match where pick is not empty. Print the results."""
    mask = pick.notna()
    d = data[mask]
    p = pick[mask]

    # Find the odds for the outcome we picked
    odds = np.select([p == "H", p == "D", p == "A"],
                     [d["B365H"], d["B365D"], d["B365A"]])

    won = (d["FTR"] == p).to_numpy()
    profit = np.where(won, odds - 1, -1.0)   # win: get (odds - 1), lose: -1

    print(f"{name:<30} bets={mask.sum():5d}  "
          f"win rate={won.mean():6.1%}  "
          f"profit={profit.sum():+8.1f}  ROI={profit.mean():+6.1%}")

odds_cols = data[["B365H", "B365D", "B365A"]]

print("Strategy                       Results (1 unit per bet)")
print("-" * 85)
backtest("Always HOME",          pd.Series("H", index=data.index))
backtest("Always AWAY",          pd.Series("A", index=data.index))
backtest("Always DRAW",          pd.Series("D", index=data.index))
backtest("Always FAVOURITE",     odds_cols.idxmin(axis=1).str[-1])
backtest("Always UNDERDOG",      odds_cols.idxmax(axis=1).str[-1])
backtest("Big home favourites",  pd.Series(np.where(data["B365H"] < 1.25, "H", None), index=data.index))