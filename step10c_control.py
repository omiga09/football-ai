import numpy as np
import pandas as pd

df = pd.read_csv("data/features_all.csv", parse_dates=["Date"])
df = df[df["Season"] >= 2015].reset_index(drop=True)     # same seasons as step 10b

# "No AI": use Bet365 probabilities (margin removed) as our prediction
inv = 1 / df[["B365A", "B365D", "B365H"]]
proba = inv.div(inv.sum(axis=1), axis=0).to_numpy()

classes = np.array(["A", "D", "H"])
odds_best = df[["best_A", "best_D", "best_H"]].to_numpy()

ev = proba * odds_best - 1
best = ev.argmax(axis=1)
best_ev = ev.max(axis=1)
best_odds = odds_best[np.arange(len(df)), best]
won = classes[best] == df["FTR"].to_numpy()
profit = np.where(won, best_odds - 1, -1.0)

print("NO AI - Bet365 probabilities + best odds")
print("-" * 75)
for t in [0.0, 0.02, 0.05]:
    m = best_ev > t
    p = profit[m]
    roi = p.mean()
    luck = 2 * p.std() / np.sqrt(len(p))
    print(f"EV > {t:3.0%}   bets={len(p):6d}   ROI={roi:+6.1%}   "
          f"luck range: {roi - luck:+6.1%} to {roi + luck:+6.1%}")

print("\nPer season (EV > 0%):")
m = best_ev > 0
print((pd.Series(profit[m]).groupby(df.loc[m, "Season"].to_numpy()).mean() * 100)
      .round(1).to_string())