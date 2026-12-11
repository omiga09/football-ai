import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/features.csv", parse_dates=["Date"])

features = [
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",
]
thresholds = [0.0, 0.10, 0.20]
all_profits = {t: [] for t in thresholds}

print("Season   EV threshold   bets    ROI")
print("-" * 45)

for season in [2223, 2324, 2425, 2526]:
    train = df[df["Season"] < season]          # only the PAST
    test = df[df["Season"] == season].reset_index(drop=True)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[features], train["FTR"])
    classes = np.array(model.classes_)
    proba = model.predict_proba(test[features])

    odds = test[["B365A", "B365D", "B365H"]].to_numpy()
    ev = proba * odds - 1
    best = ev.argmax(axis=1)
    best_ev = ev.max(axis=1)
    best_odds = odds[np.arange(len(test)), best]
    won = classes[best] == test["FTR"].to_numpy()
    profit = np.where(won, best_odds - 1, -1.0)

    for t in thresholds:
        m = best_ev > t
        all_profits[t].extend(profit[m])
        print(f"{season}     EV > {t:4.0%}      {m.sum():4d}   {profit[m].mean():+6.1%}")
    print()

# ---------- Overall result, with a "luck range" ----------
print("ALL 4 SEASONS TOGETHER")
print("-" * 60)
for t in thresholds:
    p = np.array(all_profits[t])
    roi = p.mean()
    luck = 2 * p.std() / np.sqrt(len(p))     # about 95% range caused by luck
    print(f"EV > {t:4.0%}   bets={len(p):4d}   ROI={roi:+6.1%}   "
          f"luck range: {roi - luck:+6.1%} to {roi + luck:+6.1%}")