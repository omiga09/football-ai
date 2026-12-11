import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss

df = pd.read_csv("data/features_all.csv", parse_dates=["Date"])

features = [
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",
]
thresholds = [0.0, 0.05, 0.10]
all_profits = {t: [] for t in thresholds}

print("Season    Log loss AI   Log loss Bookie   ROI EV>0%   EV>5%   EV>10%")
print("-" * 75)

for season in range(2015, 2026):
    train = df[df["Season"] < season]
    test = df[df["Season"] == season].reset_index(drop=True)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[features], train["FTR"])
    classes = np.array(model.classes_)                 # ['A', 'D', 'H']
    proba = model.predict_proba(test[features])

    # Bookmaker probabilities without margin
    odds = test[["B365A", "B365D", "B365H"]].to_numpy()
    bk = 1 / odds
    bk = bk / bk.sum(axis=1, keepdims=True)

    ll_ai = log_loss(test["FTR"], proba, labels=classes)
    ll_bk = log_loss(test["FTR"], bk, labels=classes)

    # Value betting
    ev = proba * odds - 1
    best = ev.argmax(axis=1)
    best_ev = ev.max(axis=1)
    best_odds = odds[np.arange(len(test)), best]
    won = classes[best] == test["FTR"].to_numpy()
    profit = np.where(won, best_odds - 1, -1.0)

    rois = []
    for t in thresholds:
        m = best_ev > t
        all_profits[t].extend(profit[m])
        rois.append(f"{profit[m].mean():+7.1%}")

    print(f"{season}/{(season + 1) % 100:02d}     {ll_ai:.4f}        {ll_bk:.4f}       "
          + "   ".join(rois))

# ---------- Overall ----------
print("\nALL 11 SEASONS TOGETHER")
print("-" * 70)
for t in thresholds:
    p = np.array(all_profits[t])
    roi = p.mean()
    luck = 2 * p.std() / np.sqrt(len(p))
    print(f"EV > {t:4.0%}   bets={len(p):6d}   ROI={roi:+6.1%}   "
          f"luck range: {roi - luck:+6.1%} to {roi + luck:+6.1%}")