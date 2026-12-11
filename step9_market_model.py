import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss

df = pd.read_csv("data/features_all.csv", parse_dates=["Date"])

# ---------- Bookmaker probabilities become FEATURES ----------
inv = 1 / df[["B365A", "B365D", "B365H"]]
fair = inv.div(inv.sum(axis=1), axis=0)
df["bk_A"], df["bk_D"], df["bk_H"] = fair["B365A"], fair["B365D"], fair["B365H"]

features = [
    "bk_A", "bk_D", "bk_H",                                   # what the market thinks
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",   # our own information
]
thresholds = [0.0, 0.02, 0.05]
all_profits = {t: [] for t in thresholds}
ai_better = 0

print("Season    Log loss AI   Log loss Bookie   Winner    ROI EV>0%   EV>2%   EV>5%")
print("-" * 85)

for season in range(2015, 2026):
    train = df[df["Season"] < season]
    test = df[df["Season"] == season].reset_index(drop=True)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[features], train["FTR"])
    classes = np.array(model.classes_)
    proba = model.predict_proba(test[features])

    bk = test[["bk_A", "bk_D", "bk_H"]].to_numpy()
    ll_ai = log_loss(test["FTR"], proba, labels=classes)
    ll_bk = log_loss(test["FTR"], bk, labels=classes)
    winner = "AI" if ll_ai < ll_bk else "Bookie"
    ai_better += ll_ai < ll_bk

    odds = test[["B365A", "B365D", "B365H"]].to_numpy()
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
        rois.append(f"{profit[m].mean():+7.1%}" if m.sum() else "    -  ")

    print(f"{season}/{(season + 1) % 100:02d}     {ll_ai:.4f}        {ll_bk:.4f}       "
          f"{winner:<8}  " + "   ".join(rois))

print(f"\nAI beat the bookmaker in {ai_better} of 11 seasons")
print("\nALL 11 SEASONS TOGETHER")
print("-" * 70)
for t in thresholds:
    p = np.array(all_profits[t])
    if len(p) == 0:
        continue
    roi = p.mean()
    luck = 2 * p.std() / np.sqrt(len(p))
    print(f"EV > {t:4.0%}   bets={len(p):6d}   ROI={roi:+6.1%}   "
          f"luck range: {roi - luck:+6.1%} to {roi + luck:+6.1%}")