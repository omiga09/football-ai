import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

df = pd.read_csv("data/features_all.csv", parse_dates=["Date"])

# Market probabilities (from Bet365, margin removed) as features - same as step 9
inv = 1 / df[["B365A", "B365D", "B365H"]]
fair = inv.div(inv.sum(axis=1), axis=0)
df["bk_A"], df["bk_D"], df["bk_H"] = fair["B365A"], fair["B365D"], fair["B365H"]

features = [
    "bk_A", "bk_D", "bk_H",
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",
]
thresholds = [0.0, 0.02, 0.05]

def bet(proba, odds, results, classes):
    """Pick the outcome with the highest EV. Return (EV, profit) for every match."""
    ev = proba * odds - 1
    best = ev.argmax(axis=1)
    best_ev = ev.max(axis=1)
    best_odds = odds[np.arange(len(odds)), best]
    won = classes[best] == results
    return best_ev, np.where(won, best_odds - 1, -1.0)

store = {"b365": {t: [] for t in thresholds}, "best": {t: [] for t in thresholds}}
league_store = []

print("Season    ROI with BET365 (EV>0%)    ROI with BEST odds:  EV>0%   EV>2%   EV>5%")
print("-" * 85)

for season in range(2015, 2026):
    train = df[df["Season"] < season]
    test = df[df["Season"] == season].reset_index(drop=True)

    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(train[features], train["FTR"])
    classes = np.array(model.classes_)          # ['A', 'D', 'H']
    proba = model.predict_proba(test[features])
    results = test["FTR"].to_numpy()

    odds_b365 = test[["B365A", "B365D", "B365H"]].to_numpy()
    odds_best = test[["best_A", "best_D", "best_H"]].to_numpy()

    ev1, p1 = bet(proba, odds_b365, results, classes)
    ev2, p2 = bet(proba, odds_best, results, classes)

    row = []
    for t in thresholds:
        store["b365"][t].extend(p1[ev1 > t])
        store["best"][t].extend(p2[ev2 > t])
        m = ev2 > t
        row.append(f"{p2[m].mean():+7.1%}" if m.sum() else "    -  ")

    league_store.append(pd.DataFrame({"League": test["League"], "ev": ev2, "profit": p2}))
    print(f"{season}/{(season + 1) % 100:02d}        {p1[ev1 > 0].mean():+7.1%}                  "
          + "   ".join(row))

# ---------- Overall ----------
print("\nALL 11 SEASONS TOGETHER")
print("-" * 80)
for name in ["b365", "best"]:
    for t in thresholds:
        p = np.array(store[name][t])
        if len(p) == 0:
            continue
        roi = p.mean()
        luck = 2 * p.std() / np.sqrt(len(p))
        label = "Bet365   " if name == "b365" else "Best odds"
        print(f"{label}  EV > {t:3.0%}   bets={len(p):6d}   ROI={roi:+6.1%}   "
              f"luck range: {roi - luck:+6.1%} to {roi + luck:+6.1%}")
    print()

# ---------- Per league (best odds, EV > 0) ----------
lg = pd.concat(league_store)
lg = lg[lg["ev"] > 0].groupby("League")["profit"].agg(["count", "mean"])
lg.columns = ["bets", "ROI"]
lg["ROI"] = (lg["ROI"] * 100).round(1)
print("Per league (best odds, EV > 0%), ROI in %:")
print(lg.sort_values("ROI", ascending=False).to_string())