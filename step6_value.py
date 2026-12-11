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

train = df[df["Season"] < 2526]
test = df[df["Season"] == 2526].reset_index(drop=True)

# Same AI as step 5 (classes order: A, D, H)
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[features], train["FTR"])
classes = np.array(model.classes_)
ai_proba = model.predict_proba(test[features])

# ---------- Expected Value for every outcome ----------
odds = test[["B365A", "B365D", "B365H"]].to_numpy()
ev = ai_proba * odds - 1

# For each match: pick the outcome with the highest EV
best = ev.argmax(axis=1)
best_ev = ev.max(axis=1)
best_odds = odds[np.arange(len(test)), best]
won = classes[best] == test["FTR"].to_numpy()
profit = np.where(won, best_odds - 1, -1.0)

# ---------- Results for different EV thresholds ----------
print("Bet only when EV is above...   (1 unit per bet, season 2025/26)")
print("-" * 70)
for t in [0.0, 0.05, 0.10, 0.20, 0.30]:
    m = best_ev > t
    if m.sum() == 0:
        continue
    print(f"EV > {t:4.0%}   bets={m.sum():4d}   win rate={won[m].mean():6.1%}   "
          f"profit={profit[m].sum():+7.1f}   ROI={profit[m].mean():+6.1%}")

# ---------- Which outcomes did the AI bet on? (EV > 0) ----------
m = best_ev > 0
print("\nBets by outcome (EV > 0):")
print(pd.Series(classes[best][m]).value_counts().to_string())