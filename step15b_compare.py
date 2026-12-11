import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import log_loss

df = pd.read_csv("data/features_all.csv")
df = df[df["Season"] <= 2025]                     # complete seasons only

base = [
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",
]
CLASSES = np.array(["A", "D", "H"])


def market_probs(d, source):
    """Fair probabilities (A, D, H) from Bet365 or Pinnacle odds."""
    cols = ["B365A", "B365D", "B365H"] if source == "b365" else ["pin_A", "pin_D", "pin_H"]
    inv = 1 / d[cols].to_numpy()
    return inv / inv.sum(axis=1, keepdims=True)


def X(d, source):
    return np.column_stack([market_probs(d, source), d[base].to_numpy()])


def train_model(train, source):
    m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    m.fit(X(train, source), train["FTR"])
    return m


names = ["1) Bet365 train / Bet365 serve",
         "2) Bet365 train / Pinnacle serve (NOW)",
         "3) Pinnacle train / Pinnacle serve (FIX)"]
store = {n: {"profit": [], "ll": [], "draw_picks": 0, "n": 0} for n in names}
market_ll = []

for season in range(2015, 2026):
    train = df[df["Season"] < season]
    train_pin = train.dropna(subset=["pin_H"])
    test = df[df["Season"] == season].dropna(subset=["pin_H", "best_H"]).reset_index(drop=True)

    m_b365 = train_model(train, "b365")
    m_pin = train_model(train_pin, "pin")

    variants = {
        names[0]: m_b365.predict_proba(X(test, "b365")),
        names[1]: m_b365.predict_proba(X(test, "pin")),
        names[2]: m_pin.predict_proba(X(test, "pin")),
    }

    y = test["FTR"].to_numpy()
    odds = test[["best_A", "best_D", "best_H"]].to_numpy()
    idx = np.arange(len(test))
    market_ll.append(log_loss(y, market_probs(test, "pin"), labels=CLASSES) * len(test))

    for name, p in variants.items():
        ev = p * odds - 1
        pick = ev.argmax(axis=1)
        best_ev = ev.max(axis=1)
        best_odds = odds[idx, pick]
        ok = (best_ev > 0) & (best_ev <= 0.20) & (best_odds <= 6.0)    # same safety rules as live
        won = CLASSES[pick] == y
        profit = np.where(won, best_odds - 1, -1.0)

        s = store[name]
        s["profit"].extend(profit[ok])
        s["ll"].append(log_loss(y, p, labels=CLASSES) * len(test))
        s["draw_picks"] += (CLASSES[pick][ok] == "D").sum()
        s["n"] += len(test)

total = store[names[0]]["n"]
print(f"Test matches (2015/16 - 2025/26): {total}")
print(f"Pinnacle market log loss (benchmark to beat): {sum(market_ll) / total:.4f}\n")
print(f"{'Version':<42} {'Log loss':>8} {'Bets':>7} {'Draw picks':>11} {'ROI':>7}   Luck range")
print("-" * 100)
for name in names:
    s = store[name]
    p = np.array(s["profit"])
    roi = p.mean()
    luck = 2 * p.std() / np.sqrt(len(p))
    print(f"{name:<42} {sum(s['ll']) / total:8.4f} {len(p):7d} "
          f"{s['draw_picks'] / len(p):10.0%} {roi:+7.1%}   {roi - luck:+.1%} to {roi + luck:+.1%}")