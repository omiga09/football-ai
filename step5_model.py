import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.metrics import accuracy_score, log_loss

df = pd.read_csv("data/features.csv", parse_dates=["Date"])

features = [
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",
]

# ---------- Split by TIME: learn from the past, test on the newest season ----------
train = df[df["Season"] < 2526]
test = df[df["Season"] == 2526]
print(f"Train matches: {len(train)}  |  Test matches (2025/26): {len(test)}")

# ---------- Train the AI ----------
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(train[features], train["FTR"])

classes = list(model.classes_)          # ['A', 'D', 'H']
ai_proba = model.predict_proba(test[features])
ai_pred = model.predict(test[features])

# ---------- Bookmaker probabilities (margin removed), same order A, D, H ----------
bk = 1 / test[["B365A", "B365D", "B365H"]].to_numpy()
bk_proba = bk / bk.sum(axis=1, keepdims=True)
bk_pred = np.array(classes)[bk_proba.argmax(axis=1)]

# ---------- Compare ----------
y = test["FTR"]
print("\n                 Accuracy   Log loss (lower = better)")
print(f"Always HOME      {(y == 'H').mean():8.1%}        -")
print(f"Our AI           {accuracy_score(y, ai_pred):8.1%}     {log_loss(y, ai_proba, labels=classes):.4f}")
print(f"Bookmaker        {accuracy_score(y, bk_pred):8.1%}     {log_loss(y, bk_proba, labels=classes):.4f}")

# ---------- Look at some predictions ----------
show = test[["Date", "HomeTeam", "AwayTeam", "FTR"]].copy()
show["AI_home%"] = (ai_proba[:, classes.index("H")] * 100).round(1)
show["Bookie_home%"] = (bk_proba[:, 2] * 100).round(1)
print("\nLast 8 matches of the season:")
print(show.tail(8).to_string(index=False))