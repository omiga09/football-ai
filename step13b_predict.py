import os
from datetime import datetime
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline

LEAGUES = {
    "E0": "England", "SP1": "Spain", "I1": "Italy", "D1": "Germany", "F1": "France",
    "P1": "Portugal", "N1": "Netherlands", "B1": "Belgium",
    "T1": "Turkey", "G1": "Greece", "SC0": "Scotland",
}
PREFIXES = ["B365", "BW", "IW", "LB", "PS", "WH", "SJ", "VC", "GB", "BS", "SB", "Max", "BbMx"]
HOME_ADV = 60

features = [
    "bk_A", "bk_D", "bk_H",
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",
]

def add_market_probs(d):
    """Bet365 odds -> fair probabilities (margin removed)."""
    inv = 1 / d[["B365A", "B365D", "B365H"]]
    fair = inv.div(inv.sum(axis=1), axis=0)
    d["bk_A"], d["bk_D"], d["bk_H"] = fair["B365A"], fair["B365D"], fair["B365H"]
    return d

# =====================================================================
# 1. TRAIN the AI on ALL historical matches
# =====================================================================
df = add_market_probs(pd.read_csv("data/features_all.csv", parse_dates=["Date"]))
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(df[features], df["FTR"])
classes = np.array(model.classes_)                    # ['A', 'D', 'H']
print(f"AI trained on {len(df)} matches")

# =====================================================================
# 2. UPCOMING MATCHES
# =====================================================================
fx = pd.read_csv("https://football-data.co.uk/fixtures.csv", encoding="utf-8-sig")
fx.columns = fx.columns.str.replace("ï»¿", "").str.strip()
fx = fx[fx["Div"].isin(LEAGUES.keys())].copy()

if fx.empty:
    print("\nNo upcoming matches in our 11 leagues right now. Try again on Friday.")
    raise SystemExit

fx["League"] = fx["Div"].map(LEAGUES)
fx["Date"] = pd.to_datetime(fx["Date"], dayfirst=True, format="mixed")
for c in ["B365H", "B365D", "B365A"]:
    fx[c] = pd.to_numeric(fx[c], errors="coerce")

# =====================================================================
# 3. ADD CURRENT TEAM STATE (Elo + form)
# =====================================================================
state = pd.read_csv("data/team_state.csv")
s_cols = ["elo", "form_points", "form_goals_for", "form_goals_against"]
for side, team_col in [("home", "HomeTeam"), ("away", "AwayTeam")]:
    fx = fx.merge(
        state[["League", "team"] + s_cols].rename(
            columns={"team": team_col, **{c: f"{side}_{c}" for c in s_cols}}),
        on=["League", team_col], how="left")

fx["form_points_diff"] = fx["home_form_points"] - fx["away_form_points"]
fx["elo_diff"] = fx["home_elo"] + HOME_ADV - fx["away_elo"]
fx = add_market_probs(fx)

missing = fx[fx[features].isna().any(axis=1)]
for r in missing.itertuples():
    print(f"Skipped (missing data): {r.HomeTeam} vs {r.AwayTeam}")
fx = fx.dropna(subset=features).reset_index(drop=True)

# =====================================================================
# 4. BEST ODDS (with the same safety check as step 10)
# =====================================================================
for side in ["H", "D", "A"]:
    cs = [p + side for p in PREFIXES if p + side in fx.columns]
    best = fx[cs].apply(pd.to_numeric, errors="coerce").max(axis=1)
    b365 = fx[f"B365{side}"]
    fx[f"best_{side}"] = best.where(best <= b365 * 1.25, b365).fillna(b365)

# =====================================================================
# 5. PREDICT + EXPECTED VALUE
# =====================================================================
proba = model.predict_proba(fx[features])
odds = fx[["best_A", "best_D", "best_H"]].to_numpy()
ev = proba * odds - 1
pick = ev.argmax(axis=1)
idx = np.arange(len(fx))

fx["AI_H"], fx["AI_D"], fx["AI_A"] = proba[:, 2], proba[:, 1], proba[:, 0]
fx["pick"] = classes[pick]
fx["odds"] = odds[idx, pick]
fx["ai_prob"] = proba[idx, pick]
fx["ev"] = ev[idx, pick]
fx["decision"] = np.where(fx["ev"] > 0, "PAPER BET", "skip")

print(f"\nPredictions for {len(fx)} upcoming matches:\n")
for r in fx.sort_values(["Date", "League"]).itertuples():
    print(f"{r.Date.date()}  {r.League:<11} {r.HomeTeam:>16} vs {r.AwayTeam:<16} "
          f"AI: H {r.AI_H:4.0%}  D {r.AI_D:4.0%}  A {r.AI_A:4.0%}   "
          f"pick {r.pick} @ {r.odds:.2f}  EV {r.ev:+5.1%}  -> {r.decision}")

# =====================================================================
# 6. SAVE TO MYSQL
# =====================================================================
from sqlalchemy import text
from db import get_engine

engine = get_engine()

# --- Every prediction (BET or SKIP). If it already exists, update it. ---
pred_sql = text("""
    INSERT INTO predictions (match_date, league, home_team, away_team,
                             prob_home, prob_draw, prob_away,
                             odds_home, odds_draw, odds_away,
                             pick, pick_odds, ev, decision)
    VALUES (:match_date, :league, :home_team, :away_team,
            :prob_home, :prob_draw, :prob_away,
            :odds_home, :odds_draw, :odds_away,
            :pick, :pick_odds, :ev, :decision) AS new
    ON DUPLICATE KEY UPDATE
        prob_home = new.prob_home, prob_draw = new.prob_draw, prob_away = new.prob_away,
        odds_home = new.odds_home, odds_draw = new.odds_draw, odds_away = new.odds_away,
        pick = new.pick, pick_odds = new.pick_odds, ev = new.ev, decision = new.decision
""")

# --- Paper bet: copy from predictions, only if this match has no bet yet ---
bet_sql = text("""
    INSERT IGNORE INTO paper_bets (prediction_id, match_date, league, home_team, away_team,
                                   pick, odds, ai_prob, ev)
    SELECT id, match_date, league, home_team, away_team, pick, pick_odds,
           CASE pick WHEN 'H' THEN prob_home WHEN 'D' THEN prob_draw ELSE prob_away END,
           ev
    FROM predictions
    WHERE match_date = :match_date AND home_team = :home_team AND away_team = :away_team
""")

rows = [{
    "match_date": r.Date.date(),
    "league": r.League,
    "home_team": r.HomeTeam,
    "away_team": r.AwayTeam,
    "prob_home": round(float(r.AI_H), 4),
    "prob_draw": round(float(r.AI_D), 4),
    "prob_away": round(float(r.AI_A), 4),
    "odds_home": round(float(r.best_H), 2),
    "odds_draw": round(float(r.best_D), 2),
    "odds_away": round(float(r.best_A), 2),
    "pick": r.pick,
    "pick_odds": round(float(r.odds), 2),
    "ev": round(float(r.ev), 4),
    "decision": "BET" if r.ev > 0 else "SKIP",
} for r in fx.itertuples()]

bet_keys = [{"match_date": x["match_date"], "home_team": x["home_team"], "away_team": x["away_team"]}
            for x in rows if x["decision"] == "BET"]

with engine.begin() as conn:          # one transaction: all or nothing
    conn.execute(pred_sql, rows)
    if bet_keys:
        conn.execute(bet_sql, bet_keys)
    n_pred = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar()
    n_bets = conn.execute(text("SELECT COUNT(*) FROM paper_bets")).scalar()

print(f"\nSaved to MySQL -> predictions in DB: {n_pred}   paper bets in DB: {n_bets}")