import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sqlalchemy import text
from db import get_engine
from team_names import map_team

HOME_ADV = 60
TZ = "Africa/Dar_es_Salaam"
features = [
    "bk_A", "bk_D", "bk_H",
    "home_form_points", "home_form_goals_for", "home_form_goals_against",
    "away_form_points", "away_form_goals_for", "away_form_goals_against",
    "form_points_diff", "home_elo", "away_elo", "elo_diff",
]


def fair_probs(d, a_col, d_col, h_col):
    """Odds -> probabilities without the bookmaker margin."""
    inv = 1 / d[[a_col, d_col, h_col]]
    fair = inv.div(inv.sum(axis=1), axis=0)
    d["bk_A"], d["bk_D"], d["bk_H"] = fair[a_col], fair[d_col], fair[h_col]
    return d

# =====================================================================
# 1. TRAIN the AI on all historical matches
# =====================================================================
hist = pd.read_csv("data/features_all.csv").dropna(subset=["pin_H", "pin_D", "pin_A"])
hist = fair_probs(hist, "pin_A", "pin_D", "pin_H")      # train on Pinnacle = same as live
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
model.fit(hist[features], hist["FTR"])
classes = np.array(model.classes_)                      # ['A', 'D', 'H']
print(f"AI trained on {len(hist)} matches")

# =====================================================================
# 2. UPCOMING MATCHES from The Odds API (saved by step14_odds_api.py)
# =====================================================================
fx = pd.read_csv("data/odds_api_latest.csv")
fx["kickoff"] = pd.to_datetime(fx["commence_time"]).dt.tz_convert(TZ).dt.tz_localize(None)
now = pd.Timestamp.now(tz=TZ).tz_localize(None)
fx = fx[fx["kickoff"] > now].copy()                     # only matches not started yet
print(f"Upcoming matches (not started): {len(fx)}")

# =====================================================================
# 3. MAP API names -> our internal names
# =====================================================================
state = pd.read_csv("data/team_state.csv")
state = state[state["last_match"] >= "2026-08-01"]

home_ref, away_ref = [], []
for r in fx.itertuples():
    known = set(state.loc[state["League"] == r.league, "team"])
    home_ref.append(map_team(r.league, r.api_home, known)[0])
    away_ref.append(map_team(r.league, r.api_away, known)[0])
fx["home_ref"], fx["away_ref"] = home_ref, away_ref
fx = fx.dropna(subset=["home_ref", "away_ref"])

# =====================================================================
# 4. FEATURES: current Elo + form, and Pinnacle probabilities
# =====================================================================
s_cols = ["elo", "form_points", "form_goals_for", "form_goals_against"]
for side, col in [("home", "home_ref"), ("away", "away_ref")]:
    fx = fx.merge(
        state[["League", "team"] + s_cols].rename(
            columns={"League": "league", "team": col, **{c: f"{side}_{c}" for c in s_cols}}),
        on=["league", col], how="left")

fx["form_points_diff"] = fx["home_form_points"] - fx["away_form_points"]
fx["elo_diff"] = fx["home_elo"] + HOME_ADV - fx["away_elo"]
fx = fair_probs(fx, "pin_A", "pin_D", "pin_H")         # Pinnacle instead of Bet365

for r in fx[fx[features].isna().any(axis=1)].itertuples():
    print(f"Skipped (missing data): {r.api_home} vs {r.api_away}")
fx = fx.dropna(subset=features).reset_index(drop=True)

# Safety check: best odds more than 25% above Pinnacle = probably an error
for s in ["H", "D", "A"]:
    fx[f"best_{s}"] = fx[f"best_{s}"].where(fx[f"best_{s}"] <= fx[f"pin_{s}"] * 1.25, fx[f"pin_{s}"])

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
fx["pick_odds"] = odds[idx, pick]
fx["ev"] = ev[idx, pick]
# Safety rules (decided BEFORE seeing results, not optimised on data):
#   - EV must be positive but not crazy (huge EV = usually AI error)
#   - no long-shots (odds above 6)
#   - only matches within the next 48 hours (odds/form still fresh)
hours_to_kickoff = (fx["kickoff"] - now).dt.total_seconds() / 3600
fx["decision"] = np.where(
    (fx["ev"] > 0) & (fx["ev"] <= 0.20) & (fx["pick_odds"] <= 6.0) & (hours_to_kickoff <= 48),
    "BET", "SKIP")

print()
for r in fx.sort_values("kickoff").itertuples():
    print(f"{r.kickoff:%a %d %b %H:%M}  {r.league:<8} {r.api_home:>26} vs {r.api_away:<24} "
          f"AI: H {r.AI_H:4.0%} D {r.AI_D:4.0%} A {r.AI_A:4.0%}  "
          f"pick {r.pick} @ {r.pick_odds:.2f}  EV {r.ev:+5.1%}  -> {r.decision}")

# =====================================================================
# 6. SAVE TO MYSQL (API names for display, *_ref names for settling)
# =====================================================================
pred_sql = text("""
    INSERT INTO predictions (match_date, kickoff, league, home_team, away_team, home_ref, away_ref,
                             prob_home, prob_draw, prob_away, odds_home, odds_draw, odds_away,
                             pick, pick_odds, ev, decision)
    VALUES (:match_date, :kickoff, :league, :home_team, :away_team, :home_ref, :away_ref,
            :prob_home, :prob_draw, :prob_away, :odds_home, :odds_draw, :odds_away,
            :pick, :pick_odds, :ev, :decision) AS new
    ON DUPLICATE KEY UPDATE
        kickoff = new.kickoff,
        prob_home = new.prob_home, prob_draw = new.prob_draw, prob_away = new.prob_away,
        odds_home = new.odds_home, odds_draw = new.odds_draw, odds_away = new.odds_away,
        pick = new.pick, pick_odds = new.pick_odds, ev = new.ev, decision = new.decision
""")

bet_sql = text("""
    INSERT IGNORE INTO paper_bets (prediction_id, match_date, kickoff, league, home_team, away_team,
                                   home_ref, away_ref, pick, odds, ai_prob, ev)
    SELECT id, match_date, kickoff, league, home_team, away_team, home_ref, away_ref,
           pick, pick_odds,
           CASE pick WHEN 'H' THEN prob_home WHEN 'D' THEN prob_draw ELSE prob_away END,
           ev
    FROM predictions
    WHERE match_date = :match_date AND home_team = :home_team AND away_team = :away_team
""")

rows = [{
    "match_date": r.kickoff.date(), "kickoff": r.kickoff.to_pydatetime(),
    "league": r.league, "home_team": r.api_home, "away_team": r.api_away,
    "home_ref": r.home_ref, "away_ref": r.away_ref,
    "prob_home": round(float(r.AI_H), 4), "prob_draw": round(float(r.AI_D), 4),
    "prob_away": round(float(r.AI_A), 4),
    "odds_home": round(float(r.best_H), 2), "odds_draw": round(float(r.best_D), 2),
    "odds_away": round(float(r.best_A), 2),
    "pick": r.pick, "pick_odds": round(float(r.pick_odds), 2),
    "ev": round(float(r.ev), 4), "decision": r.decision,
} for r in fx.itertuples()]

bet_keys = [{"match_date": x["match_date"], "home_team": x["home_team"], "away_team": x["away_team"]}
            for x in rows if x["decision"] == "BET"]

engine = get_engine()
with engine.begin() as conn:
    if rows:
        conn.execute(pred_sql, rows)
    if bet_keys:
        conn.execute(bet_sql, bet_keys)
    n_pred = conn.execute(text("SELECT COUNT(*) FROM predictions")).scalar()
    n_bets = conn.execute(text("SELECT COUNT(*) FROM paper_bets")).scalar()

print(f"\nSaved to MySQL -> predictions in DB: {n_pred}   paper bets in DB: {n_bets}")