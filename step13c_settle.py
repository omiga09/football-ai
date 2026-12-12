import os
import requests
from dotenv import load_dotenv
from sqlalchemy import text
from db import get_engine

load_dotenv()
API_KEY = os.getenv("ODDS_API_KEY")

SPORT_OF = {
    "England": "soccer_epl",
    "Spain": "soccer_spain_la_liga",
    "Germany": "soccer_germany_bundesliga",
    "Italy": "soccer_italy_serie_a",
    "France": "soccer_france_ligue_one",
}

engine = get_engine()

# ---------- 1. Pending bets whose match started more than 2 hours ago ----------
with engine.connect() as conn:
    pending = conn.execute(text("""
        SELECT id, league, home_team, away_team, pick, odds, stake
        FROM paper_bets
        WHERE result = 'PENDING' AND kickoff < NOW() - INTERVAL 2 HOUR
    """)).mappings().all()

if not pending:
    print("No finished matches to settle right now.")
    raise SystemExit

print(f"Bets waiting for a result: {len(pending)}")

# ---------- 2. Get final scores from The Odds API (last 3 days) ----------
scores = {}
remaining = None
for league in sorted({b["league"] for b in pending}):
    sport = SPORT_OF.get(league)
    if sport is None:
        print(f"No sport key for {league}, skipped")
        continue
    r = requests.get(f"https://api.the-odds-api.com/v4/sports/{sport}/scores",
                     params={"apiKey": API_KEY, "daysFrom": 3}, timeout=30)
    if r.status_code != 200:
        print(f"ERROR {league}: {r.status_code} {r.text[:200]}")
        continue
    remaining = r.headers.get("x-requests-remaining")

    for ev in r.json():
        if not ev.get("completed") or not ev.get("scores"):
            continue
        s = {x["name"]: int(x["score"]) for x in ev["scores"]}
        hg, ag = s.get(ev["home_team"]), s.get(ev["away_team"])
        if hg is not None and ag is not None:
            scores[(ev["home_team"], ev["away_team"])] = (hg, ag)

# ---------- 3. Decide WON / LOST ----------
updates = []
print()
for b in pending:
    sc = scores.get((b["home_team"], b["away_team"]))
    if sc is None:
        print(f"  No final score yet: {b['home_team']} vs {b['away_team']}")
        continue
    hg, ag = sc
    ftr = "H" if hg > ag else "A" if ag > hg else "D"
    won = b["pick"] == ftr
    stake, odds = float(b["stake"]), float(b["odds"])
    profit = round((odds - 1) * stake if won else -stake, 2)
    updates.append({"id": b["id"], "result": "WON" if won else "LOST", "profit": profit})
    print(f"  {b['home_team']} {hg}-{ag} {b['away_team']:<22} pick {b['pick']} @ {odds:.2f}  "
          f"-> {'WON ✅' if won else 'LOST ❌'}  {profit:+.2f}")

# ---------- 4. Save to MySQL ----------
if updates:
    with engine.begin() as conn:
        conn.execute(text("""
            UPDATE paper_bets
            SET result = :result, profit = :profit, settled_at = NOW()
            WHERE id = :id AND result = 'PENDING'
        """), updates)

with engine.connect() as conn:
    row = conn.execute(text("""
        SELECT COUNT(*) AS n, SUM(result = 'WON') AS won, SUM(profit) AS profit, SUM(stake) AS staked
        FROM paper_bets WHERE result IN ('WON', 'LOST')
    """)).mappings().one()

print(f"\nSettled now: {len(updates)}")
if row["n"]:
    print(f"ALL SETTLED BETS: {row['n']}   won: {int(row['won'])}   "
          f"profit: {float(row['profit']):+.2f} units   ROI: {float(row['profit']) / float(row['staked']):+.1%}")
print(f"API credits remaining: {remaining}")