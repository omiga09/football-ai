import os
import pandas as pd
import requests
from dotenv import load_dotenv

load_dotenv()
API_KEY = os.getenv("ODDS_API_KEY")

SPORTS = {
    "soccer_epl": "England",
    "soccer_spain_la_liga": "Spain",
    "soccer_germany_bundesliga": "Germany",
    "soccer_italy_serie_a": "Italy",
    "soccer_france_ligue_one": "France",
}
EXCHANGES = ("betfair_ex", "matchbook", "smarkets")   # not normal bookmakers

rows = []
remaining = None
for sport, league in SPORTS.items():
    r = requests.get(
        f"https://api.the-odds-api.com/v4/sports/{sport}/odds",
        params={"apiKey": API_KEY, "regions": "uk,eu", "markets": "h2h", "oddsFormat": "decimal"},
        timeout=30,
    )
    if r.status_code != 200:
        print(f"ERROR {league}: {r.status_code} {r.text[:200]}")
        continue
    remaining = r.headers.get("x-requests-remaining")

    for ev in r.json():
        home, away = ev["home_team"], ev["away_team"]
        best = {"H": 0.0, "D": 0.0, "A": 0.0}
        pin = None
        n_books = 0
        for bk in ev["bookmakers"]:
            if bk["key"].startswith(EXCHANGES):
                continue
            for m in bk["markets"]:
                if m["key"] != "h2h":
                    continue
                prices = {o["name"]: o["price"] for o in m["outcomes"]}
                h, d, a = prices.get(home), prices.get("Draw"), prices.get(away)
                if None in (h, d, a):
                    continue
                n_books += 1
                best["H"], best["D"], best["A"] = max(best["H"], h), max(best["D"], d), max(best["A"], a)
                if bk["key"] == "pinnacle":
                    pin = (h, d, a)

        if pin is None:
            print(f"No Pinnacle odds, skipped: {home} vs {away}")
            continue

        rows.append({
            "commence_time": ev["commence_time"], "league": league,
            "api_home": home, "api_away": away, "bookmakers": n_books,
            "pin_H": pin[0], "pin_D": pin[1], "pin_A": pin[2],
            "best_H": best["H"], "best_D": best["D"], "best_A": best["A"],
        })

df = pd.DataFrame(rows).sort_values("commence_time")
os.makedirs("data", exist_ok=True)
df.to_csv("data/odds_api_latest.csv", index=False)

print(f"Matches saved: {len(df)}  ->  data/odds_api_latest.csv")
print(f"API credits remaining: {remaining}")