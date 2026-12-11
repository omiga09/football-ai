import difflib
import unicodedata
import pandas as pd

# Known differences: (league, name in The Odds API) -> name in football-data
MANUAL = {
    ("England", "Manchester City"): "Man City",
    ("England", "Manchester United"): "Man United",
    ("England", "Newcastle United"): "Newcastle",
    ("England", "Brighton and Hove Albion"): "Brighton",
    ("England", "Nottingham Forest"): "Nott'm Forest",
    ("England", "Wolverhampton Wanderers"): "Wolves",
    ("England", "Tottenham Hotspur"): "Tottenham",
    ("England", "West Ham United"): "West Ham",
    ("England", "Leeds United"): "Leeds",
    ("England", "Ipswich Town"): "Ipswich",
    ("England", "Coventry City"): "Coventry",
    ("Germany", "Borussia Monchengladbach"): "M'gladbach",
    ("Germany", "Eintracht Frankfurt"): "Ein Frankfurt",
    ("Germany", "1. FC Köln"): "FC Koln",
    ("Germany", "Bayer Leverkusen"): "Leverkusen",
    ("Germany", "FSV Mainz 05"): "Mainz",
    ("Germany", "Borussia Dortmund"): "Dortmund",
    ("Germany", "TSG Hoffenheim"): "Hoffenheim",
    ("Germany", "VfB Stuttgart"): "Stuttgart",
    ("Germany", "SC Freiburg"): "Freiburg",
    ("Germany", "FC Schalke 04"): "Schalke 04",
    ("Germany", "Hamburger SV"): "Hamburg",
    ("Spain", "Atlético Madrid"): "Ath Madrid",
    ("Spain", "Athletic Bilbao"): "Ath Bilbao",
    ("Spain", "Real Betis"): "Betis",
    ("Spain", "Real Sociedad"): "Sociedad",
    ("Spain", "Rayo Vallecano"): "Vallecano",
    ("Spain", "Deportivo La Coruña"): "La Coruna",
    ("Spain", "Real Racing Club de Santander"): "Santander",
    ("Italy", "Inter Milan"): "Inter",
    ("Italy", "AS Roma"): "Roma",
    ("Italy", "AC Milan"): "Milan",
    ("France", "Paris Saint Germain"): "Paris SG",
    ("France", "RC Lens"): "Lens",
    ("France", "AS Monaco"): "Monaco",
}


def _clean(s):
    """Remove accents and make lowercase: 'Málaga' -> 'malaga'."""
    s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    return s.lower().replace("fc", "").replace("cf", "").strip()


def map_team(league, api_name, known_names):
    """Return (our_name, method). method = exact / manual / fuzzy / FAILED."""
    if api_name in known_names:
        return api_name, "exact"
    manual = MANUAL.get((league, api_name))
    if manual in known_names:
        return manual, "manual"
    cleaned = {_clean(n): n for n in known_names}
    hit = difflib.get_close_matches(_clean(api_name), list(cleaned), n=1, cutoff=0.6)
    if hit:
        return cleaned[hit[0]], "fuzzy"
    return None, "FAILED"


# ---------- Self-test: run this file directly to check every name ----------
if __name__ == "__main__":
    state = pd.read_csv("data/team_state.csv")
    state = state[state["last_match"] >= "2026-08-01"]          # teams playing this season
    odds = pd.read_csv("data/odds_api_latest.csv")

    print(f"{'league':<8} {'The Odds API name':<32} -> {'our name':<18} method")
    print("-" * 75)
    seen = set()
    for r in odds.itertuples():
        known = set(state.loc[state["League"] == r.league, "team"])
        for api_name in (r.api_home, r.api_away):
            if (r.league, api_name) in seen:
                continue
            seen.add((r.league, api_name))
            ours, method = map_team(r.league, api_name, known)
            print(f"{r.league:<8} {api_name:<32} -> {str(ours):<18} {method}")