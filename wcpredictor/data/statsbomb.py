"""StatsBomb open data — free, keyless event data for the men's World Cup.

This is the source the analytics community uses: full event streams (passes,
shots with xG, pressures, carries, duels) for WC 2018 & 2022. We fetch raw JSON
from the public GitHub repo and cache every file to disk so the heavy event
files are downloaded once.

Data © StatsBomb, released under their free/open licence for research & education.
https://github.com/statsbomb/open-data
"""
from __future__ import annotations

import json
import time

import pandas as pd
import requests

from .. import config

_BASE = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
_DIR = config.CACHE / "statsbomb"
_DIR.mkdir(exist_ok=True)

# competition_id 43 = FIFA World Cup (men)
WORLD_CUPS = {2022: 106, 2018: 3}
COMPETITION_ID = 43


def _cached_json(url: str, cache_name: str, ttl: float | None = None):
    path = _DIR / cache_name
    if path.exists() and (ttl is None or time.time() - path.stat().st_mtime < ttl):
        return json.loads(path.read_text())
    resp = requests.get(url, timeout=40)
    resp.raise_for_status()
    path.write_text(resp.text)
    return resp.json()


def matches(year: int = 2022) -> pd.DataFrame:
    season = WORLD_CUPS[year]
    data = _cached_json(f"{_BASE}/matches/{COMPETITION_ID}/{season}.json",
                        f"matches_{year}.json")
    rows = []
    for m in data:
        rows.append({
            "match_id": m["match_id"],
            "date": m.get("match_date"),
            "stage": m.get("competition_stage", {}).get("name"),
            "home_team": m["home_team"]["home_team_name"],
            "away_team": m["away_team"]["away_team_name"],
            "home_score": m.get("home_score"),
            "away_score": m.get("away_score"),
        })
    return pd.DataFrame(rows).sort_values("date").reset_index(drop=True)


def events(match_id: int) -> list[dict]:
    """Raw event list for a match (cached — event files are large)."""
    return _cached_json(f"{_BASE}/events/{match_id}.json", f"events_{match_id}.json")


def lineups(match_id: int) -> list[dict]:
    return _cached_json(f"{_BASE}/lineups/{match_id}.json", f"lineups_{match_id}.json")


def teams(year: int = 2022) -> list[str]:
    m = matches(year)
    return sorted(set(m["home_team"]) | set(m["away_team"]))


def team_match_ids(team: str, year: int = 2022) -> list[int]:
    m = matches(year)
    sel = m[(m["home_team"] == team) | (m["away_team"] == team)]
    return sel["match_id"].tolist()


def player_match_index(year: int = 2022) -> dict[str, list[int]]:
    """player_name -> [match_ids] for a tournament (cached; scans small lineups)."""
    path = _DIR / f"player_index_{year}.json"
    if path.exists():
        return json.loads(path.read_text())
    index: dict[str, list[int]] = {}
    for mid in matches(year)["match_id"]:
        for team in lineups(int(mid)):
            for pl in team.get("lineup", []):
                index.setdefault(pl["player_name"], []).append(int(mid))
    path.write_text(json.dumps(index))
    return index


def team_match_ids_for_player(player: str, year: int = 2022) -> list[int]:
    return player_match_index(year).get(player, [])
