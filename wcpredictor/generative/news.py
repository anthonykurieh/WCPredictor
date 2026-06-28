"""News & injury ingestion — turn recent press into structured features.

Web-grounded extraction of availability/lineup signal the statistical model
can't see. The output feeds an availability adjustment: a team missing key
players gets a small downward nudge to its expected goals.
"""
from __future__ import annotations

import json
import time

from .. import config
from . import llm

_CACHE_DIR = config.CACHE / "news"
_CACHE_DIR.mkdir(exist_ok=True)
_TTL = 12 * 3600  # injury news goes stale fast

_NEWS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "team": {"type": "string"},
        "injuries": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "player": {"type": "string"},
                    "status": {"type": "string"},      # injured | doubt | suspended
                    "importance": {"type": "integer"},  # 1-10 how key the player is
                },
                "required": ["player", "status", "importance"],
            },
        },
        "morale_summary": {"type": "string"},
        "availability_score": {"type": "number"},  # 0-1, 1 = full-strength squad
    },
    "required": ["team", "injuries", "morale_summary", "availability_score"],
}


def _path(team: str):
    safe = team.lower().replace(" ", "_").replace("/", "_")
    return _CACHE_DIR / f"{safe}.json"


def team_news(team: str, refresh: bool = False) -> dict | None:
    path = _path(team)
    if path.exists() and not refresh and time.time() - path.stat().st_mtime < _TTL:
        cached = llm.read_json_cache(path)
        if cached is not None:
            return cached
    if not llm.available():
        return None
    prompt = (
        f"Search the latest football news (last 2 weeks) for the {team} men's "
        f"national team ahead of the 2026 World Cup. List confirmed injuries, "
        f"fitness doubts, and suspensions among likely squad members, rating how "
        f"important each player is (1-10). Summarise team morale/camp news. Then "
        f"give an overall availability_score from 0 to 1 where 1 means a fully "
        f"fit first-choice squad and lower means key players are missing."
    )
    try:
        data = llm.extract_json(prompt, _NEWS_SCHEMA, web_search=True)
    except Exception:
        return None
    path.write_text(json.dumps(data, indent=2))
    return data


def availability_multiplier(team: str) -> float:
    """xG multiplier from squad availability. 1.0 if unknown.

    Maps availability_score in [0,1] to a goal multiplier in ~[0.9, 1.0] so a
    depleted squad is modestly downgraded — deliberately conservative.
    """
    news = team_news(team)
    if not news:
        return 1.0
    score = news.get("availability_score")
    if score is None:
        return 1.0
    return float(0.9 + 0.1 * max(0.0, min(1.0, score)))
