"""Manager and player context (web-grounded, cached).

Per user request, this enriches predictions with qualitative signal the
statistical model can't see:
  - Manager tactical setup (formation, pressing, build-up style)
  - Manager background: education, playing career, coaching come-up
  - Key player histories (career arc, role, current form/availability)

These are surfaced in match previews and can be distilled into a few soft
numeric features (pressing intensity, tactical flexibility) that nudge the
model. Everything is cached to disk so we don't re-pay for the same team.
"""
from __future__ import annotations

import json

from .. import config
from . import llm

_CACHE_DIR = config.CACHE / "context"
_CACHE_DIR.mkdir(exist_ok=True)

_MANAGER_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "manager_name": {"type": "string"},
        "background": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "education": {"type": "string"},
                "playing_career": {"type": "string"},
                "coaching_come_up": {"type": "string"},
            },
            "required": ["education", "playing_career", "coaching_come_up"],
        },
        "tactical_setup": {
            "type": "object",
            "additionalProperties": False,
            "properties": {
                "primary_formation": {"type": "string"},
                "style_summary": {"type": "string"},
                "pressing_intensity": {"type": "integer"},     # 1-10
                "build_up": {"type": "string"},                # short | mixed | direct
                "tactical_flexibility": {"type": "integer"},   # 1-10
                "defensive_line": {"type": "string"},          # high | medium | low
            },
            "required": ["primary_formation", "style_summary", "pressing_intensity",
                         "build_up", "tactical_flexibility", "defensive_line"],
        },
    },
    "required": ["manager_name", "background", "tactical_setup"],
}

_PLAYERS_SCHEMA = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "players": {
            "type": "array",
            "items": {
                "type": "object",
                "additionalProperties": False,
                "properties": {
                    "name": {"type": "string"},
                    "position": {"type": "string"},
                    "club": {"type": "string"},
                    "role": {"type": "string"},          # talisman, anchor, etc.
                    "career_arc": {"type": "string"},
                    "current_form": {"type": "string"},
                    "availability": {"type": "string"},  # available | doubt | injured | suspended
                },
                "required": ["name", "position", "club", "role",
                             "career_arc", "current_form", "availability"],
            },
        }
    },
    "required": ["players"],
}


def _cache_path(team: str, kind: str):
    safe = team.lower().replace(" ", "_").replace("/", "_")
    return _CACHE_DIR / f"{kind}_{safe}.json"


def manager_profile(team: str, refresh: bool = False) -> dict | None:
    """Tactical profile + background for a team's current manager."""
    path = _cache_path(team, "manager")
    if path.exists() and not refresh:
        cached = llm.read_json_cache(path)
        if cached is not None:
            return cached
    if not llm.available():
        return None
    prompt = (
        f"Research the current head coach of the {team} men's national football "
        f"team as of the 2026 World Cup. Find: their education, their playing "
        f"career, how they came up as a manager, and their tactical setup with "
        f"this team (usual formation, pressing intensity, build-up style, how "
        f"flexible they are tactically, and how high their defensive line sits). "
        f"Rate pressing_intensity and tactical_flexibility 1-10."
    )
    try:
        data = llm.extract_json(prompt, _MANAGER_SCHEMA, web_search=True)
    except Exception:
        return None
    path.write_text(json.dumps(data, indent=2))
    return data


def key_players(team: str, n: int = 5, refresh: bool = False) -> dict | None:
    """Histories and current status of a team's most important players."""
    path = _cache_path(team, "players")
    if path.exists() and not refresh:
        cached = llm.read_json_cache(path)
        if cached is not None:
            return cached
    if not llm.available():
        return None
    prompt = (
        f"Identify the {n} most important players in the current {team} men's "
        f"national football squad for the 2026 World Cup. For each, give their "
        f"position, current club, their role in the team, a short career arc, "
        f"their recent form, and their availability (available / doubt / injured "
        f"/ suspended) based on the latest news."
    )
    try:
        data = llm.extract_json(prompt, _PLAYERS_SCHEMA, web_search=True)
    except Exception:
        return None
    path.write_text(json.dumps(data, indent=2))
    return data


def tactical_features(team: str) -> dict:
    """Soft numeric features derived from the manager profile (model nudges)."""
    prof = manager_profile(team)
    if not prof:
        return {}
    ts = prof.get("tactical_setup", {})
    return {
        "pressing_intensity": ts.get("pressing_intensity"),
        "tactical_flexibility": ts.get("tactical_flexibility"),
        "defensive_line": ts.get("defensive_line"),
        "formation": ts.get("primary_formation"),
    }
