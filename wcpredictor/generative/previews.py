"""Generative match previews — natural-language rationale grounded in numbers.

The preview is explicitly anchored to the model's own probabilities and to the
manager/player/news context, so it explains the prediction rather than
inventing a new one. The statistical scoreline distribution remains the source
of truth; the LLM narrates it.
"""
from __future__ import annotations

from ..models.predict import Prediction
from . import context, llm, news

_SYSTEM = (
    "You are a sharp, concise football analyst writing a pre-match briefing for "
    "a World Cup prediction app. Ground every claim in the supplied model "
    "numbers and context. Do not invent statistics. Be specific and readable; "
    "no hedging filler. ~180 words."
)


def match_preview(pred: Prediction, include_context: bool = True) -> str | None:
    """Write a preview that explains `pred`, optionally folding in team context."""
    if not llm.available():
        return None
    h, d, a = pred.blended_1x2
    mk = pred.markets
    lines = [
        f"Fixture: {pred.home} vs {pred.away}"
        f"{' (neutral venue)' if mk.neutral else ''}.",
        f"Model win probabilities — {pred.home}: {h:.0%}, draw: {d:.0%}, "
        f"{pred.away}: {a:.0%}.",
        f"Expected goals — {pred.home}: {mk.exp_home_goals:.2f}, "
        f"{pred.away}: {mk.exp_away_goals:.2f}.",
        f"Most likely scoreline: {mk.top_scores[0][0]} "
        f"({mk.top_scores[0][1]:.0%}). Over 2.5 goals: "
        f"{mk.over_under['2.5']['over']:.0%}. Both teams to score: "
        f"{mk.btts_yes:.0%}.",
    ]
    if include_context:
        for team in (pred.home, pred.away):
            mp = context.manager_profile(team)
            if mp:
                ts = mp.get("tactical_setup", {})
                lines.append(
                    f"{team} ({mp.get('manager_name', 'Unknown')}): "
                    f"{ts.get('primary_formation', '?')}, "
                    f"{ts.get('style_summary', '?')}"
                )
            nw = news.team_news(team)
            if nw and nw.get("injuries"):
                inj = ", ".join(f"{i['player']} ({i['status']})"
                                for i in nw["injuries"][:3])
                lines.append(f"{team} absentees/doubts: {inj}")

    prompt = (
        "Write the match preview using these facts:\n\n" + "\n".join(lines)
        + "\n\nLead with who the model favours and why, then key tactical/team "
        "angles, then a one-line scoreline call matching the most likely score."
    )
    try:
        return llm.complete(prompt, system=_SYSTEM, effort="medium", max_tokens=1200)
    except Exception:
        return None
