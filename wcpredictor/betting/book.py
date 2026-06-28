"""Fair odds for every betting market, derived from the scoreline matrix.

Because the Dixon-Coles matrix is the full joint distribution over (home_goals,
away_goals), every market is just a sum over the right cells — and all markets
are mutually consistent. We expose probabilities and fair (no-vig) decimal odds
for: 1X2, double chance, draw-no-bet, over/under (all lines), BTTS, team totals,
odd/even, Asian handicap, and correct score.
"""
from __future__ import annotations

import numpy as np

from .odds import fair_odds


def _grid(matrix):
    n = matrix.shape[0]
    i = np.arange(n)[:, None]
    j = np.arange(n)[None, :]
    return i, j


def result_1x2(m) -> dict:
    return {"Home": float(np.tril(m, -1).sum()),
            "Draw": float(np.trace(m)),
            "Away": float(np.triu(m, 1).sum())}


def double_chance(m) -> dict:
    r = result_1x2(m)
    return {"1X (Home/Draw)": r["Home"] + r["Draw"],
            "12 (Home/Away)": r["Home"] + r["Away"],
            "X2 (Draw/Away)": r["Draw"] + r["Away"]}


def draw_no_bet(m) -> dict:
    r = result_1x2(m)
    nd = r["Home"] + r["Away"]
    return {"Home (DNB)": r["Home"] / nd, "Away (DNB)": r["Away"] / nd}


def over_under(m, lines=(0.5, 1.5, 2.5, 3.5, 4.5)) -> dict:
    i, j = _grid(m)
    tot = i + j
    out = {}
    for L in lines:
        over = float(m[tot > L].sum())
        out[f"Over {L}"] = over
        out[f"Under {L}"] = 1 - over
    return out


def btts(m) -> dict:
    yes = float(m[1:, 1:].sum())
    return {"BTTS Yes": yes, "BTTS No": 1 - yes}


def team_totals(m, home: str, away: str, lines=(0.5, 1.5, 2.5)) -> dict:
    hg = m.sum(axis=1)  # P(home scores k)
    ag = m.sum(axis=0)
    ks = np.arange(len(hg))
    out = {}
    for L in lines:
        out[f"{home} Over {L}"] = float(hg[ks > L].sum())
        out[f"{away} Over {L}"] = float(ag[ks > L].sum())
    return out


def odd_even(m) -> dict:
    i, j = _grid(m)
    tot = i + j
    odd = float(m[(tot % 2) == 1].sum())
    return {"Odd": odd, "Even": 1 - odd}


def asian_handicap(m, line: float, side: str = "home") -> dict:
    """(p_win, p_push, p_loss, fair_odds) for a whole/half handicap line.

    side='home' means betting the home team with `line` added to their score.
    """
    i, j = _grid(m)
    margin = (i - j) + (line if side == "home" else -line)
    p_win = float(m[margin > 0].sum())
    p_push = float(m[margin == 0].sum())
    p_loss = float(m[margin < 0].sum())
    o = (1 - p_push) / p_win if p_win > 0 else float("inf")
    return {"p_win": p_win, "p_push": p_push, "p_loss": p_loss, "fair_odds": o}


def correct_score(m, top: int = 8) -> dict:
    flat = [(f"{i}-{j}", float(m[i, j])) for i in range(m.shape[0]) for j in range(m.shape[1])]
    flat.sort(key=lambda x: x[1], reverse=True)
    return dict(flat[:top])


def _with_odds(probs: dict) -> list[dict]:
    return [{"selection": k, "prob": round(v, 4), "fair_odds": round(fair_odds(v), 3)}
            for k, v in probs.items()]


def all_markets(m, home: str, away: str) -> dict[str, list[dict]]:
    """Every market as {market_name: [{selection, prob, fair_odds}, ...]}."""
    out = {
        "1X2": _with_odds({k.replace("Home", home).replace("Away", away): v
                           for k, v in result_1x2(m).items()}),
        "Double chance": _with_odds(double_chance(m)),
        "Draw no bet": _with_odds(draw_no_bet(m)),
        "Over/Under": _with_odds(over_under(m)),
        "Both teams to score": _with_odds(btts(m)),
        "Team totals": _with_odds(team_totals(m, home, away)),
        "Odd/Even total": _with_odds(odd_even(m)),
        "Correct score": _with_odds(correct_score(m)),
    }
    ah = []
    for line in [-2.5, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 2.5]:
        r = asian_handicap(m, line, "home")
        if r["p_win"] > 0:
            ah.append({"selection": f"{home} {line:+.1f}",
                       "prob": round(r["p_win"] + 0.5 * r["p_push"], 4),
                       "fair_odds": round(r["fair_odds"], 3)})
    out["Asian handicap (home)"] = ah
    return out
