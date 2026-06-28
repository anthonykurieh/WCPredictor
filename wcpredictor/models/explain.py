"""Prediction attribution — the effect of each data point.

Dixon-Coles is log-linear, so a prediction's expected goals decompose *exactly*
into additive contributions in log-space:

    log(xG_home) = intercept + home_adv + attack[home] - defence[away]
                   + weather + availability

Each term is one "data point's" effect, so we can show a waterfall from the
league-average baseline to the final xG. We also expose the Elo vs Dixon-Coles
split that produces the blended 1X2, and an Elo decomposition (rating gap +
home advantage). This is genuine attribution, not a post-hoc approximation.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from .predict import DEFAULT_ELO_WEIGHT, Predictor, _elo_1x2


@dataclass
class Contribution:
    name: str
    log_effect: float       # additive contribution in log-goal space
    multiplier: float       # exp(log_effect) — multiplicative effect on xG


def _components(dc, side_team, opp_team, *, is_home, neutral,
                avail_mult) -> list[Contribution]:
    comps = [Contribution("Baseline (avg match)", dc.intercept, math.exp(dc.intercept))]
    if is_home and not neutral:
        comps.append(Contribution("Home advantage", dc.home_adv, math.exp(dc.home_adv)))
    a = dc.attack.get(side_team, 0.0)
    comps.append(Contribution(f"{side_team} attack", a, math.exp(a)))
    d_opp = dc.defence.get(opp_team, 0.0)
    comps.append(Contribution(f"{opp_team} defence", -d_opp, math.exp(-d_opp)))
    # All signal effects (weather/heat, altitude, travel, surface, form, injuries)
    # arrive bundled in the per-side xG multiplier.
    av = math.log(avail_mult) if avail_mult != 1.0 else 0.0
    if av != 0.0:
        comps.append(Contribution("Signal adjustments", av, math.exp(av)))
    return comps


def decompose(predictor: Predictor, home: str, away: str, neutral: bool = True,
              home_xg_mult: float = 1.0, away_xg_mult: float = 1.0) -> dict:
    """Full additive attribution for a single match prediction."""
    dc = predictor.dc

    home_comps = _components(dc, home, away, is_home=True, neutral=neutral,
                             avail_mult=home_xg_mult)
    away_comps = _components(dc, away, home, is_home=False, neutral=neutral,
                             avail_mult=away_xg_mult)

    # Blend attribution: how DC and Elo combine into the final 1X2.
    pred = predictor.predict(home, away, neutral, home_xg_mult, away_xg_mult)
    dc_p = (pred.markets.prob_home, pred.markets.prob_draw, pred.markets.prob_away)
    elo_p = pred.elo_1x2
    w_dc = predictor.dc_weight

    # Elo decomposition.
    ha = 0.0 if neutral else 65.0
    home_elo = predictor.elo.get(home)
    away_elo = predictor.elo.get(away)
    elo_diff = (home_elo + ha) - away_elo

    return {
        "home_team": home, "away_team": away, "neutral": neutral,
        # The waterfall's xG is the product of its own bars (the log-linear mean
        # before the DC low-score correction reshapes the distribution), so the
        # bars are internally consistent. pred.markets.exp_*_goals is the true
        # matrix moment and may differ by the small DC-correction amount.
        "home": {
            "components": [c.__dict__ for c in home_comps],
            "log_xg": sum(c.log_effect for c in home_comps),
            "xg": math.exp(sum(c.log_effect for c in home_comps)),
        },
        "away": {
            "components": [c.__dict__ for c in away_comps],
            "log_xg": sum(c.log_effect for c in away_comps),
            "xg": math.exp(sum(c.log_effect for c in away_comps)),
        },
        "blend": {
            "dc_weight": w_dc, "elo_weight": 1 - w_dc,
            "dc_1x2": dc_p, "elo_1x2": elo_p, "blended_1x2": pred.blended_1x2,
        },
        "elo": {
            "home_elo": round(home_elo, 1), "away_elo": round(away_elo, 1),
            "home_field_pts": ha, "diff": round(elo_diff, 1),
            "expected_home": predictor.elo.expected(home, away, neutral),
        },
    }


def sensitivity(predictor: Predictor, home: str, away: str,
                neutral: bool = True) -> list[dict]:
    """One-at-a-time ablation: how the home win prob moves when each lever flips.

    Each row isolates one data point's effect on P(home win) by removing/altering
    it and re-predicting — a model-agnostic complement to the additive waterfall.
    """
    base = predictor.predict(home, away, neutral).blended_1x2[0]
    rows = [{"factor": "Full model", "p_home": base, "delta": 0.0}]

    scenarios = {
        "Remove home advantage": dict(neutral=True),
        "Played at home venue": dict(neutral=False),
        "Elo only (ignore form/scores)": dict(_dc_weight=0.0),
        "Dixon-Coles only (ignore Elo)": dict(_dc_weight=1.0),
        "Home squad depleted (-15% xG)": dict(home_xg_mult=0.85),
        "Away squad depleted (-15% xG)": dict(away_xg_mult=0.85),
    }
    for label, kw in scenarios.items():
        dcw = kw.pop("_dc_weight", None)
        p = _predict_with(predictor, home, away, neutral, dcw, kw)
        rows.append({"factor": label, "p_home": p, "delta": p - base})
    return rows


def _predict_with(predictor, home, away, neutral, dc_weight, kwargs):
    if dc_weight is not None:
        tmp = Predictor(predictor.dc, predictor.elo, dc_weight=dc_weight)
        return tmp.predict(home, away, neutral=neutral).blended_1x2[0]
    n = kwargs.pop("neutral", neutral)
    return predictor.predict(home, away, neutral=n, **kwargs).blended_1x2[0]
