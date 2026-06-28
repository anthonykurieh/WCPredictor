"""Observability — telemetry on the data, the model, and the simulation.

Surfaces the health signals you'd want before trusting a prediction: how fresh
the data is, how the model was fit, how well-converged the Monte-Carlo sim is
(standard error per team), and how confident/uncertain the predictions are in
aggregate. Pure functions returning plain dicts/frames so the UI can chart them.
"""
from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import pandas as pd

from .. import config
from ..data import fixtures, results
from ..models.dixon_coles import DixonColes, _MODEL_FILE


def _file_age_hours(p: Path) -> float | None:
    return None if not p.exists() else round((time.time() - p.stat().st_mtime) / 3600, 1)


def data_metrics() -> dict:
    df = results.load()
    played = df[df["played"]]
    if played.empty or played["date"].isna().all():
        return {"total_matches": int(len(df)), "played_matches": 0,
                "error": "no played matches in database"}
    last = played["date"].max()
    days_since = (pd.Timestamp.now().normalize() - last.normalize()).days
    by_decade = (played.assign(decade=(played["date"].dt.year // 10 * 10))
                 .groupby("decade").size())
    return {
        "total_matches": int(len(df)),
        "played_matches": int(played.shape[0]),
        "scheduled_fixtures": int((~df["played"]).sum()),
        "distinct_teams": int(pd.concat([df.home_team, df.away_team]).nunique()),
        "earliest_match": str(played["date"].min().date()),
        "latest_match": str(last.date()),
        "days_since_last_result": int(days_since),
        "cache_age_hours": _file_age_hours(config.CACHE / "international_results.csv"),
        "matches_by_decade": {int(k): int(v) for k, v in by_decade.items()},
        "wc2026_fixtures": int(len(fixtures.world_cup_2026())),
        "wc2026_teams": int(len(fixtures.teams())),
    }


def model_metrics() -> dict:
    try:
        dc = DixonColes.load()
    except FileNotFoundError:
        return {"fitted": False}
    atk = np.array(list(dc.attack.values()))
    dfc = np.array(list(dc.defence.values()))
    return {
        "fitted": True,
        "teams_rated": len(dc.teams),
        "home_advantage_logxg": round(dc.home_adv, 4),
        "home_advantage_goal_mult": round(float(np.exp(dc.home_adv)), 3),
        "intercept": round(dc.intercept, 4),
        "rho_low_score_corr": round(dc.rho, 4),
        "fitted_through": str(pd.Timestamp(dc.fitted_through).date()),
        "model_age_hours": _file_age_hours(_MODEL_FILE),
        "attack_spread_std": round(float(atk.std()), 3),
        "defence_spread_std": round(float(dfc.std()), 3),
        "training_window_years": config.TRAIN_WINDOW_YEARS,
        "half_life_days": config.HALF_LIFE_DAYS,
    }


def sim_convergence(sim_df: pd.DataFrame, iterations: int) -> pd.DataFrame:
    """Monte-Carlo standard error + 95% CI on each team's win probability.

    SE = sqrt(p(1-p)/N). Tighter intervals => more iterations needed less.
    """
    out = sim_df[["team", "p_winner"]].copy()
    p = out["p_winner"].to_numpy()
    se = np.sqrt(np.clip(p * (1 - p), 0, None) / iterations)
    out["std_error"] = se
    out["ci_low"] = np.clip(p - 1.96 * se, 0, None)
    out["ci_high"] = p + 1.96 * se
    out["rel_error_pct"] = np.where(p > 0, 100 * se / p, np.nan)
    return out


def sim_summary(sim_df: pd.DataFrame) -> dict:
    """Diversity/uncertainty of the simulated winner distribution."""
    p = sim_df["p_winner"].to_numpy()
    p = p[p > 0]
    entropy = float(-(p * np.log2(p)).sum())
    # normalise against the number of teams that actually have a winning chance
    max_entropy = float(np.log2(len(p))) if len(p) > 1 else 1.0
    # effective number of contenders (Herfindahl inverse)
    eff = float(1.0 / np.sum(sim_df["p_winner"].to_numpy() ** 2))
    return {
        "winner_entropy_bits": round(entropy, 3),
        "max_entropy_bits": round(max_entropy, 3),
        "entropy_ratio": round(entropy / max_entropy, 3),
        "effective_contenders": round(eff, 1),
        "favourite": sim_df.iloc[0]["team"],
        "favourite_prob": round(float(sim_df.iloc[0]["p_winner"]), 4),
        "probability_mass_top5": round(float(sim_df["p_winner"].head(5).sum()), 3),
    }


def prediction_health(predictor, limit: int = 72) -> pd.DataFrame:
    """Per-fixture confidence/entropy across upcoming WC2026 matches."""
    fx = fixtures.upcoming(limit)
    rows = []
    for r in fx.itertuples(index=False):
        p = np.array(predictor.predict(r.home_team, r.away_team,
                                       neutral=bool(r.neutral)).blended_1x2)
        ent = float(-(p * np.log2(np.clip(p, 1e-12, 1))).sum())
        rows.append({
            "match": f"{r.home_team} v {r.away_team}",
            "favourite_prob": float(p.max()),
            "draw_prob": float(p[1]),
            "entropy_bits": ent,
        })
    return pd.DataFrame(rows)


def sim_ablation(predictor, iterations: int = 3000, teams: list[str] | None = None,
                 seed: int = 3) -> pd.DataFrame:
    """Effect of each data point on cup odds: ablate one model component, re-sim.

    Builds variants of the goals model with a single information source removed
    (attack ratings, defence ratings, home advantage, low-score correction),
    re-runs the tournament, and reports each team's win probability per variant.
    The gap between 'Full model' and a variant is that data point's contribution.
    """
    import dataclasses

    from ..models.predict import Predictor
    from ..sim.tournament import TournamentSimulator

    dc = predictor.dc
    zero_atk = {t: 0.0 for t in dc.attack}
    zero_def = {t: 0.0 for t in dc.defence}
    variants = {
        "Full model": dc,
        "– Attack ratings": dataclasses.replace(dc, attack=zero_atk),
        "– Defence ratings": dataclasses.replace(dc, defence=zero_def),
        "– Home advantage": dataclasses.replace(dc, home_adv=0.0),
        "– Low-score corr (ρ)": dataclasses.replace(dc, rho=0.0),
    }

    frames = {}
    for label, variant_dc in variants.items():
        sim = TournamentSimulator(Predictor(variant_dc, predictor.elo))
        res = sim.run(iterations=iterations, seed=seed)
        frames[label] = res.set_index("team")["p_winner"]

    out = pd.DataFrame(frames)
    if teams:
        out = out.loc[[t for t in teams if t in out.index]]
    else:
        out = out.sort_values("Full model", ascending=False).head(12)
    return out.reset_index()


def all_metrics() -> dict:
    return {"data": data_metrics(), "model": model_metrics()}
