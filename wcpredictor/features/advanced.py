"""Advanced football metrics from StatsBomb event data.

The analytics-channel toolkit, computed from first principles:

  - xG / xGA / npxG     expected goals for & against (penalties stripped)
  - PPDA                passes allowed per defensive action — the pressing metric
  - field tilt          share of final-third passes (territorial dominance)
  - possession          pass-share proxy
  - progressive passes  completed passes moving the ball >=10y toward goal
  - passes into final third, pressures, shots, shots on target

StatsBomb records all locations in one 120x80 frame, so we first normalise every
team to attack toward x=120 (per period, inferred from shot direction). Zone-based
metrics (PPDA, field tilt) are then computed in that consistent frame.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..data import statsbomb

GOAL = np.array([120.0, 40.0])
# Classic PPDA denominator (Trainor): tackles, interceptions, fouls, challenges.
# StatsBomb "Pressure" is tracked separately as its own pressing-volume metric.
_DEF_ACTIONS = {"Duel", "Interception", "Foul Committed", "Block"}
_SOT = {"Goal", "Saved", "Saved To Post", "Saved Off Target"}


# --- event frame ---------------------------------------------------------
def events_df(match_id: int) -> pd.DataFrame:
    rows = []
    for e in statsbomb.events(match_id):
        loc = e.get("location") or [None, None]
        row = {"team": e["team"]["name"], "type": e["type"]["name"],
               "player": (e.get("player") or {}).get("name"),
               "position": (e.get("position") or {}).get("name"),
               "period": e.get("period"), "x": loc[0], "y": loc[1],
               "end_x": None, "end_y": None}
        if (p := e.get("pass")):
            el = p.get("end_location") or [None, None]
            row.update(end_x=el[0], end_y=el[1],
                       pass_complete="outcome" not in p,
                       shot_assist=bool(p.get("shot_assist")),
                       goal_assist=bool(p.get("goal_assist")))
        if (s := e.get("shot")):
            row.update(xg=s.get("statsbomb_xg", 0.0),
                       shot_outcome=s.get("outcome", {}).get("name"),
                       shot_type=s.get("type", {}).get("name"))
        if (d := e.get("dribble")):
            row["dribble_complete"] = d.get("outcome", {}).get("name") == "Complete"
        rows.append(row)
    df = pd.DataFrame(rows)
    # Drop penalty-shootout events (period 5) — not open-play expected goals.
    df = df[df["period"] != 5].reset_index(drop=True)
    return _orient(df)


def _orient(df: pd.DataFrame) -> pd.DataFrame:
    """Flip coordinates so every team attacks toward x=120 in every period."""
    direction = {}
    shots = df[df["type"] == "Shot"].dropna(subset=["x"])
    for (team, period), g in shots.groupby(["team", "period"]):
        direction[(team, period)] = 1 if g["x"].mean() > 60 else -1
    # teams/periods without shots: infer from pass progression
    for (team, period), g in df.groupby(["team", "period"]):
        if (team, period) in direction:
            continue
        passes = g.dropna(subset=["x", "end_x"])
        d = 1
        if len(passes):
            d = 1 if (passes["end_x"] - passes["x"]).mean() >= 0 else -1
        direction[(team, period)] = d

    keys = list(zip(df["team"], df["period"]))
    flip = np.array([direction.get(k, 1) == -1 for k in keys])
    for col, span in [("x", 120), ("end_x", 120), ("y", 80), ("end_y", 80)]:
        vals = df[col].to_numpy(dtype=float)
        df[col] = np.where(flip & ~np.isnan(vals), span - vals, vals)
    return df


# --- team metrics --------------------------------------------------------
def team_match_metrics(match_id: int) -> dict[str, dict]:
    df = events_df(match_id)
    teams = [t for t in df["team"].dropna().unique()]
    if len(teams) != 2:
        return {}
    out = {}
    passes = df[df["type"] == "Pass"]
    total_passes = len(passes)
    ft_counts = {t: ((passes["team"] == t) & (passes["x"] > 80)).sum() for t in teams}
    ft_total = sum(ft_counts.values()) or 1

    for t in teams:
        opp = teams[1] if t == teams[0] else teams[0]
        tp = passes[passes["team"] == t]
        shots_t = df[(df["type"] == "Shot") & (df["team"] == t)]
        shots_o = df[(df["type"] == "Shot") & (df["team"] == opp)]

        # PPDA (Trainor): opponent passes in their own 60% / our defensive actions
        # in that same physical zone. After _orient() BOTH teams attack toward
        # x=120 in their own frame, so the frames are mirrored: opp passes at
        # x<=72 (their build-up 60%) and our actions at x>=48 cover the IDENTICAL
        # physical region — 48 in our frame and 72 in the opponent's both map to
        # 72 m from the opponent goal (120-48 == 72). Numerator and denominator
        # are the same zone; this is the standard definition, not an overlap.
        opp_passes_buildup = ((passes["team"] == opp) & (passes["x"] <= 72)).sum()
        our_def = ((df["team"] == t) & (df["type"].isin(_DEF_ACTIONS)) & (df["x"] >= 48)).sum()
        ppda = opp_passes_buildup / our_def if our_def else np.nan

        comp = tp[tp["pass_complete"] == True]  # noqa: E712
        prog = _progressive(comp)
        npxg = shots_t[shots_t.get("shot_type") != "Penalty"]["xg"].sum() if "xg" in shots_t else 0.0

        out[t] = {
            "opponent": opp,
            "xg": float(shots_t["xg"].sum()) if "xg" in shots_t else 0.0,
            "xga": float(shots_o["xg"].sum()) if "xg" in shots_o else 0.0,
            "npxg": float(npxg),
            "shots": int(len(shots_t)),
            "shots_on_target": int(shots_t["shot_outcome"].isin(_SOT).sum()) if "shot_outcome" in shots_t else 0,
            "passes": int(len(tp)),
            "pass_pct": float(100 * comp.shape[0] / len(tp)) if len(tp) else 0.0,
            "possession": float(100 * len(tp) / total_passes) if total_passes else 0.0,
            "ppda": float(ppda),
            "progressive_passes": int(prog),
            "passes_final_third": int(((comp["end_x"] > 80)).sum()),
            "field_tilt": float(100 * ft_counts[t] / ft_total),
            "pressures": int(((df["team"] == t) & (df["type"] == "Pressure")).sum()),
        }
    return out


def _progressive(comp: pd.DataFrame) -> int:
    if comp.empty:
        return 0
    start = np.c_[comp["x"].to_numpy(float), comp["y"].to_numpy(float)]
    end = np.c_[comp["end_x"].to_numpy(float), comp["end_y"].to_numpy(float)]
    d0 = np.linalg.norm(start - GOAL, axis=1)
    d1 = np.linalg.norm(end - GOAL, axis=1)
    return int(np.sum((d0 - d1) >= 10))


def tournament_team_table(year: int = 2022, progress=None) -> pd.DataFrame:
    """Per-team tournament averages across all of a team's matches (cached)."""
    cache = statsbomb._DIR / f"team_table_{year}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    mids = statsbomb.matches(year)["match_id"].tolist()
    acc: dict[str, list] = {}
    for i, mid in enumerate(mids):
        if progress:
            progress(i + 1, len(mids))
        for team, m in team_match_metrics(mid).items():
            acc.setdefault(team, []).append(m)
    rows = []
    for team, ms in acc.items():
        d = pd.DataFrame(ms)
        rows.append({"team": team, "matches": len(ms),
                     **{c: round(float(d[c].mean()), 3)
                        for c in d.columns if c != "opponent"}})
    table = pd.DataFrame(rows).sort_values("xg", ascending=False).reset_index(drop=True)
    table.to_parquet(cache)
    return table


# --- player metrics ------------------------------------------------------
def player_table(year: int = 2022, progress=None) -> pd.DataFrame:
    cache = statsbomb._DIR / f"player_table_{year}.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    mids = statsbomb.matches(year)["match_id"].tolist()
    acc: dict[str, dict] = {}
    for i, mid in enumerate(mids):
        if progress:
            progress(i + 1, len(mids))
        df = events_df(mid)
        for player, g in df.dropna(subset=["player"]).groupby("player"):
            a = acc.setdefault(player, {"player": player, "team": g["team"].iloc[0],
                                        "matches": set()})
            a["matches"].add(mid)
            shots = g[g["type"] == "Shot"]
            passes = g[g["type"] == "Pass"]
            comp = passes[passes.get("pass_complete") == True]  # noqa: E712
            a["xg"] = a.get("xg", 0.0) + (shots["xg"].sum() if "xg" in shots else 0.0)
            a["goals"] = a.get("goals", 0) + (shots["shot_outcome"] == "Goal").sum() if "shot_outcome" in shots else a.get("goals", 0)
            a["shots"] = a.get("shots", 0) + len(shots)
            a["passes"] = a.get("passes", 0) + len(passes)
            a["prog_passes"] = a.get("prog_passes", 0) + _progressive(comp)
            a["key_passes"] = a.get("key_passes", 0) + (passes.get("shot_assist") == True).sum()
            a["assists"] = a.get("assists", 0) + (passes.get("goal_assist") == True).sum()
            a["pressures"] = a.get("pressures", 0) + (g["type"] == "Pressure").sum()
            a["ball_recoveries"] = a.get("ball_recoveries", 0) + (g["type"] == "Ball Recovery").sum()
            a["interceptions"] = a.get("interceptions", 0) + (g["type"] == "Interception").sum()
            a["dribbles"] = a.get("dribbles", 0) + (g.get("dribble_complete") == True).sum()
    rows = []
    for player, a in acc.items():
        n = len(a["matches"])
        if n == 0:
            continue
        rows.append({"player": player, "team": a["team"], "matches": n,
                     "xg": round(a.get("xg", 0.0), 2), "goals": int(a.get("goals", 0)),
                     "shots": int(a.get("shots", 0)),
                     "xg_per_match": round(a.get("xg", 0.0) / n, 3),
                     "passes_per_match": round(a.get("passes", 0) / n, 1),
                     "prog_passes_per_match": round(a.get("prog_passes", 0) / n, 2),
                     "key_passes_per_match": round(a.get("key_passes", 0) / n, 2),
                     "assists": int(a.get("assists", 0)),
                     "pressures_per_match": round(a.get("pressures", 0) / n, 1),
                     "ball_recoveries_per_match": round(a.get("ball_recoveries", 0) / n, 1),
                     "dribbles_per_match": round(a.get("dribbles", 0) / n, 2)})
    table = pd.DataFrame(rows).sort_values("xg", ascending=False).reset_index(drop=True)
    table.to_parquet(cache)
    return table


# --- viz data helpers ----------------------------------------------------
def shots_frame(match_id: int) -> pd.DataFrame:
    df = events_df(match_id)
    s = df[df["type"] == "Shot"].copy()
    return s[["team", "player", "x", "y", "xg", "shot_outcome"]].dropna(subset=["x"])


def located_events(match_id: int, player: str | None = None) -> pd.DataFrame:
    df = events_df(match_id).dropna(subset=["x", "y"])
    if player:
        df = df[df["player"] == player]
    return df[["x", "y", "type", "player"]]


def player_locations(player: str, year: int = 2022) -> pd.DataFrame:
    """All located actions for a player across a whole World Cup (for heatmaps)."""
    mids = statsbomb.team_match_ids_for_player(player, year)
    frames = [located_events(mid, player) for mid in mids]
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=["x", "y"])


def pass_network(match_id: int, team: str):
    """Average player positions + pass-pair counts for a team's first XI period."""
    df = events_df(match_id)
    passes = df[(df["type"] == "Pass") & (df["team"] == team) &
                (df.get("pass_complete") == True)].copy()  # noqa: E712
    # recipient names aren't in events_df, so read them from the raw events once
    recs = []
    for e in statsbomb.events(match_id):
        if e["type"]["name"] == "Pass" and e["team"]["name"] == team:
            p = e["pass"]
            if "outcome" not in p and p.get("recipient"):
                recs.append((e["player"]["name"], p["recipient"]["name"]))
    pos = (passes.dropna(subset=["player"]).groupby("player")[["x", "y"]].mean())
    counts = passes.groupby("player").size()
    pairs = pd.Series(recs).value_counts() if recs else pd.Series(dtype=int)
    return pos, counts, pairs
