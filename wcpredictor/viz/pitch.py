"""Pitch & radar visualizations (mplsoccer) — the analytics-channel look.

Shot maps (xG-sized dots), pass networks (node = avg position, edge = pass
volume), team style pizzas, and player percentile radars. All return matplotlib
figures for st.pyplot(). Uses the non-interactive Agg backend.
"""
from __future__ import annotations

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mplsoccer import PyPizza, VerticalPitch, Pitch

from ..features import advanced

_GREEN = "#1a4d3a"
_ACCENT = "#2a9d8f"
_GOAL = "#e76f51"


def shot_map(match_id: int, team: str):
    s = advanced.shots_frame(match_id)
    s = s[s["team"] == team]
    pitch = VerticalPitch(half=True, pitch_type="statsbomb", pitch_color="#0e1117",
                          line_color="#5b6770")
    fig, ax = pitch.draw(figsize=(6, 6.5))
    fig.set_facecolor("#0e1117")
    goals = s[s["shot_outcome"] == "Goal"]
    other = s[s["shot_outcome"] != "Goal"]
    pitch.scatter(other["x"], other["y"], s=other["xg"] * 900 + 40, ax=ax,
                  c=_ACCENT, edgecolors="white", alpha=0.7, label="Shot")
    pitch.scatter(goals["x"], goals["y"], s=goals["xg"] * 900 + 60, ax=ax,
                  c=_GOAL, edgecolors="white", marker="*", label="Goal")
    ax.set_title(f"{team} — shot map (size ∝ xG)  ·  total xG {s['xg'].sum():.2f}",
                 color="white", fontsize=12)
    ax.legend(loc="lower center", facecolor="#0e1117", labelcolor="white", framealpha=0)
    return fig


def pass_network(match_id: int, team: str):
    pos, counts, pairs = advanced.pass_network(match_id, team)
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#5b6770")
    fig, ax = pitch.draw(figsize=(8, 5.5))
    fig.set_facecolor("#0e1117")
    if pos.empty:
        ax.set_title("No pass data", color="white")
        return fig
    maxpair = pairs.max() if len(pairs) else 1
    for (p1, p2), c in pairs.items():
        if p1 in pos.index and p2 in pos.index:
            x1, y1 = pos.loc[p1]; x2, y2 = pos.loc[p2]
            pitch.lines(x1, y1, x2, y2, lw=0.5 + 4 * c / maxpair, color=_ACCENT,
                        alpha=0.5, ax=ax, zorder=1)
    sizes = 200 + 700 * counts.reindex(pos.index).fillna(0) / max(counts.max(), 1)
    pitch.scatter(pos["x"], pos["y"], s=sizes, color=_ACCENT, edgecolors="white",
                  ax=ax, zorder=2)
    for player, (x, y) in pos.iterrows():
        ax.text(x, y - 2.5, player.split()[-1], color="white", fontsize=7,
                ha="center", zorder=3)
    ax.set_title(f"{team} — pass network (node ∝ involvement, line ∝ pass volume)",
                 color="white", fontsize=12)
    return fig


def _percentiles(table: pd.DataFrame, params: list[str], row_mask) -> tuple[list, list]:
    vals = []
    for p in params:
        col = table[p].astype(float)
        pct = (col.rank(pct=True) * 100)
        vals.append(round(float(pct[row_mask].iloc[0]), 0))
    return vals


def team_pizza(team_table: pd.DataFrame, team: str):
    """Percentile pizza of a team's style vs the tournament field."""
    t = team_table.copy()
    t["press"] = -t["ppda"]  # invert so higher = more aggressive press
    params = ["xg", "npxg", "possession", "field_tilt", "progressive_passes",
              "passes_final_third", "press", "pressures"]
    labels = ["xG", "npxG", "Possession", "Field tilt", "Prog passes",
              "Final-3rd passes", "Press intensity", "Pressures"]
    mask = t["team"] == team
    if not mask.any():
        return None
    values = _percentiles(t, params, mask)
    baker = PyPizza(params=labels, background_color="#0e1117",
                    straight_line_color="#5b6770", last_circle_color="#5b6770",
                    other_circle_color="#5b6770", inner_circle_size=10)
    fig, ax = baker.make_pizza(
        values, figsize=(7, 7.5), color_blank_space="same",
        slice_colors=[_ACCENT] * len(params), value_colors=["white"] * len(params),
        value_bck_colors=[_GREEN] * len(params),
        kwargs_slices=dict(edgecolor="#0e1117", linewidth=1.5),
        kwargs_params=dict(color="white", fontsize=10),
        kwargs_values=dict(color="white", fontsize=10,
                           bbox=dict(edgecolor="#0e1117", facecolor=_GREEN, boxstyle="round")))
    fig.text(0.5, 0.97, f"{team} — style percentiles vs WC field", color="white",
             fontsize=13, ha="center")
    return fig


def player_pizza(player_table: pd.DataFrame, player: str, min_matches: int = 2):
    pool = player_table[player_table["matches"] >= min_matches].copy()
    params = ["xg_per_match", "shots", "prog_passes_per_match", "key_passes_per_match",
              "passes_per_match", "dribbles_per_match", "pressures_per_match",
              "ball_recoveries_per_match"]
    labels = ["xG /match", "Shots", "Prog passes", "Key passes", "Passes",
              "Dribbles", "Pressures", "Ball recov."]
    mask = pool["player"] == player
    if not mask.any():
        return None
    values = _percentiles(pool, params, mask)
    baker = PyPizza(params=labels, background_color="#0e1117",
                    straight_line_color="#5b6770", last_circle_color="#5b6770",
                    other_circle_color="#5b6770", inner_circle_size=10)
    fig, ax = baker.make_pizza(
        values, figsize=(7, 7.5), color_blank_space="same",
        slice_colors=[_GOAL] * len(params), value_colors=["white"] * len(params),
        value_bck_colors=["#8a3b2a"] * len(params),
        kwargs_slices=dict(edgecolor="#0e1117", linewidth=1.5),
        kwargs_params=dict(color="white", fontsize=10),
        kwargs_values=dict(color="white", fontsize=10,
                           bbox=dict(edgecolor="#0e1117", facecolor="#8a3b2a", boxstyle="round")))
    team = pool[mask]["team"].iloc[0]
    fig.text(0.5, 0.97, f"{player} ({team}) — percentile vs WC players", color="white",
             fontsize=12, ha="center")
    return fig


def player_heatmap(locs: pd.DataFrame, title: str):
    """Action heatmap (touches/events) on a full pitch — the classic player map."""
    pitch = Pitch(pitch_type="statsbomb", pitch_color="#0e1117", line_color="#5b6770",
                  line_zorder=2)
    fig, ax = pitch.draw(figsize=(8, 5.5))
    fig.set_facecolor("#0e1117")
    if locs is None or locs.empty:
        ax.set_title("No location data", color="white")
        return fig
    x = locs["x"].astype(float).to_numpy()
    y = locs["y"].astype(float).to_numpy()
    # smooth density + a light scatter of raw actions
    try:
        pitch.kdeplot(x, y, ax=ax, fill=True, levels=80, thresh=0.05,
                      cmap="inferno", alpha=0.85, zorder=1)
    except Exception:
        bs = pitch.bin_statistic(x, y, bins=(24, 16))
        pitch.heatmap(bs, ax=ax, cmap="inferno", zorder=1)
    pitch.scatter(x, y, s=8, color="white", alpha=0.25, ax=ax, zorder=3)
    ax.set_title(title + f"  ·  {len(locs)} actions  (attacking →)", color="white",
                 fontsize=12)
    return fig


def scatter_xg(team_table: pd.DataFrame):
    """xG vs xGA scatter — attacking vs defensive quality, classic analytics view."""
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0e1117")
    ax.set_facecolor("#0e1117")
    t = team_table
    ax.scatter(t["xg"], t["xga"], s=80, c=_ACCENT, edgecolors="white", zorder=2)
    for _, r in t.iterrows():
        ax.annotate(r["team"], (r["xg"], r["xga"]), color="white", fontsize=7,
                    xytext=(3, 3), textcoords="offset points")
    ax.axvline(t["xg"].mean(), color="#5b6770", ls="--", lw=0.8)
    ax.axhline(t["xga"].mean(), color="#5b6770", ls="--", lw=0.8)
    ax.invert_yaxis()  # lower xGA (up) = better defence
    ax.set_xlabel("xG per match (attack →)", color="white")
    ax.set_ylabel("xGA per match (← better defence)", color="white")
    ax.set_title("Team quality — xG vs xGA per match", color="white")
    ax.tick_params(colors="white")
    for s in ax.spines.values():
        s.set_color("#5b6770")
    return fig
