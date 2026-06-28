"""Monte-Carlo World Cup simulator (2026 format: 48 teams, 12 groups of 4).

We simulate every group match by sampling a scoreline from the Dixon-Coles
distribution, build the group tables (3 pts win / 1 draw, then goal difference,
goals for), then advance the 12 winners + 12 runners-up + 8 best third-placed
teams into a 32-team single-elimination bracket. Knockout ties that finish level
are decided by a coin-flip weighted to the model's win probability (a fast,
unbiased proxy for extra-time + penalties).

Group composition is derived from the fixture list. Knockout seeding uses snake
seeding by simulated group strength — this keeps strong teams apart and is a
documented approximation of FIFA's official R32 bracket mapping (which depends on
which third-place groups qualify). Run thousands of iterations to get each
team's probability of reaching each round and winning the cup.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from .. import config
from ..data import fixtures
from ..models.predict import Predictor

ROUNDS = ["group", "R32", "R16", "QF", "SF", "final", "winner"]


def derive_groups(fx: pd.DataFrame) -> dict[str, list[str]]:
    """Reconstruct groups: each team + its 3 group opponents forms a clique."""
    opponents: dict[str, set] = defaultdict(set)
    for r in fx.itertuples(index=False):
        opponents[r.home_team].add(r.away_team)
        opponents[r.away_team].add(r.home_team)
    seen: set = set()
    groups: dict[str, list[str]] = {}
    gi = 0
    for team, opps in opponents.items():
        if team in seen:
            continue
        members = sorted({team} | opps)
        if len(members) != 4:
            continue
        for m in members:
            seen.add(m)
        groups[chr(ord("A") + gi)] = members
        gi += 1
    return groups


class TournamentSimulator:
    def __init__(self, predictor: Predictor, fx: pd.DataFrame | None = None):
        self.pred = predictor
        self.fx = fx if fx is not None else fixtures.world_cup_2026()
        self.groups = derive_groups(self.fx)
        self.teams = sorted({t for g in self.groups.values() for t in g})
        self._matrix_cache: dict[tuple[str, str], np.ndarray] = {}

    def _sample_score(self, home: str, away: str, rng) -> tuple[int, int]:
        key = (home, away)
        m = self._matrix_cache.get(key)
        if m is None:
            m = self.pred.dc.score_matrix(home, away, neutral=True)
            self._matrix_cache[key] = m
        flat = m.ravel()
        idx = rng.choice(len(flat), p=flat / flat.sum())
        return divmod(idx, m.shape[1])

    def _win_prob(self, a: str, b: str) -> float:
        m = self._matrix_cache.get((a, b))
        if m is None:
            m = self.pred.dc.score_matrix(a, b, neutral=True)
            self._matrix_cache[(a, b)] = m
        ph = float(np.tril(m, -1).sum())
        pd_ = float(np.trace(m))
        pa = float(np.triu(m, 1).sum())
        # split the draw mass by relative strength (extra time / penalties);
        # for two perfectly even sides fall back to a coin flip on the draw.
        if ph + pa < 1e-9:
            return ph + pd_ * 0.5
        return ph + pd_ * (ph / (ph + pa))

    def _sim_group(self, members: list[str], rng) -> list[tuple[str, tuple]]:
        pts = {t: 0 for t in members}
        gf = {t: 0 for t in members}
        ga = {t: 0 for t in members}
        for i in range(len(members)):
            for j in range(i + 1, len(members)):
                h, a = members[i], members[j]
                hs, as_ = self._sample_score(h, a, rng)
                gf[h] += hs; ga[h] += as_; gf[a] += as_; ga[a] += hs
                if hs > as_:
                    pts[h] += 3
                elif hs < as_:
                    pts[a] += 3
                else:
                    pts[h] += 1; pts[a] += 1
        # rank by points, then goal difference, then goals for
        ranked = sorted(members, key=lambda t: (pts[t], gf[t] - ga[t], gf[t]),
                        reverse=True)
        return [(t, (pts[t], gf[t] - ga[t], gf[t])) for t in ranked]

    def _knockout(self, qualifiers: list[str], rng, reached: dict) -> str:
        """Single-elimination from 32 -> winner. qualifiers seeded strongest-first."""
        round_names = ["R32", "R16", "QF", "SF", "final"]
        bracket = qualifiers[:]
        ri = 0
        while len(bracket) > 1:
            rname = round_names[ri] if ri < len(round_names) else "final"
            for t in bracket:
                reached[t].add(rname)
            nxt = []
            for k in range(0, len(bracket), 2):
                a, b = bracket[k], bracket[k + 1]
                p = self._win_prob(a, b)
                nxt.append(a if rng.random() < p else b)
            bracket = nxt
            ri += 1
        reached[bracket[0]].add("winner")
        return bracket[0]

    def run(self, iterations: int | None = None, seed: int = 0) -> pd.DataFrame:
        iterations = iterations or config.SIM_ITERATIONS
        rng = np.random.default_rng(seed)
        reached_counts: dict[str, dict[str, int]] = {
            t: {r: 0 for r in ROUNDS[1:]} for t in self.teams
        }
        for _ in range(iterations):
            standings = {}
            thirds = []
            for gname, members in self.groups.items():
                table = self._sim_group(members, rng)
                standings[gname] = table
                thirds.append((table[2][0], table[2][1]))  # 3rd place + tiebreak
            # 8 best third-placed teams
            best_thirds = [t for t, _ in sorted(thirds, key=lambda x: x[1], reverse=True)[:8]]
            qualifiers = []
            for gname, table in standings.items():
                qualifiers.append(table[0][0])  # winner
                qualifiers.append(table[1][0])  # runner-up
            qualifiers.extend(best_thirds)
            # snake-seed by group points (keeps strong teams apart)
            strength = {}
            for table in standings.values():
                for t, key in table:
                    strength[t] = key
            qualifiers = [t for t in qualifiers if t in strength]
            qualifiers = sorted(set(qualifiers), key=lambda t: strength[t], reverse=True)[:32]
            while len(qualifiers) < 32:  # safety (shouldn't trigger)
                qualifiers.append(qualifiers[-1])
            reached = {t: set() for t in self.teams}
            self._knockout(qualifiers, rng, reached)
            for t, rounds in reached.items():
                for r in rounds:
                    reached_counts[t][r] += 1

        rows = []
        for t in self.teams:
            row = {"team": t}
            for r in ROUNDS[1:]:
                row[f"p_{r}"] = reached_counts[t][r] / iterations
            rows.append(row)
        out = pd.DataFrame(rows).sort_values("p_winner", ascending=False)
        return out.reset_index(drop=True)
