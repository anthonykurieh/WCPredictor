"""Build pipeline / CLI entry point.

  python -m wcpredictor.pipeline build      # download data, fit + cache models
  python -m wcpredictor.pipeline sim [N]     # run tournament sim (cached to disk)
  python -m wcpredictor.pipeline backtest    # holdout evaluation
  python -m wcpredictor.pipeline predict A B  # one-off match prediction
"""
from __future__ import annotations

import json
import sys

import pandas as pd

from . import config
from .data import results
from .features import elo as elo_mod
from .models import dixon_coles
from .models.predict import Predictor

_SIM_CACHE = config.CACHE / "tournament_sim.parquet"


def build() -> None:
    print("Downloading latest international results...")
    df = results.load(force_download=True)
    print(f"  {df['played'].sum():,} played matches; "
          f"{(~df['played']).sum():,} scheduled fixtures.")
    print("Fitting Dixon-Coles (weighted MLE)...")
    dc = dixon_coles.fit(df)
    dc.save()
    print(f"  saved -> {dixon_coles._MODEL_FILE}")
    print(f"  home_adv={dc.home_adv:.3f} intercept={dc.intercept:.3f} "
          f"rho={dc.rho:.3f} teams={len(dc.teams)}")
    print("Training ML classifiers (GBM / RandomForest / LogisticRegression)...")
    from .models import ml_models
    ml = ml_models.train(df)
    ml.save()
    for name, m in ml.train_metrics.items():
        print(f"  {name:20s} train log-loss={m['train_log_loss']:.3f} "
              f"acc={m['train_accuracy']:.3f}")
    print("Done. Run `sim` next.")


def advanced() -> None:
    """Precompute StatsBomb advanced-metric tables for a World Cup (default 2022)."""
    from .features import advanced as adv
    year = int(sys.argv[2]) if len(sys.argv) > 2 else 2022
    print(f"Computing advanced metrics for WC{year} (fetches ~64 event files once)...")

    def prog(i, n):
        print(f"\r  match {i}/{n}", end="", flush=True)

    tt = adv.tournament_team_table(year, progress=prog)
    print(f"\n  team table: {len(tt)} teams")
    pt = adv.player_table(year, progress=prog)
    print(f"\n  player table: {len(pt)} players")
    print(tt.head(8)[["team", "xg", "xga", "possession", "ppda", "field_tilt"]]
          .to_string(index=False))


def compare() -> None:
    from .eval import model_compare
    cutoff = sys.argv[2] if len(sys.argv) > 2 else "2022-06-01"
    print(f"Comparing all models on holdout (cutoff {cutoff})...")
    out = model_compare.run(cutoff=cutoff)
    print(f"\n{out['n_matches']} out-of-sample matches\n")
    board = pd.DataFrame(out["leaderboard"])
    print(board.to_string(index=False))
    print("\nVoting weights (∝ 1/log-loss):")
    for k, v in out["weights"].items():
        print(f"  {k:20s} {v:.3f}")


def sim(iterations: int | None = None) -> None:
    from .sim.tournament import TournamentSimulator
    pred = Predictor.load()
    simulator = TournamentSimulator(pred)
    n = iterations or config.SIM_ITERATIONS
    print(f"Simulating the World Cup {n:,} times...")
    res = simulator.run(iterations=n)
    res.to_parquet(_SIM_CACHE)
    print(f"  saved -> {_SIM_CACHE}\n")
    print(res.head(16).to_string(index=False))


def backtest() -> None:
    from .eval import backtest as bt
    cutoff = sys.argv[2] if len(sys.argv) > 2 else "2022-01-01"
    print(f"Backtesting with cutoff {cutoff}...")
    out = bt.run(cutoff=cutoff)
    print(json.dumps(out, indent=2))


def predict(home: str, away: str) -> None:
    pred = Predictor.load()
    p = pred.predict(home, away, neutral=True)
    print(json.dumps(p.summary(), indent=2, default=str))


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        return
    cmd = sys.argv[1]
    if cmd == "build":
        build()
    elif cmd == "sim":
        sim(int(sys.argv[2]) if len(sys.argv) > 2 else None)
    elif cmd == "backtest":
        backtest()
    elif cmd == "compare":
        compare()
    elif cmd == "advanced":
        advanced()
    elif cmd == "predict" and len(sys.argv) >= 4:
        predict(sys.argv[2], sys.argv[3])
    else:
        print(__doc__)


if __name__ == "__main__":
    main()
