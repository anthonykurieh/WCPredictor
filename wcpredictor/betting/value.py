"""Value & staking — turn a model edge into a bet sizing decision.

A bet has positive expected value when the model's probability beats the
bookmaker's price. Given decimal odds `o` and model probability `p`:

    edge (EV per unit stake) = p * o - 1
    Kelly fraction           = (p*(o-1) - (1-p)) / (o-1)

Kelly maximises long-run log growth; most bettors use *fractional* Kelly
(e.g. 1/4) to cut variance. We also compare the model to the de-vigged market
to flag bets where the edge is real rather than just bookmaker margin.
"""
from __future__ import annotations

from dataclasses import dataclass

from .odds import decimal_to_prob, remove_vig


@dataclass
class ValueBet:
    selection: str
    model_prob: float
    book_odds: float
    book_prob: float          # raw implied (with vig)
    fair_market_prob: float   # de-vigged market probability
    edge: float               # EV per unit stake vs the offered odds
    kelly: float              # full Kelly fraction of bankroll
    model_vs_market: float    # model prob minus fair market prob


def edge(model_prob: float, book_odds: float) -> float:
    return model_prob * book_odds - 1.0


def kelly_fraction(model_prob: float, book_odds: float, fraction: float = 1.0) -> float:
    b = book_odds - 1.0
    if b <= 0:
        return 0.0
    k = (model_prob * b - (1 - model_prob)) / b
    return max(0.0, k) * fraction


def evaluate(selection: str, model_prob: float, book_odds: float,
             fair_market_prob: float | None = None,
             kelly_frac: float = 0.25) -> ValueBet:
    return ValueBet(
        selection=selection,
        model_prob=model_prob,
        book_odds=book_odds,
        book_prob=decimal_to_prob(book_odds),
        fair_market_prob=fair_market_prob if fair_market_prob is not None else decimal_to_prob(book_odds),
        edge=edge(model_prob, book_odds),
        kelly=kelly_fraction(model_prob, book_odds, kelly_frac),
        model_vs_market=model_prob - (fair_market_prob if fair_market_prob is not None
                                      else decimal_to_prob(book_odds)),
    )


def find_value_1x2(model_probs: dict, book_odds: dict, kelly_frac: float = 0.25,
                   min_edge: float = 0.0) -> list[ValueBet]:
    """Compare model vs a 3-way book (de-vigged) and return value bets.

    model_probs / book_odds keyed identically, e.g. {"Home":.., "Draw":.., "Away":..}.
    """
    keys = [k for k in model_probs if k in book_odds]
    fair = remove_vig([book_odds[k] for k in keys])
    fair_map = dict(zip(keys, fair))
    bets = []
    for k in keys:
        vb = evaluate(k, model_probs[k], book_odds[k], fair_map[k], kelly_frac)
        if vb.edge > min_edge:
            bets.append(vb)
    return sorted(bets, key=lambda b: b.edge, reverse=True)
