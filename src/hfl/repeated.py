from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Params


def stage_payoffs(P: Params, q0: float | None = None) -> tuple[float, float]:
    if q0 is None:
        q0 = (P.J + P.n_direct) * P.p / P.N
    dq = P.p * (1.0 - P.eps) / P.N
    delta = float(P.curve(q0) - P.curve(q0 + dq))
    return delta, float(P.c.mean() * P.p)


def dilemma_cost_range(P: Params, q0: float | None = None) -> tuple[float, float]:
    delta, _ = stage_payoffs(P, q0)
    return delta / P.p, 2.0 * delta / P.p


class Strategy:
    name = "base"

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self) -> bool:
        raise NotImplementedError

    def observe(self, forwarded_seen: bool) -> None:
        """observe last action"""


class AllD(Strategy):
    name = "AllD"

    def act(self):
        return False


class AllC(Strategy):
    name = "AllC"

    def act(self):
        return True


class TitForTat(Strategy):
    name = "TFT"

    def __init__(self, rng):
        super().__init__(rng)
        self.last_seen = True

    def act(self):
        return self.last_seen

    def observe(self, forwarded_seen):
        self.last_seen = forwarded_seen


class GenerousTFT(TitForTat):

    name = "GTFT"

    def __init__(self, rng, g: float = 0.3):
        super().__init__(rng)
        self.g = g

    def act(self):
        return True if self.last_seen else bool(self.rng.random() < self.g)


class Grim(Strategy):
    name = "Grim"

    def __init__(self, rng):
        super().__init__(rng)
        self.triggered = False

    def act(self):
        return not self.triggered

    def observe(self, forwarded_seen):
        if not forwarded_seen:
            self.triggered = True


STRATEGIES = {s.name: s for s in (AllD, AllC, TitForTat, GenerousTFT, Grim)}


# Simulations
@dataclass
class MatchResult:
    payoff_1: float
    payoff_2: float
    coop_rate: float


def play_match(
    s1: type[Strategy],
    s2: type[Strategy],
    delta: float,
    cost: float,
    rho: float = 1.0,
    eta: float = 0.0,
    T: int = 400,
    seed: int = 0,
) -> MatchResult:

    rng = np.random.default_rng(seed)
    players = [s1(rng), s2(rng)]
    pay = np.zeros(2)
    agg = int(rng.integers(2))
    decisions = forwards = 0
    for _ in range(T):
        leaf = 1 - agg
        forward = players[agg].act()
        decisions += 1
        if forward:
            forwards += 1
            pay[agg] += delta - cost
            pay[leaf] += delta
        seen = forward and (rng.random() >= eta)
        players[leaf].observe(seen)
        if rng.random() < rho:
            agg = 1 - agg
    return MatchResult(pay[0] / T, pay[1] / T, forwards / decisions)


def average_match(s1, s2, delta, cost, n_seeds: int = 200, **kw) -> MatchResult:
    rs = [play_match(s1, s2, delta, cost, seed=k, **kw) for k in range(n_seeds)]
    return MatchResult(
        float(np.mean([r.payoff_1 for r in rs])),
        float(np.mean([r.payoff_2 for r in rs])),
        float(np.mean([r.coop_rate for r in rs])),
    )
