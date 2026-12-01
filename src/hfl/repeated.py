"""Gioco ripetuto con ruoli alternati tra due nodi.

Idea: due nodi A e B si scambiano il ruolo di aggregatore. A ogni round uno
dei due fa da aggregatore per l'update dell'altro e sceglie se inoltrarlo (F)
o scartarlo (D). I ruoli si invertono con probabilita' ``rho`` a ogni round
(rho = 1: alternanza stretta; rho = 0.5: ruoli casuali i.i.d.;
rho -> 0: ruoli quasi fissi, es. link che cambia di rado).

Pagamenti di stadio (attesi per round, in "round equivalenti"):
    F:  aggregatore  Delta - c p        foglia  Delta
    D:  aggregatore  0                  foglia  0
dove Delta = d(q0) - d(q0 + p (1-eps) / N) e' la riduzione di durata che
ogni client ottiene da un update in piu' (q0 = partecipazione senza quel link).

Dilemma (scartare e' dominante nel gioco singolo) quando  Delta < c p.
La cooperazione alternata e' conveniente quando  2 Delta > c p  (in due
round, ciascun nodo guadagna 2 Delta - c p > 0). Perche' la cooperazione
regga serve che i ruoli si scambino abbastanza spesso: il "futuro" e' il
fatto di dipendere dall'altro quando si e' foglia.

Osservazione rumorosa: se l'aggregatore inoltra, la foglia vede comunque
"scartato" con probabilita' ``eta`` (perdita sul canale, feedback assente):
non puo' distinguere un drop volontario da una perdita.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Params

# ----------------------------------------------------------------------
# Pagamenti di stadio derivati dal modello
# ----------------------------------------------------------------------
def stage_payoffs(P: Params, q0: float | None = None) -> tuple[float, float]:
    """Ritorna (Delta, c*p) per il gioco di stadio.

    q0: partecipazione di riferimento senza l'update inoltrato. Se None si usa
    la partecipazione con tutti gli aggregatori che non inoltrano (alpha = 0).
    """
    if q0 is None:
        q0 = (P.J + P.n_direct) * P.p / P.N
    dq = P.p * (1.0 - P.eps) / P.N
    delta = float(P.curve(q0) - P.curve(q0 + dq))
    return delta, float(P.c.mean() * P.p)


def dilemma_cost_range(P: Params, q0: float | None = None) -> tuple[float, float]:
    """Intervallo di c per cui vale  Delta < c p < 2 Delta  (dilemma +
    cooperazione alternata conveniente)."""
    delta, _ = stage_payoffs(P, q0)
    return delta / P.p, 2.0 * delta / P.p


# ----------------------------------------------------------------------
# Strategie
# ----------------------------------------------------------------------
class Strategy:
    name = "base"

    def __init__(self, rng: np.random.Generator):
        self.rng = rng

    def act(self) -> bool:
        """True = inoltra (F), False = scarta (D)."""
        raise NotImplementedError

    def observe(self, forwarded_seen: bool) -> None:
        """Esito osservato dell'ultima azione dell'altro come aggregatore."""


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
    """Come TFT, ma dopo un drop osservato perdona con probabilita' g."""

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


# ----------------------------------------------------------------------
# Simulazione
# ----------------------------------------------------------------------
@dataclass
class MatchResult:
    payoff_1: float          # pagamento medio per round del nodo 1
    payoff_2: float
    coop_rate: float         # frazione di decisioni da aggregatore = F


def play_match(
    s1: type[Strategy],
    s2: type[Strategy],
    delta: float,
    cost: float,
    rho: float = 1.0,
    eta: float = 0.0,
    T: int = 200,
    seed: int = 0,
) -> MatchResult:
    """Una partita di T round tra due strategie.

    delta, cost: pagamenti di stadio (vedi ``stage_payoffs``).
    rho: probabilita' che i ruoli si invertano a ogni round.
    eta: probabilita' che un inoltro venga osservato come drop.
    """
    rng = np.random.default_rng(seed)
    players = [s1(rng), s2(rng)]
    pay = np.zeros(2)
    agg = int(rng.integers(2))  # chi parte come aggregatore (simmetrico)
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
    """Media su ``n_seeds`` partite (randomizza ruoli, rumore, perdono)."""
    rs = [play_match(s1, s2, delta, cost, seed=k, **kw) for k in range(n_seeds)]
    return MatchResult(
        float(np.mean([r.payoff_1 for r in rs])),
        float(np.mean([r.payoff_2 for r in rs])),
        float(np.mean([r.coop_rate for r in rs])),
    )
