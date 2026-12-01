"""Modello del gioco di forwarding nel FL gerarchico.

Scenario
--------
J aggregatori, ognuno con m_j foglie, piu' ``n_direct`` client che parlano
direttamente col server. Ogni client addestra e prova a trasmettere con
probabilita' ``p`` a ogni round. L'aggregatore j sceglie ``alpha_j`` in [0, 1]:
la probabilita' di inoltrare l'update di una foglia che gli e' arrivato.
Il canale foglia -> aggregatore -> server perde l'update con probabilita'
``eps``.

Probabilita' che l'update di un client arrivi al server in un round:
  - client diretto o aggregatore (update proprio):   p
  - foglia dell'aggregatore j:                       p * alpha_j * (1 - eps)

Tutti gli N client vogliono finire presto (utilita' -E[D], come in [26]),
ma solo gli aggregatori pagano il costo del forwarding: da qui
l'esternalita' (tragedia dei beni comuni).

Unita' di misura: ``c`` e' in "round equivalenti" per update inoltrato,
cosi' costo e durata sono sommabili.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dcurve import DCurve, fit_d_curve


@dataclass
class Params:
    """Parametri del gioco. ``m`` e ``c`` possono essere scalari o vettori."""

    J: int = 1                       # numero di aggregatori
    m: float | np.ndarray = 10       # foglie per aggregatore
    n_direct: int = 5                # client con link diretto al server
    p: float = 0.5                   # probabilita' di partecipazione
    eps: float = 0.1                 # perdita sul canale foglia->server
    c: float | np.ndarray = 0.5      # costo per update inoltrato (round eq.)
    curve: DCurve = field(default_factory=lambda: fit_d_curve()[0])

    def __post_init__(self):
        self.m = np.broadcast_to(np.asarray(self.m, dtype=float), (self.J,)).copy()
        self.c = np.broadcast_to(np.asarray(self.c, dtype=float), (self.J,)).copy()

    @property
    def N(self) -> int:
        """Numero totale di client (aggregatori + foglie + diretti)."""
        return int(self.J + self.m.sum() + self.n_direct)


# ----------------------------------------------------------------------
# Partecipazione effettiva e durata attesa
# ----------------------------------------------------------------------
def arrival_probs(P: Params, alpha) -> np.ndarray:
    """Vettore (lunghezza N) delle probabilita' che l'update di ciascun
    client arrivi al server in un round."""
    alpha = np.asarray(alpha, dtype=float)
    probs = [np.full(P.J + P.n_direct, P.p)]  # aggregatori + diretti
    for j in range(P.J):
        probs.append(np.full(int(P.m[j]), P.p * alpha[j] * (1.0 - P.eps)))
    return np.concatenate(probs)


def q_bar(P: Params, alpha) -> float:
    """Frazione attesa di client i cui update arrivano al server (mean-field)."""
    return float(arrival_probs(P, alpha).mean())


def expected_rounds(P: Params, alpha, exact: bool = False) -> float:
    """E[D]: round attesi per raggiungere l'accuratezza target.

    mean-field (default): D = d(q_bar). Veloce, e permette le formule chiuse.
    exact: media di d(k/N) sulla distribuzione Poisson-Binomiale del numero k
           di update arrivati (come in [26]); k = 0 viene escluso e la
           distribuzione rinormalizzata.
    """
    probs = arrival_probs(P, alpha)
    if not exact:
        return float(P.curve(probs.mean()))
    pmf = poisson_binomial_pmf(probs)
    k = np.arange(len(pmf))
    mask = k >= 1
    w = pmf[mask] / pmf[mask].sum()
    return float(np.sum(w * P.curve(k[mask] / P.N)))


def poisson_binomial_pmf(probs: np.ndarray) -> np.ndarray:
    """PMF del numero di successi di Bernoulli indipendenti (convoluzione)."""
    pmf = np.array([1.0])
    for pr in probs:
        pmf = np.convolve(pmf, [1.0 - pr, pr])
    return pmf


# ----------------------------------------------------------------------
# Costi e utilita'
# ----------------------------------------------------------------------
def forwarding_cost(P: Params, j: int, alpha_j: float) -> float:
    """Costo atteso per round dell'aggregatore j: c_j * alpha_j * m_j * p."""
    return float(P.c[j] * alpha_j * P.m[j] * P.p)


def aoi_term(P: Params, j: int, alpha_j: float) -> float:
    """Incentivo AoI di [26]: -gamma * log E[delta], con E[delta] = 1/s - 1/2.

    s = p * alpha_j * (1 - eps) e' la probabilita' per round che l'update di una
    foglia di j arrivi al server: piu' e' alta, piu' l'informazione di quella
    foglia e' fresca al server. Per alpha -> 0 l'eta' diverge e il termine
    penalizza senza limite chi non inoltra mai. Qui ritorna log E[delta];
    il peso gamma lo applica ``utility``.
    """
    s = max(P.p * alpha_j * (1.0 - P.eps), 1e-9)
    return float(np.log(1.0 / s - 0.5))


def utility(P: Params, j: int, alpha, reward: float = 0.0, gamma: float = 0.0,
            exact: bool = False) -> float:
    """Utilita' dell'aggregatore j.

    u_j = -E[D] - c_j alpha_j m_j p  (+ reward alpha_j m_j p)  - gamma log E[delta_j]
    """
    alpha = np.asarray(alpha, dtype=float)
    net = P.c[j] - reward
    u = -expected_rounds(P, alpha, exact) - float(net * alpha[j] * P.m[j] * P.p)
    if gamma:
        u -= gamma * aoi_term(P, j, float(alpha[j]))
    return u


def social_cost(P: Params, alpha, exact: bool = False) -> float:
    """Costo sociale: tutti gli N client pagano E[D]; gli aggregatori pagano
    anche il forwarding.   C = N * E[D] + sum_j c_j * alpha_j * m_j * p."""
    alpha = np.asarray(alpha, dtype=float)
    fwd = sum(forwarding_cost(P, j, alpha[j]) for j in range(P.J))
    return P.N * expected_rounds(P, alpha, exact) + fwd
