from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .dcurve import DCurve, fit_d_curve


@dataclass
class Params:

    J: int = 1                       
    m: float | np.ndarray = 10       
    n_direct: int = 5               
    p: float = 0.5                    
    eps: float = 0.1                 
    c: float | np.ndarray = 0.5       
    curve: DCurve = field(default_factory=lambda: fit_d_curve()[0])

    def __post_init__(self):
        self.m = np.broadcast_to(np.asarray(self.m, dtype=float), (self.J,)).copy()
        self.c = np.broadcast_to(np.asarray(self.c, dtype=float), (self.J,)).copy()

    @property
    def N(self) -> int:
        return int(self.J + self.m.sum() + self.n_direct)


def arrival_probs(P: Params, alpha) -> np.ndarray:
    alpha = np.asarray(alpha, dtype=float)
    probs = [np.full(P.J + P.n_direct, P.p)] 
    for j in range(P.J):
        probs.append(np.full(int(P.m[j]), P.p * alpha[j] * (1.0 - P.eps)))
    return np.concatenate(probs)


def q_bar(P: Params, alpha) -> float:
    return float(arrival_probs(P, alpha).mean())

# Expected roung to reach target
def expected_rounds(P: Params, alpha, exact: bool = False) -> float:
    probs = arrival_probs(P, alpha)
    if not exact:
        return float(P.curve(probs.mean()))
    pmf = poisson_binomial_pmf(probs)
    k = np.arange(len(pmf))
    mask = k >= 1
    w = pmf[mask] / pmf[mask].sum()
    return float(np.sum(w * P.curve(k[mask] / P.N)))


def poisson_binomial_pmf(probs: np.ndarray) -> np.ndarray:
    pmf = np.array([1.0])
    for pr in probs:
        pmf = np.convolve(pmf, [1.0 - pr, pr])
    return pmf


def forwarding_cost(P: Params, j: int, alpha_j: float) -> float:
    return float(P.c[j] * alpha_j * P.m[j] * P.p)


def aoi_term(P: Params, j: int, alpha_j: float) -> float:
    s = max(P.p * alpha_j * (1.0 - P.eps), 1e-9)
    return float(np.log(1.0 / s - 0.5))

#Utility of the aggregator_j
def utility(P: Params, j: int, alpha, reward: float = 0.0, gamma: float = 0.0,
            exact: bool = False) -> float:
    alpha = np.asarray(alpha, dtype=float)
    net = P.c[j] - reward
    u = -expected_rounds(P, alpha, exact) - float(net * alpha[j] * P.m[j] * P.p)
    if gamma:
        u -= gamma * aoi_term(P, j, float(alpha[j]))
    return u


def social_cost(P: Params, alpha, exact: bool = False) -> float:
    alpha = np.asarray(alpha, dtype=float)
    fwd = sum(forwarding_cost(P, j, alpha[j]) for j in range(P.J))
    return P.N * expected_rounds(P, alpha, exact) + fwd
