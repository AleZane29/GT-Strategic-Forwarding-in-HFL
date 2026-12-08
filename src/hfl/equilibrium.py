from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import Params, social_cost, utility

_PHI = (np.sqrt(5.0) - 1.0) / 2.0


# Max in [lo, hi].
def golden_max(f, lo: float = 0.0, hi: float = 1.0, tol: float = 1e-10) -> float:
    a, b = lo, hi
    x1, x2 = b - _PHI * (b - a), a + _PHI * (b - a)
    f1, f2 = f(x1), f(x2)
    while b - a > tol:
        if f1 < f2:
            a, x1, f1 = x1, x2, f2
            x2 = a + _PHI * (b - a)
            f2 = f(x2)
        else:
            b, x2, f2 = x2, x1, f1
            x1 = b - _PHI * (b - a)
            f1 = f(x1)
    x = 0.5 * (a + b)
    return max((x, lo, hi), key=f)


# #NE and SO alpha for J=1
def closed_form_single(P: Params, reward: float = 0.0) -> dict:
    if P.J != 1:
        raise ValueError("la formula chiusa vale solo per J = 1")
    a, eps, N = P.curve.a, P.eps, P.N
    c_eff = float(P.c[0]) - reward
    base = (P.J + P.n_direct) * P.p
    gain = float(P.m[0]) * P.p * (1.0 - eps)  # N * dq/dalpha

    def to_alpha(q):
        return float(np.clip((N * q - base) / gain, 0.0, 1.0))

    q_so = np.sqrt(a * (1 - eps) / float(P.c[0]))
    if c_eff <= 0:
        return {"alpha_ne": 1.0, "alpha_so": to_alpha(q_so)}
    q_ne = np.sqrt(a * (1 - eps) / (c_eff * N))
    return {"alpha_ne": to_alpha(q_ne), "alpha_so": to_alpha(q_so)}


@dataclass
class Solution:
    alpha: np.ndarray
    iterations: int
    converged: bool


def nash_equilibrium(
    P: Params,
    reward: float = 0.0,
    exact: bool = False,
    init: np.ndarray | None = None,
    gamma: float = 0.0,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> Solution:
    alpha = np.full(P.J, 0.5) if init is None else np.array(init, dtype=float)
    for it in range(1, max_iter + 1):
        prev = alpha.copy()
        for j in range(P.J):

            def u(x, j=j):
                trial = alpha.copy()
                trial[j] = x
                return utility(P, j, trial, reward=reward, gamma=gamma, exact=exact)

            alpha[j] = golden_max(u)
        if np.max(np.abs(alpha - prev)) < tol:
            return Solution(alpha, it, True)
    return Solution(alpha, max_iter, False)


def social_optimum(
    P: Params,
    exact: bool = False,
    tol: float = 1e-8,
    max_iter: int = 500,
) -> Solution:
    alpha = np.full(P.J, 0.5)
    for it in range(1, max_iter + 1):
        prev = alpha.copy()
        for j in range(P.J):

            def neg_cost(x, j=j):
                trial = alpha.copy()
                trial[j] = x
                return -social_cost(P, trial, exact)

            alpha[j] = golden_max(neg_cost)
        if np.max(np.abs(alpha - prev)) < tol:
            return Solution(alpha, it, True)
    return Solution(alpha, max_iter, False)


def price_of_anarchy(
    P: Params, exact: bool = False, reward: float = 0.0, gamma: float = 0.0
) -> dict:

    ne = nash_equilibrium(P, reward=reward, gamma=gamma, exact=exact)
    so = social_optimum(P, exact=exact)
    c_ne = social_cost(P, ne.alpha, exact)
    c_so = social_cost(P, so.alpha, exact)
    return {
        "poa": c_ne / c_so,
        "alpha_ne": ne.alpha,
        "alpha_so": so.alpha,
        "cost_ne": c_ne,
        "cost_so": c_so,
        "converged": ne.converged and so.converged,
    }


def reward_payment(P: Params, alpha, reward: float) -> float:
    alpha = np.asarray(alpha, dtype=float)
    return float(reward * np.sum(alpha * P.m) * P.p)
