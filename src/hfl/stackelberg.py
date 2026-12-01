from __future__ import annotations

import numpy as np

from .equilibrium import golden_max, nash_equilibrium, price_of_anarchy
from .model import Params, expected_rounds, q_bar

# r payment
def payment(P: Params, alpha, r: float) -> float:
    return float(r * np.sum(np.asarray(alpha) * P.m) * P.p)

# S(r)
def server_cost(P: Params, r: float, lam: float, alpha=None) -> float:
    if alpha is None:
        alpha = nash_equilibrium(P, reward=r).alpha
    return lam * expected_rounds(P, alpha) + payment(P, alpha, r)


def leader_reward(P: Params, lam: float, r_max: float | None = None, n_grid: int = 200) -> dict:
    r_max = float(P.c.max()) if r_max is None else r_max
    grid = np.linspace(0.0, r_max, n_grid)
    costs = np.array([server_cost(P, r, lam) for r in grid])
    k = int(np.argmin(costs))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, n_grid - 1)]
    r_best = golden_max(lambda r: -server_cost(P, r, lam), lo, hi, tol=1e-6)
    ne = nash_equilibrium(P, reward=r_best)
    res = price_of_anarchy(P, reward=r_best)
    return {
        "r": r_best,
        "alpha": ne.alpha,
        "server_cost": server_cost(P, r_best, lam, ne.alpha),
        "payment": payment(P, ne.alpha, r_best),
        "duration": expected_rounds(P, ne.alpha),
        "poa": res["poa"],
        "grid_r": grid,
        "grid_cost": costs,
    }


def reward_for_target_poa(P: Params, target: float) -> dict | None:
    r_hi = float(P.c.max())
    if price_of_anarchy(P)["poa"] <= target:
        return {"r": 0.0, "payment": 0.0}
    if price_of_anarchy(P, reward=r_hi)["poa"] > target:
        return None
    lo, hi = 0.0, r_hi
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if price_of_anarchy(P, reward=mid)["poa"] > target:
            lo = mid
        else:
            hi = mid
    alpha = nash_equilibrium(P, reward=hi).alpha
    return {"r": hi, "payment": payment(P, alpha, hi)}


def gamma_for_target_poa(P: Params, target: float, hi: float = 2000.0) -> float:
    if price_of_anarchy(P)["poa"] <= target:
        return 0.0
    if price_of_anarchy(P, gamma=hi)["poa"] > target:
        return float("nan")
    lo = 0.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if price_of_anarchy(P, gamma=mid)["poa"] > target:
            lo = mid
        else:
            hi = mid
    return hi


def break_even_kappa(P: Params, target: float) -> dict:
    rw = reward_for_target_poa(P, target)
    g = gamma_for_target_poa(P, target)
    if rw is None or not np.isfinite(g) or g <= 0:
        return {"r": None, "payment": None, "gamma": g, "kappa_star": float("nan")}
    return {"r": rw["r"], "payment": rw["payment"], "gamma": g,
            "kappa_star": rw["payment"] / g}


def min_reward_full_forwarding(P: Params) -> float:
    if P.J != 1:
        raise ValueError("formula chiusa solo per J = 1")
    q1 = q_bar(P, [1.0])
    r = float(P.c[0]) - P.curve.a * (1.0 - P.eps) / (P.N * q1**2)
    return max(r, 0.0)
