"""Gioco di Stackelberg: il server (leader) sceglie il premio r, gli
aggregatori (follower) rispondono con il loro equilibrio di Nash.

Obiettivo del server (da minimizzare):

    S(r) = lam * E[D(alpha*(r))]  +  r * sum_j alpha*_j(r) m_j p

cioe' peso della durata piu' il pagamento. ``lam`` e' quanto il server tiene
alla durata: ponendo lam = N il server pesa la durata come tutti i client
messi insieme (come nel costo sociale).

Soluzione per backward induction (come nel survey [25]): per ogni r si calcola
la risposta dei follower alpha*(r); poi il leader sceglie r minimizzando S.

Confronto con l'incentivo AoI: ``gamma`` non e' un pagamento. Se realizzarlo
costa al server ``kappa`` per unita' di gamma (priorita', reputazione, ...),
l'incentivo AoI conviene al premio quando  kappa < kappa*,  con

    kappa* = pagamento del premio / gamma
             a parita' di PoA raggiunta.

kappa* non richiede di conoscere il costo vero di gamma.
"""

from __future__ import annotations

import numpy as np

from .equilibrium import golden_max, nash_equilibrium, price_of_anarchy
from .model import Params, expected_rounds, q_bar


def payment(P: Params, alpha, r: float) -> float:
    """Pagamento atteso del server per round: r * sum_j alpha_j m_j p."""
    return float(r * np.sum(np.asarray(alpha) * P.m) * P.p)


def server_cost(P: Params, r: float, lam: float, alpha=None) -> float:
    """S(r) = lam * E[D] + pagamento, con i follower in equilibrio."""
    if alpha is None:
        alpha = nash_equilibrium(P, reward=r).alpha
    return lam * expected_rounds(P, alpha) + payment(P, alpha, r)


def leader_reward(P: Params, lam: float, r_max: float | None = None, n_grid: int = 200) -> dict:
    """Premio ottimo del leader.

    S(r) non e' garantita unimodale, quindi: griglia su [0, r_max], poi
    raffinamento a sezione aurea nell'intorno del minimo.
    """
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
    """Premio minimo che porta la PoA a <= target (bisezione: la PoA scende con r).
    None se non raggiungibile con r <= c."""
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
    """Gamma minimo per cui PoA <= target (bisezione). NaN se non raggiungibile."""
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
    """kappa* = pagamento del premio / gamma, a parita' di PoA <= target.
    L'incentivo AoI conviene se il suo costo unitario e' sotto kappa*."""
    rw = reward_for_target_poa(P, target)
    g = gamma_for_target_poa(P, target)
    if rw is None or not np.isfinite(g) or g <= 0:
        return {"r": None, "payment": None, "gamma": g, "kappa_star": float("nan")}
    return {"r": rw["r"], "payment": rw["payment"], "gamma": g,
            "kappa_star": rw["payment"] / g}


def min_reward_full_forwarding(P: Params) -> float:
    """Premio minimo per cui l'NE e' alpha = 1 (formula chiusa, J = 1).

    Con premio r, q_NE^2 = a(1-eps) / ((c-r) N); si ha alpha = 1 quando
    q_NE >= q1 = q_bar(alpha = 1), cioe'

        r_min = c - a (1-eps) / (N q1^2)       (0 se negativo).

    Se l'ottimo sociale e' alpha_SO = 1 (costo non troppo alto), r_min e'
    il premio minimo che replica l'ottimo; e' <= c(1 - 1/N), che invece e'
    il premio che replica l'ottimo quando questo e' interno (alpha_SO < 1).
    """
    if P.J != 1:
        raise ValueError("formula chiusa solo per J = 1")
    q1 = q_bar(P, [1.0])
    r = float(P.c[0]) - P.curve.a * (1.0 - P.eps) / (P.N * q1**2)
    return max(r, 0.0)
