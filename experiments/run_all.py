"""Esperimenti del progetto (tutti su CPU, qualche secondo in totale).

Uso:   PYTHONPATH=src python experiments/run_all.py [exp1 ... exp6]
Output: results/*.png e results/*.csv
"""

from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from hfl.equilibrium import (
    nash_equilibrium,
    price_of_anarchy,
    reward_payment,
    social_optimum,
)
from hfl.model import Params, social_cost
from hfl.stackelberg import (
    break_even_kappa,
    gamma_for_target_poa,
    leader_reward,
    min_reward_full_forwarding,
    server_cost,
)
from hfl.repeated import (
    AllD,
    GenerousTFT,
    Grim,
    TitForTat,
    average_match,
    dilemma_cost_range,
    stage_payoffs,
)

plt.rcParams.update({"font.size": 12, "axes.titlesize": 12, "axes.labelsize": 12,
                     "legend.fontsize": 10, "xtick.labelsize": 11, "ytick.labelsize": 11})

OUT = Path(__file__).resolve().parents[1] / "results"
OUT.mkdir(exist_ok=True)
C_GRID = np.linspace(0.25, 30, 60)
LEAVES = (10, 30, 60)


def save_csv(name: str, header: list[str], rows: list[list]) -> None:
    with open(OUT / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def base(**kw) -> Params:
    d = dict(J=1, m=30, n_direct=5, p=0.5, eps=0.1, c=3.0)
    d.update(kw)
    return Params(**d)


# ----------------------------------------------------------------------
# Exp 1 - alpha di equilibrio e PoA al variare del costo di forwarding
# ----------------------------------------------------------------------
def exp1():
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rows = []
    for m in LEAVES:
        a_ne, a_so, poa = [], [], []
        for c in C_GRID:
            r = price_of_anarchy(base(m=m, c=c))
            a_ne.append(r["alpha_ne"][0])
            a_so.append(r["alpha_so"][0])
            poa.append(r["poa"])
            rows.append([m, c, a_ne[-1], a_so[-1], poa[-1]])
        (line,) = ax[0].plot(C_GRID, a_ne, label=f"NE, m={m}")
        ax[0].plot(C_GRID, a_so, "--", color=line.get_color(), alpha=0.6)
        ax[1].plot(C_GRID, poa, label=f"m={m}")
    ax[0].set(xlabel="forwarding cost c", ylabel=r"forwarding probability $\alpha$",
              title="NE (solid) vs optimum (dashed)")
    ax[1].set(xlabel="forwarding cost c", ylabel="Price of Anarchy",
              title="Price of Anarchy")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "exp1_equilibrium_poa.png", dpi=160)
    save_csv("exp1.csv", ["m", "c", "alpha_ne", "alpha_so", "poa"], rows)
    print("exp1 ok")


# ----------------------------------------------------------------------
# Exp 2 - NE contro strategie banali (sempre / mai) e ottimo
# ----------------------------------------------------------------------
def exp2():
    m = 30
    names = ["always forward", "never forward", "NE", "optimum"]
    costs = {n: [] for n in names}
    for c in C_GRID:
        P = base(m=m, c=c)
        costs["always forward"].append(social_cost(P, [1.0]))
        costs["never forward"].append(social_cost(P, [0.0]))
        costs["NE"].append(social_cost(P, nash_equilibrium(P).alpha))
        costs["optimum"].append(social_cost(P, social_optimum(P).alpha))
    fig, ax = plt.subplots(figsize=(6, 4))
    styles = {"always forward": ":", "never forward": ":", "NE": "-", "optimum": "--"}
    for n in names:
        ax.plot(C_GRID, costs[n], styles[n], label=n)
    ax.set(xlabel="forwarding cost c", ylabel="social cost",
           title=f"Strategy comparison (m={m} leaves)")
    ax.grid(alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(OUT / "exp2_baselines.png", dpi=160)
    save_csv("exp2.csv", ["c"] + names,
             [[c] + [costs[n][i] for n in names] for i, c in enumerate(C_GRID)])
    print("exp2 ok")


# ----------------------------------------------------------------------
# Exp 3 - premio del server (Stackelberg): PoA e costo per il server
# ----------------------------------------------------------------------
def exp3():
    c, m = 8.0, 30
    P = base(m=m, c=c)
    r_so = c * (1.0 - 1.0 / P.N)  # premio che replica un ottimo *interno*
    r_min = min_reward_full_forwarding(P)  # premio minimo per alpha = 1
    rewards = np.linspace(0, c, 81)
    poa, pay, a_ne = [], [], []
    for r in rewards:
        res = price_of_anarchy(P, reward=r)
        poa.append(res["poa"])
        a_ne.append(res["alpha_ne"][0])
        pay.append(reward_payment(P, res["alpha_ne"], r))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(rewards, poa)
    ax[0].axvline(r_so, color="gray", ls="--", label=r"$r=c(1-1/N)$")
    ax[0].axvline(r_min, color="tab:green", ls=":", label=r"$r_{min}$ for $\alpha=1$")
    ax[0].set(xlabel="reward r per forwarded update", ylabel="PoA",
              title="The reward reduces the PoA")
    ax[1].plot(rewards, pay, color="tab:red")
    ax[1].axvline(r_so, color="gray", ls="--")
    ax[1].axvline(r_min, color="tab:green", ls=":")
    ax[1].set(xlabel="reward r per forwarded update",
              ylabel="server payment (round-eq./round)",
              title="Reward cost for the server")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "exp3_stackelberg_reward.png", dpi=160)
    save_csv("exp3.csv", ["reward", "alpha_ne", "poa", "server_payment"],
             [[r, a, p, q] for r, a, p, q in zip(rewards, a_ne, poa, pay)])
    print(f"exp3 ok (r_min = {r_min:.3f}, c(1-1/N) = {r_so:.3f}, c = {c})")


# ----------------------------------------------------------------------
# Exp 4 - gioco ripetuto: ruoli alternati e rumore di osservazione
# ----------------------------------------------------------------------
def exp4():
    P = Params(J=1, m=10, n_direct=5, p=0.5, eps=0.1, c=3.0)
    delta, _ = stage_payoffs(P)
    lo, hi = dilemma_cost_range(P)
    cost = 0.5 * (lo + hi) * P.p
    print(f"  Delta={delta:.3f}, c nel dilemma = ({lo:.2f}, {hi:.2f}), uso cost/round={cost:.3f}")

    # (a) velocita' di inversione dei ruoli: conviene deviare?
    rhos = [1.0, 0.5, 0.2, 0.1, 0.05, 0.02]
    coop, dev = [], []
    for rho in rhos:
        tt = average_match(TitForTat, TitForTat, delta, cost,
                           rho=rho, T=400, n_seeds=1000)
        coop.append(0.5 * (tt.payoff_1 + tt.payoff_2))  # media dei due nodi: meno rumore
        dev.append(average_match(AllD, TitForTat, delta, cost,
                                 rho=rho, T=400, n_seeds=1000).payoff_1)
    # (b) rumore di osservazione: strategie a confronto
    etas = [0.0, 0.02, 0.05, 0.1, 0.2]
    strat = {"TFT": TitForTat, "GTFT": GenerousTFT, "Grim": Grim}
    res = {n: [] for n in strat}
    for eta in etas:
        for n, s in strat.items():
            res[n].append(average_match(s, s, delta, cost, rho=1.0, eta=eta,
                                        T=400, n_seeds=300).payoff_1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(rhos, coop, "o-", label="TFT vs TFT")
    ax[0].plot(rhos, dev, "s--", label="deviator (AllD) vs TFT")
    ax[0].set_xscale("log")
    ax[0].set_xticks(rhos)
    ax[0].set_xticklabels([str(r) for r in rhos])
    ax[0].minorticks_off()
    ax[0].invert_xaxis()
    ax[0].set(xlabel=r"role-switch probability $\rho$ (more fixed roles $\rightarrow$)",
              ylabel="average payoff per round",
              title="Deviating pays more when roles are more fixed")
    for n in strat:
        ax[1].plot(etas, res[n], "o-", label=n)
    ax[1].set(xlabel=r"probability $\eta$ that a forward looks like a drop",
              ylabel="average payoff per round",
              title="Noise: TFT and Grim collapse, GTFT holds up")
    for a in ax:
        a.grid(alpha=0.3)
        a.legend()
    fig.tight_layout()
    fig.savefig(OUT / "exp4_repeated.png", dpi=160)
    save_csv("exp4a.csv", ["rho", "tft_vs_tft", "alld_vs_tft"],
             [[r, a, b] for r, a, b in zip(rhos, coop, dev)])
    save_csv("exp4b.csv", ["eta"] + list(strat),
             [[e] + [res[n][i] for n in strat] for i, e in enumerate(etas)])
    print("exp4 ok")


# ----------------------------------------------------------------------
# Exp 5 - incentivo AoI di [26] al posto del premio in denaro
# ----------------------------------------------------------------------
def exp5():
    gammas = np.linspace(0, 40, 41)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    rows = []
    for c in (4.0, 8.0, 12.0):
        poa = [price_of_anarchy(base(m=30, c=c), gamma=g)["poa"] for g in gammas]
        ax[0].plot(gammas, poa, label=f"c={c:g}")
        rows += [[c, g, v] for g, v in zip(gammas, poa)]
    ax[0].set(xlabel=r"AoI incentive weight $\gamma$", ylabel="PoA",
              title="The AoI incentive reduces the PoA (m=30)")
    cs = np.linspace(1.0, 20.0, 20)
    g_needed = [gamma_for_target_poa(base(m=30, c=c), 1.10) for c in cs]
    ax[1].plot(cs, g_needed, "o-")
    ax[1].set(xlabel="forwarding cost c",
              ylabel=r"$\gamma$ needed for PoA $\leq$ 1.10",
              title="How much incentive is needed")
    for a in ax:
        a.grid(alpha=0.3)
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(OUT / "exp5_aoi_incentive.png", dpi=160)
    save_csv("exp5a.csv", ["c", "gamma", "poa"], rows)
    save_csv("exp5b.csv", ["c", "gamma_for_poa_1.10"],
             [[c, g] for c, g in zip(cs, g_needed)])
    print("exp5 ok")


# ----------------------------------------------------------------------
# Exp 6 - Stackelberg: il server sceglie il premio; break-even con l'AoI
# ----------------------------------------------------------------------
def exp6():
    c, m = 8.0, 30
    P = base(m=m, c=c)
    N = P.N
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))

    # (a) costo del server in funzione del premio, con l'ottimo del leader
    for lf in (0.1, 0.25, 0.5):
        lam = lf * N
        L = leader_reward(P, lam)
        s0 = server_cost(P, 0.0, lam)
        gain = s0 - L["grid_cost"]
        (line,) = ax[0].plot(L["grid_r"], gain, label=fr"$\lambda={lf}N$")
        ax[0].plot(L["r"], s0 - L["server_cost"], "o", color=line.get_color())
    ax[0].axhline(0, color="gray", lw=0.8)
    ax[0].set(xlabel="reward r", ylabel="server saving vs. r = 0",
              title="Server saving: the leader picks the peak")
    ax[0].legend()

    # (b) premio scelto dal leader e PoA risultante al variare di lambda
    lams = np.logspace(-2, 0.6, 25)
    r_l, poa_l, a_l = [], [], []
    for lf in lams:
        L = leader_reward(P, lf * N, n_grid=120)
        r_l.append(L["r"])
        poa_l.append(L["poa"])
        a_l.append(float(L["alpha"][0]))
    ax[1].plot(lams, r_l, "o-", label=r"chosen reward $r_L$")
    ax[1].axhline(min_reward_full_forwarding(P), color="tab:green", ls=":",
                  label=r"$r_{min}$ for $\alpha=1$")
    ax[1].set_xscale("log")
    ax[1].set(xlabel=r"server weight on duration, $\lambda/N$",
              ylabel="reward r", title="What the leader pays")
    ax1b = ax[1].twinx()
    ax1b.plot(lams, poa_l, "s--", color="tab:red", label="resulting PoA")
    ax1b.set_ylabel("PoA", color="tab:red")
    h1, l1 = ax[1].get_legend_handles_labels()
    h2, l2 = ax1b.get_legend_handles_labels()
    ax[1].legend(h1 + h2, l1 + l2, loc="center right")

    for a in ax:
        a.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(OUT / "exp6_stackelberg_leader.png", dpi=160)

    # (c) break-even: l'AoI conviene se il costo unitario di gamma e' < kappa*
    fig2, axc = plt.subplots(figsize=(5.6, 3.8))
    cs = np.linspace(2.0, 20.0, 10)
    rows = []
    for target in (1.05, 1.10, 1.20):
        ks = []
        for cc in cs:
            b = break_even_kappa(base(m=m, c=cc), target)
            ks.append(b["kappa_star"])
            rows.append([target, cc, b["r"], b["payment"], b["gamma"], b["kappa_star"]])
        axc.plot(cs, ks, "o-", label=f"PoA $\\leq$ {target}")
    axc.set(xlabel="forwarding cost c",
            ylabel=r"$\kappa^*$ = reward payment / $\gamma$",
            title=r"Break-even unit cost of $\gamma$")
    axc.legend()
    axc.grid(alpha=0.3)
    fig2.tight_layout()
    fig2.savefig(OUT / "exp6_break_even.png", dpi=160)
    save_csv("exp6b.csv", ["lambda_over_N", "r_leader", "alpha", "poa"],
             [[l, r, a, p] for l, r, a, p in zip(lams, r_l, a_l, poa_l)])
    save_csv("exp6c.csv", ["target_poa", "c", "r", "payment", "gamma", "kappa_star"], rows)
    print("exp6 ok")


if __name__ == "__main__":
    todo = sys.argv[1:] or ["exp1", "exp2", "exp3", "exp4", "exp5", "exp6"]
    for name in todo:
        globals()[name]()
