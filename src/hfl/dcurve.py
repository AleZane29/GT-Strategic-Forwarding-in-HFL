"""Curva d(q): round necessari a convergere in funzione della partecipazione.

I dati sono quelli *pubblicati* nella Tabella II(b) di Buratto et al. [26]
("Energy Minimization for Participatory FL in IoT Analyzed via Game Theory"):
media su piu' seed del numero di round ``d`` per raggiungere l'accuratezza
target (0.73 su CIFAR-10, ResNet-18, N = 50 client) quando ogni client
partecipa con probabilita' ``p`` a ogni round.

Non abbiamo rifatto il training: riusiamo quei punti e li interpoliamo con

    d(q) = d_inf + a / q

che e' *lineare* nei parametri (d_inf, a) rispetto a x = 1/q, quindi si
risolve con un semplice fit ai minimi quadrati. La forma e':
  - decrescente in q (piu' update per round => meno round);
  - convessa in q (rendimenti decrescenti);
  - con asintoto d_inf (oltre una certa partecipazione non si guadagna piu').
La convessita' e' cio' che rende l'utilita' dell'aggregatore concava
(vedi docs/01_model.md).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# (p, media d su piu' seed) - Tabella II(b) di [26]
TABLE_II_B = np.array(
    [
        (0.100, 74.50), (0.125, 68.00), (0.130, 56.00), (0.150, 62.50),
        (0.160, 57.25), (0.175, 51.00), (0.200, 51.00), (0.225, 45.50),
        (0.250, 51.00), (0.300, 46.75), (0.350, 43.00), (0.400, 43.25),
        (0.410, 44.50), (0.420, 42.75), (0.430, 42.75), (0.440, 43.00),
        (0.450, 43.50), (0.460, 42.75), (0.470, 39.50), (0.480, 39.25),
        (0.490, 40.67), (0.500, 40.00), (0.510, 41.75), (0.520, 42.50),
        (0.530, 40.00), (0.540, 41.75), (0.550, 39.50), (0.560, 40.25),
        (0.570, 40.50), (0.580, 46.25), (0.590, 39.00), (0.600, 39.00),
        (0.610, 37.75), (0.620, 39.75), (0.630, 37.75), (0.640, 39.75),
        (0.650, 39.00), (0.660, 40.75), (0.670, 40.00), (0.680, 41.25),
        (0.690, 37.50), (0.700, 38.25),
    ]
)


@dataclass(frozen=True)
class DCurve:
    """d(q) = d_inf + a / q, valida per q in (0, 1]."""

    d_inf: float
    a: float
    q_min: float = 1e-3  # evita la divergenza in q -> 0

    def __call__(self, q):
        q = np.maximum(np.asarray(q, dtype=float), self.q_min)
        return self.d_inf + self.a / q

    def derivative(self, q):
        """d'(q) = -a / q^2 (negativa: piu' partecipazione, meno round)."""
        q = np.maximum(np.asarray(q, dtype=float), self.q_min)
        return -self.a / q**2


def fit_d_curve(data: np.ndarray = TABLE_II_B) -> tuple[DCurve, float]:
    """Fit ai minimi quadrati di d = d_inf + a * (1/q).

    Ritorna la curva e l'R^2 sui punti (per riportarlo nel report).
    """
    q, d = data[:, 0], data[:, 1]
    a, d_inf = np.polyfit(1.0 / q, d, deg=1)
    pred = d_inf + a / q
    ss_res = float(np.sum((d - pred) ** 2))
    ss_tot = float(np.sum((d - d.mean()) ** 2))
    return DCurve(d_inf=float(d_inf), a=float(a)), 1.0 - ss_res / ss_tot


if __name__ == "__main__":
    curve, r2 = fit_d_curve()
    print(f"d(q) = {curve.d_inf:.2f} + {curve.a:.3f}/q   (R^2 = {r2:.3f})")
