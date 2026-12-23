"""Couverture en delta sur des milliers de chemins à la fois (Monte-Carlo).

Même mécanique que hedge_short_option (src/hedge.py), mais chaque opération
porte sur un tableau : une ligne par chemin. La seule boucle est sur le temps.
"""
import numpy as np

from src.bs import bs_price
from src.greeks import delta, vega


def hedge_pnl_mc(paths, K, T, r, q, sigma_imp, kind="call", cost=0.0):
    """P&L final du vendeur couvert, pour chaque chemin.

    paths : tableau (n_paths, n_steps + 1), par exemple la sortie de gbm_paths.
    cost  : coût de transaction, en fraction du montant échangé (0.0005 = 5 pb).
    Renvoie un tableau de longueur n_paths.
    """
    paths = np.asarray(paths, dtype=float)
    if paths.ndim != 2 or paths.shape[1] < 2:
        raise ValueError("paths doit être de forme (n_paths, n_steps + 1)")
    if cost < 0:
        raise ValueError("cost doit être >= 0")
    n = paths.shape[1] - 1
    dt = T / n

    S = paths[:, 0]
    d = delta(S, K, T, r, q, sigma_imp, kind)
    cash = bs_price(S, K, T, r, q, sigma_imp, kind) - d * S - cost * np.abs(d) * S

    for i in range(1, n):
        S = paths[:, i]
        cash = cash * np.exp(r * dt) + d * S * (np.exp(q * dt) - 1.0)
        d_new = delta(S, K, T - i * dt, r, q, sigma_imp, kind)
        trade = d_new - d
        cash = cash - trade * S - cost * np.abs(trade) * S
        d = d_new

    S = paths[:, -1]
    cash = cash * np.exp(r * dt) + d * S * (np.exp(q * dt) - 1.0)
    cash = cash + d * S - cost * np.abs(d) * S            # on solde les actions
    payoff = np.maximum(S - K, 0.0) if kind == "call" else np.maximum(K - S, 0.0)
    return cash - payoff


def subsample(paths, n_rebal):
    """Garde n_rebal + 1 dates régulières des mêmes chemins (couverture moins fréquente)."""
    n = paths.shape[1] - 1
    if n_rebal < 1 or n % n_rebal != 0:
        raise ValueError(f"n_rebal doit diviser {n}")
    return paths[:, :: n // n_rebal]


def summary(pnl):
    """Moyenne, erreur-type, écart-type, pire 5 % et part de chemins perdants."""
    pnl = np.asarray(pnl, dtype=float)
    std = pnl.std(ddof=1)
    return {
        "mean": pnl.mean(),
        "se": std / np.sqrt(len(pnl)),
        "std": std,
        "q05": np.quantile(pnl, 0.05),
        "p_loss": np.mean(pnl < 0),
    }


def std_theorique(S, K, T, r, q, sigma, n_rebal):
    """Règle du desk : écart-type ≈ sqrt(pi/4) * vega * sigma / sqrt(n_rebal).

    Approximation valable pour une option proche de la monnaie, vol réalisée = implicite.
    """
    v = vega(S, K, T, r, q, sigma) * 100.0     # vega pour 1,00 de vol, pas pour 1 point
    return np.sqrt(np.pi / 4) * v * sigma / np.sqrt(n_rebal)
