"""Probabilité qu'un stop suiveur se déclenche en un an, sur du bruit pur.

Modèle : mouvement brownien géométrique, rendements log quotidiens normaux.
Mesure : baisse maximale depuis le plus haut (drawdown) sur 252 séances.
"""
import numpy as np

N_TRAJ, N_JOURS = 20_000, 252
rng = np.random.default_rng(42)  # graine fixe : résultats reproductibles

# Volatilités annuelles de mes lignes (270 séances au 13/12/2026)
VOLS = {"Iberdrola": 0.153, "EDP": 0.213, "ETF US Tech": 0.229, "SPIE": 0.259,
        "Rexel": 0.315, "Vestas": 0.461, "Infineon": 0.567}


def proba_declenchement(sigma, mu, seuil_log):
    """Part des trajectoires dont la baisse depuis le plus haut dépasse le seuil (en log)."""
    dt = 1 / N_JOURS
    r = rng.normal((mu - 0.5 * sigma**2) * dt, sigma * np.sqrt(dt), (N_TRAJ, N_JOURS))
    x = np.concatenate([np.zeros((N_TRAJ, 1)), np.cumsum(r, axis=1)], axis=1)  # log-prix, départ à 0
    baisse = np.maximum.accumulate(x, axis=1) - x   # écart au plus haut, en log
    return (baisse.max(axis=1) >= seuil_log).mean()


print(f"{'Ligne':<12}{'sigma':>7}{'2σ mensuel':>13}{'1σ annuel':>12}{'1,5σ annuel':>13}")
for mu in (0.0, 0.07):
    print(f"--- tendance {mu:.0%} par an ---")
    for nom, s in VOLS.items():
        p = [proba_declenchement(s, mu, k) for k in (2 * s / np.sqrt(12), s, 1.5 * s)]
        print(f"{nom:<12}{s:>7.0%}{p[0]:>13.0%}{p[1]:>12.0%}{p[2]:>13.0%}")