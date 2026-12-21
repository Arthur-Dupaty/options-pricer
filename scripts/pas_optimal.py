"""Écart relatif maximal entre grecques numériques et analytiques selon le pas h."""
import numpy as np

from src.greeks import delta, gamma
from src.numeric_greeks import delta_num, gamma_num

S, K, T = np.meshgrid(np.linspace(80.0, 120.0, 9), [90.0, 100.0, 110.0],
                      [0.25, 0.5, 1.0, 2.0], indexing="ij")
MARCHE = dict(r=0.03, q=0.01, sigma=0.25)

print(f"{'pas h (en % de S)':>18} | {'écart delta':>12} | {'écart gamma':>12}")
for h_rel in [1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7]:
    e_delta = np.max(np.abs(delta_num(S, K, T, **MARCHE, h_rel=h_rel) - delta(S, K, T, **MARCHE))
                     / np.abs(delta(S, K, T, **MARCHE)))
    e_gamma = np.max(np.abs(gamma_num(S, K, T, **MARCHE, h_rel=h_rel) - gamma(S, K, T, **MARCHE))
                     / np.abs(gamma(S, K, T, **MARCHE)))
    print(f"{h_rel * 100:>17.5f}% | {e_delta:>12.2e} | {e_gamma:>12.2e}")