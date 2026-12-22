"""Couverture en delta d'un call vendu sur un chemin simulé (séance 1).

Lance depuis le dossier du projet :
    .\\.venv\\Scripts\\python.exe scripts\\hedge_un_chemin.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # pour importer src depuis scripts/
os.chdir(ROOT)  # la figure va dans figures/ du projet, d'où que tu lances

import matplotlib.pyplot as plt
import numpy as np

from src.hedge import gamma_theta_approx, gbm_paths, hedge_short_option

S0, K, T, r, q = 100.0, 100.0, 1.0, 0.05, 0.0
SIG_IMP = 0.20      # volatilité à laquelle le call est vendu
SIG_REAL = 0.20     # volatilité réalisée du chemin (changer pour 0.15 ou 0.25)
N = 252             # un réajustement par jour ouvré
SEED = 42

path = gbm_paths(S0, mu=0.05, q=q, sigma=SIG_REAL, T=T, n_steps=N, seed=SEED)[0]
res = hedge_short_option(path, K, T, r, q, SIG_IMP, kind="call")
approx = gamma_theta_approx(path, K, T, r, q, SIG_IMP)
vol_realisee = np.std(np.diff(np.log(path)), ddof=1) * np.sqrt(N)

print(f"Prime encaissée      : {res.premium:.4f}")
print(f"Cours final          : {path[-1]:.2f}")
print(f"Vol réalisée mesurée : {vol_realisee:.2%}")
print(f"P&L final            : {res.pnl:+.4f}  ({res.pnl / res.premium:+.1%} de la prime)")
print(f"Somme gamma-thêta    : {approx.sum():+.4f}")
print(f"Corrélation pas à pas: {np.corrcoef(approx, np.diff(res.pnl_path))[0, 1]:.4f}")

os.makedirs("figures", exist_ok=True)
fig, ax = plt.subplots(3, 1, figsize=(9, 9), sharex=True)
ax[0].plot(res.t, path, color="black")
ax[0].axhline(K, ls="--", color="grey", lw=1)
ax[0].set_ylabel("Cours")
ax[0].set_title(f"Call vendu à {SIG_IMP:.0%}, chemin à {SIG_REAL:.0%} de vol réalisée, {N} réajustements")
ax[1].step(res.t[:-1], res.delta[:-1], where="post", color="tab:blue")
ax[1].set_ylabel("Delta détenu")
ax[2].plot(res.t, res.pnl_path, color="tab:green", label="P&L marqué au marché")
ax[2].plot(res.t, np.concatenate([[0.0], np.cumsum(approx)]), ls="--", color="tab:orange",
           label="Somme de ½ Γ S² (σ² dt − R²)")
ax[2].axhline(0, color="grey", lw=1)
ax[2].set_ylabel("P&L (€ par option)")
ax[2].set_xlabel("Temps (années)")
ax[2].legend()
fig.tight_layout()
fig.savefig("figures/hedge_un_chemin.png", dpi=130)
print("Figure : figures/hedge_un_chemin.png")
