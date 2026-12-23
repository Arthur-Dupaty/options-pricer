"""Couverture en delta, séance 2 : Monte-Carlo et fréquence de réajustement.

Lance depuis le dossier du projet :
    .\\.venv\\Scripts\\python.exe scripts\\hedge_monte_carlo.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)

import matplotlib.pyplot as plt
import numpy as np

from src.hedge import gbm_paths
from src.hedge_mc import hedge_pnl_mc, std_theorique, subsample, summary

S0, K, T, r, q = 100.0, 100.0, 1.0, 0.05, 0.0
SIG_IMP = 0.20
N_PATHS = 5000
N_FIN = 1008                      # 4 cours par jour ouvré
FREQS = [12, 48, 252, 1008]       # environ : mois, semaine, jour, 4 fois par jour
COST = 0.0005                     # 5 pb du montant échangé
SEED = 42

# 1. Fréquence : les MÊMES chemins, couverts plus ou moins souvent
paths = gbm_paths(S0, 0.05, q, SIG_IMP, T, N_FIN, N_PATHS, seed=SEED)
print(f"1) Vol réalisée = implicite = {SIG_IMP:.0%}, {N_PATHS} chemins (en euros par option)")
print(f"{'réajust.':>8} {'moyenne':>9} {'err.type':>9} {'éc.type':>8} {'théorie':>8} {'pire 5 %':>9} {'moy. avec coût':>15}")
par_freq, stds, couts = {}, [], []
for n in FREQS:
    P = subsample(paths, n)
    pnl = hedge_pnl_mc(P, K, T, r, q, SIG_IMP)
    net = hedge_pnl_mc(P, K, T, r, q, SIG_IMP, cost=COST)
    s = summary(pnl)
    par_freq[n] = pnl
    stds.append(s["std"])
    couts.append((pnl - net).mean())
    print(f"{n:>8} {s['mean']:>+9.4f} {s['se']:>9.4f} {s['std']:>8.4f} "
          f"{std_theorique(S0, K, T, r, q, SIG_IMP, n):>8.4f} {s['q05']:>+9.4f} {net.mean():>+15.4f}")

# 2. Vol réalisée différente de la vol vendue, couverture quotidienne
print(f"\n2) Call vendu à {SIG_IMP:.0%}, 252 réajustements")
print(f"{'vol réal.':>9} {'moyenne':>9} {'éc.type':>8} {'perdants':>9}")
par_vol = {}
for vol in (0.15, 0.20, 0.25):
    pnl = hedge_pnl_mc(gbm_paths(S0, 0.05, q, vol, T, 252, N_PATHS, seed=SEED), K, T, r, q, SIG_IMP)
    s = summary(pnl)
    par_vol[vol] = pnl
    print(f"{vol:>9.0%} {s['mean']:>+9.4f} {s['std']:>8.4f} {s['p_loss']:>9.1%}")



def pct(x):
    """Pourcentage à la française : 0.2 -> '20 %'."""
    return f"{x * 100:.0f} %"


fig, ax = plt.subplots(1, 3, figsize=(15, 4.8))
bins = np.linspace(-5, 5, 81)

for n, nom, coul in ((12, "12 fois par an", "tab:orange"), (252, "chaque jour", "tab:blue")):
    ax[0].hist(par_freq[n], bins=bins, alpha=0.6, color=coul, label=nom)
ax[0].set_title("Couvrir plus souvent resserre le P&L")

ax[1].plot(FREQS, stds, "o-", color="tab:blue", label="risque : écart-type du P&L")
ax[1].plot(FREQS, [std_theorique(S0, K, T, r, q, SIG_IMP, n) for n in FREQS], "--",
           color="grey", label="règle en 1/√n")
ax[1].plot(FREQS, couts, "s-", color="tab:red", label=f"coût moyen ({COST * 1e4:.0f} pb par échange)")
ax[1].set_xscale("log")
ax[1].set_xticks(FREQS, [str(n) for n in FREQS])
ax[1].minorticks_off()
ax[1].set_ylim(bottom=0)
ax[1].set_title("Le risque baisse, le coût monte")
ax[1].set_xlabel("Nombre de réajustements par an")
ax[1].set_ylabel("€ par option")

for (vol, pnl), coul in zip(par_vol.items(), ("tab:green", "tab:blue", "tab:red")):
    ax[2].hist(pnl, bins=bins, alpha=0.5, color=coul, label=f"vol réalisée {pct(vol)}")
ax[2].set_title(f"Call vendu à {pct(SIG_IMP)} : le P&L suit la vol réalisée")

for a in (ax[0], ax[2]):
    a.axvline(0, color="grey", lw=1)
    a.set_xlabel("P&L final (€ par option)")
    a.set_ylabel(f"Nombre de chemins (sur {N_PATHS})")
for a in ax:
    a.legend(fontsize=9)
    a.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
os.makedirs("figures", exist_ok=True)
fig.savefig("figures/hedge_monte_carlo.png", dpi=130)
print("\nFigure : figures/hedge_monte_carlo.png")
