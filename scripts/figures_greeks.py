"""Delta et gamma d'un call en fonction de S, pour trois maturités. PNG dans figures/."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")  # écrit les fichiers sans ouvrir de fenêtre
import matplotlib.pyplot as plt
import numpy as np

from src.greeks import delta, gamma

K, r, q, sigma = 100.0, 0.05, 0.0, 0.20
S = np.linspace(50.0, 150.0, 401)
MATURITES = {"1 mois": 1 / 12, "6 mois": 0.5, "2 ans": 2.0}

Path("figures").mkdir(exist_ok=True)

for nom, fonction in [("delta", delta), ("gamma", gamma)]:
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for etiquette, T in MATURITES.items():
        ax.plot(S, fonction(S, K, T, r, q, sigma), label=etiquette)
    ax.axvline(K, color="grey", linestyle="--", linewidth=0.8, label="strike K = 100")
    ax.set_xlabel("Cours du sous-jacent S")
    ax.set_ylabel(nom.capitalize())
    ax.set_title(f"{nom.capitalize()} d'un call (K = 100, r = 5 %, sigma = 20 %)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(f"figures/{nom}.png", dpi=150)
    plt.close(fig)
    print(f"figures/{nom}.png enregistrée")