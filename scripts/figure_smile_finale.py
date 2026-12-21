"""Figure finale du smile SPX (photo du 13 novembre 2026, échéance 4 décembre).

Panneau gauche : pourquoi le forward compte. Écart de vol call - put au même strike,
avant (spot et q = 1,3 % supposé) et après (forward tiré de la parité).
Panneau droit : le smile hors de la monnaie, avec la fourchette bid-ask en vol,
la parabole ajustée près de la monnaie et les trois mesures.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def pct(x, d=1):
    """Pourcentage à la française : 0.013 -> '1,3 %'."""
    return f"{x * 100:.{d}f} %".replace(".", ",")


from src.smile import call_put_gap, forward_from_parity, implied_rates, otm_smile_bid_ask, smile_metrics

df = pd.read_csv(ROOT / "data" / "chain_SPX_20261113.csv")
S, T = float(df["S"].iloc[0]), float(df["T"].iloc[0])
r, q_suppose = float(df["r"].iloc[0]), float(df["q"].iloc[0])
echeance = df["expiry"].iloc[0]

F, DF, n = forward_from_parity(df, S, DF=np.exp(-r * T))
_, q_impl = implied_rates(F, DF, S, T)
s = otm_smile_bid_ask(df, F, DF, T)
m = smile_metrics(s["k"], s["iv"])
g = call_put_gap(df, S, T, r, q_suppose, F, DF)

largeur = (s["iv_ask"] - s["iv_bid"]) * 100
pres = np.abs(s["k"]) < 0.05
print(f"Forward {F:.2f} (spot {S:.2f}) | q implicite {q_impl:.2%} contre {q_suppose:.2%} supposé")
print(f"Écart call - put sur {len(g)} strikes (±3 %) : avant {g['avant'].mean()*100:+.2f} pt,"
      f" après {g['apres'].mean()*100:+.2f} pt (max |après| {np.abs(g['apres']).max()*100:.2f} pt)")
print(f"{len(s)} strikes avec vol bid, milieu et ask ; fourchette en vol : médiane {largeur.median():.2f} pt,"
      f" près de la monnaie {largeur[pres].median():.2f} pt")
print(f"Vol ATM {m['atm']:.2%} | skew {m['skew']:.3f} | convexité {m['convexite']:.2f}")

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.6]})

# Panneau gauche : avant / après
ax1.plot(g["strike"], g["avant"] * 100, "s-", ms=4, color="tab:red",
         label=f"avant : spot, q supposé {pct(q_suppose)}")
ax1.plot(g["strike"], g["apres"] * 100, "o-", ms=4, color="tab:green",
         label=f"après : forward de la parité (q implicite {pct(q_impl, 2)})")
ax1.axhline(0, color="black", lw=0.8)
ax1.axvline(S, ls=":", color="grey", lw=0.8)
ax1.set_xlabel("strike")
ax1.set_ylabel("vol du call − vol du put (points)")
ax1.set_title("Le bon forward ferme l'écart call − put")
ax1.legend(fontsize=8)

# Panneau droit : smile final
x = s["k"].to_numpy()
ax2.fill_between(x, s["iv_bid"] * 100, s["iv_ask"] * 100, color="tab:blue", alpha=0.2,
                 label="fourchette bid − ask en vol")
for kind, mk in [("put", "x"), ("call", "o")]:
    d = s[s["type"] == kind]
    ax2.plot(d["k"], d["iv"] * 100, mk, ms=3, label=f"{kind}s hors de la monnaie (milieu)")
# la parabole n'est tracée que là où il y a des données (pas d'extrapolation)
kk = np.linspace(max(-0.10, x.min()), min(0.10, x.max()), 200)
ax2.plot(kk, np.polyval(m["parabole"], kk) * 100, "-", color="black", lw=1.2,
         label="parabole ajustée sur |k| < 0,10")
ax2.plot(0, m["atm"] * 100, "D", color="black", ms=6)
ax2.axvline(0, ls="--", lw=0.8, color="black")
milliers = lambda x: f"{x:,.0f}".replace(",", " ")      # 7601.4 -> '7 601'
encart = (f"ATM {pct(m['atm'])}   skew {m['skew']:.2f}   convexité {m['convexite']:.1f}".replace(".", ",")
          + f"\nF = {milliers(F)}  (S = {milliers(S)}),  T = {T*365:.0f} jours")
ax2.text(0.02, 0.05, encart, transform=ax2.transAxes, fontsize=9, va="bottom",
         bbox=dict(boxstyle="round", fc="white", ec="grey"))
ax2.set_xlabel("log-moneyness k = ln(K/F)")
ax2.set_ylabel("vol implicite (%)")
ax2.set_title(f"SPX, smile au {echeance} (photo du 13 nov. 2026)")
ax2.legend(fontsize=8, loc="upper right")

fig.text(0.01, 0.01, "Source : options SPX, Yahoo Finance, 13 nov. 2026. Modèle de Black-76, "
         "DF au T-bill 3 mois.", fontsize=7, color="grey")
fig.tight_layout(rect=(0, 0.03, 1, 1))
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "smile_final.png", dpi=150)
print("Figure : figures/smile_final.png")
if "--no-show" not in sys.argv:
    plt.show()
