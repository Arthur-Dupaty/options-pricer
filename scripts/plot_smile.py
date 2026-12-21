"""Smile du SPX sur la photo du 13 novembre : forward par la parité, vols hors de la monnaie."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # pour importer src depuis scripts/

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.smile import forward_from_parity, implied_rates, otm_smile, smile_metrics

# 1. La chaîne figée
df = pd.read_csv(ROOT / "data" / "chain_SPX_20261113.csv")
S, T = float(df["S"].iloc[0]), float(df["T"].iloc[0])
print(f"S = {S:.2f} | T = {T*365:.0f} jours | échéance {df['expiry'].iloc[0]}")

# 2. Forward par la parité, sans hypothèse de dividende
#    a) tout par régression : le forward est solide, le taux ne l'est pas
F_reg, DF_reg, n = forward_from_parity(df, S)
r_reg, q_reg = implied_rates(F_reg, DF_reg, S, T)
print(f"Régression sur {n} strikes : F = {F_reg:.2f} | r = {r_reg:.2%} | q = {q_reg:.2%}  (r peu fiable)")
#    b) DF pris au taux de marché (T-bill 3 mois), F déduit strike par strike
r = float(df["r"].iloc[0])
F, DF, n = forward_from_parity(df, S, DF=np.exp(-r * T))
_, q = implied_rates(F, DF, S, T)
print(f"DF au taux de marché (r = {r:.2%}) : F = {F:.2f} | q implicite = {q:.2%}"
      f"  (hypothèse de S04 : q = {df['q'].iloc[0]:.2%})")

# 3. Une vol par strike, avec l'option hors de la monnaie
s = otm_smile(df, F, DF, T)
print(f"{len(s)} vols calculées ({(s['type']=='put').sum()} puts, {(s['type']=='call').sum()} calls)")

# 4. Les trois mesures
m = smile_metrics(s["k"], s["iv"])
print(f"Vol ATM : {m['atm']:.2%} | skew : {m['skew']:.3f} (soit {m['skew']*0.01*100:+.2f} pt de vol pour +1 % de k)"
      f" | convexité : {m['convexite']:.2f}")

# 5. La figure
fig, ax = plt.subplots(figsize=(8, 5))
for kind, mk in [("put", "x"), ("call", "o")]:
    d = s[s["type"] == kind]
    ax.plot(d["k"], d["iv"] * 100, mk, ms=4, label=f"{kind}s hors de la monnaie")
ax.axvline(0, ls="--", lw=0.8, color="black", label="forward (k = 0)")
ax.set_xlabel("log-moneyness k = ln(K/F)")
ax.set_ylabel("vol implicite (%)")
ax.set_title(f"SPX, smile au {df['expiry'].iloc[0]} ({T*365:.0f} jours) | ATM {m['atm']:.1%}, skew {m['skew']:.2f}")
ax.legend()
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "smile.png", dpi=150)
print("Figure : figures/smile.png")
if "--no-show" not in sys.argv:
    plt.show()
