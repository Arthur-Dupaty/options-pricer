"""Vol implicite sur la chaîne SPX figée : notre solveur contre celle de Yahoo."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))  # pour pouvoir importer src depuis scripts/

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from src.implied_vol import implied_vol, bornes_arbitrage

# 1. Chargement de la photo du 13 novembre
df = pd.read_csv(ROOT / "data" / "chain_SPX_20261113.csv")
S, r, q, T = (float(df[c].iloc[0]) for c in ["S", "r", "q", "T"])
print(f"S = {S:.2f} | r = {r:.4f} | q = {q:.4f} | T = {T*365:.0f} jours | échéance {df['expiry'].iloc[0]}")

# 2. Strikes entre 80 % et 120 % du spot
df = df[(df["strike"] > 0.8 * S) & (df["strike"] < 1.2 * S)].copy()

# 3. Vol implicite au prix milieu, avec diagnostic quand c'est impossible
def calc(row):
    p = dict(S=S, K=row["strike"], T=T, r=r, q=q)
    basse, haute = bornes_arbitrage(**p, kind=row["type"])
    if row["mid"] <= basse:
        return np.nan, "sous la borne basse"
    if row["mid"] >= haute:
        return np.nan, "au-dessus de la borne haute"
    v = implied_vol(row["mid"], **p, kind=row["type"])
    return v, ("ok" if not np.isnan(v) else "autre")

df[["iv", "diag"]] = df.apply(lambda x: pd.Series(calc(x)), axis=1)
print(len(df), "options gardées")
print(df["diag"].value_counts())

# 4. Comparaison avec Yahoo, en points de vol
ok = df["iv"].notna()
ecart = (df.loc[ok, "iv"] - df.loc[ok, "impliedVolatility"]) * 100
print(f"Écart moyen avec Yahoo : {ecart.mean():+.2f} pt | écart absolu moyen : {ecart.abs().mean():.2f} pt")

# 5. Call contre put au même strike, près de la monnaie
c = df[(df["type"] == "call") & ok].set_index("strike")["iv"]
p = df[(df["type"] == "put") & ok].set_index("strike")["iv"]
commun = c.index.intersection(p.index)
pres = [k for k in commun if 0.95 * S < k < 1.05 * S]
if pres:
    print(f"Call moins put, même strike, près de la monnaie : {((c[pres] - p[pres]) * 100).mean():+.2f} pt en moyenne")

# 6. Le graphique
fig, ax = plt.subplots(figsize=(8, 5))
for kind, m in [("call", "o"), ("put", "x")]:
    d = df[(df["type"] == kind) & ok]
    ax.plot(d["strike"], d["iv"] * 100, m, ms=4, label=f"{kind} (notre solveur)")
y = df[ok].sort_values("strike")
ax.plot(y["strike"], y["impliedVolatility"] * 100, ".", ms=2, color="grey", label="Yahoo")
ax.axvline(S, ls="--", lw=0.8, color="black", label="spot")
ax.set_xlabel("Strike")
ax.set_ylabel("Vol implicite (%)")
ax.set_title(f"SPX, vol implicite au {df['expiry'].iloc[0]} ({T*365:.0f} jours)")
ax.legend()
fig.tight_layout()
(ROOT / "figures").mkdir(exist_ok=True)
fig.savefig(ROOT / "figures" / "iv_chaine.png", dpi=150)
plt.show()