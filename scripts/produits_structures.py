"""Coupons justes d'un reverse convertible et d'un autocall selon la volatilité.

Lance depuis le dossier du projet :
    .\\.venv\\Scripts\\python.exe scripts\\produits_structures.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # pour importer src

from src.bs import bs_price
from src.structured import autocall_fair_coupon, autocall_value, rc_fair_coupon

r, q, spread = 0.025, 0.025, 0.0075     # hypothèses rondes, pas des cours de marché
print("Hypothèses : r 2,5 %, dividendes 2,5 %, spread de la banque 0,75 %, marge 1 (RC) ou 2 (autocall)")
print("\nREVERSE CONVERTIBLE 1 an")
for vol in (0.15, 0.20, 0.25, 0.30):
    print(f"  vol {vol:.0%} : put {bs_price(100,100,1,r,q,vol,'put'):5.2f}  coupon {rc_fair_coupon(1,r,q,vol,spread,1):6.2%}")
print("\nAUTOCALL 5 ans : rappel 100 %, coupon 70 % (mémoire), protection 60 %")
for vol in (0.15, 0.20, 0.25, 0.30):
    c = autocall_fair_coupon(98, 5, r, q, vol, funding=spread)
    v, e, s = autocall_value(c, 5, r, q, vol, funding=spread)
    print(f"  vol {vol:.0%} : coupon {c:6.2%}  rappel an 1 {s['rappel_par_an'][0]:.0%}  jusqu'au bout {s['va_jusqu_au_bout']:.0%}"
          f"  perte {s['proba_perte']:.1%}  remb. moyen si perte {s['remboursement_moyen_si_perte']:.0f}  durée {s['duree_moyenne']:.1f} ans  (erreur {e:.2f})")
