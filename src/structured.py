"""Deux produits structurés simples : reverse convertible et autocall.

Tout est exprimé pour un nominal de 100 et un indice parti de 100 (S/S0).
Le client PRÊTE à la banque (obligation) et lui VEND un put : c'est ce put
qui paie le coupon.
"""
import numpy as np

from src.bs import bs_price
from src.hedge import gbm_paths


# ---------- 1. Reverse convertible ----------

def rc_payoff(perf, coupon):
    """Remboursement final pour 100 investis. perf = indice final / indice initial."""
    perf = np.asarray(perf, dtype=float)
    return 100 * np.minimum(perf, 1.0) + 100 * coupon


def rc_fair_coupon(T, r, q, sigma, funding=0.0, margin=0.0):
    """Coupon (payé une fois, à l'échéance) qui donne une valeur de 100 - margin.

    100 - margin = (100 + coupon) x DF - put(K = 100)
    DF utilise r + funding : la banque emprunte au client, à son propre taux.
    Le put, couvert sur le marché, est évalué au taux sans risque r.
    """
    df = np.exp(-(r + funding) * T)
    put = bs_price(100, 100, T, r, q, sigma, "put")
    return (100 - margin - 100 * df + put) / (100 * df)


# ---------- 2. Autocall ----------

def autocall_cashflows(paths, coupon, call_level=1.0, coupon_level=0.7,
                       protection=0.6, memory=True):
    """Flux de l'autocall sur chaque chemin, observations annuelles.

    paths : (n_paths, n_years + 1), cours aux dates d'observation, colonne 0 = départ.
    Renvoie flux (n_paths, n_years) et l'année de fin de chaque chemin.
    """
    perf = paths[:, 1:] / paths[:, [0]]
    n_paths, n = perf.shape
    flux = np.zeros((n_paths, n))
    vivant = np.ones(n_paths, dtype=bool)     # pas encore rappelé
    retard = np.zeros(n_paths)                # coupons manqués (effet mémoire)
    fin = np.full(n_paths, n)

    for j in range(n):
        p = perf[:, j]
        # a) coupon si l'indice est au-dessus de la barrière de coupon
        paye = vivant & (p >= coupon_level)
        flux[paye, j] += 100 * coupon * (1 + (retard[paye] if memory else 0))
        retard[paye] = 0
        retard[vivant & ~paye] += 1
        # b) rappel : le client récupère 100 et le produit s'arrête
        if j < n - 1:
            rappel = vivant & (p >= call_level)
            flux[rappel, j] += 100
            fin[rappel] = j + 1
            vivant &= ~rappel
    # c) échéance : 100 si l'indice est au-dessus de la protection, sinon toute la baisse
    p = perf[:, -1]
    flux[vivant, -1] += np.where(p[vivant] >= protection, 100, 100 * p[vivant])
    return flux, fin


def autocall_value(coupon, T, r, q, sigma, funding=0.0, n_paths=200_000, seed=42, **termes):
    """Valeur aujourd'hui (moyenne actualisée), erreur type et statistiques."""
    paths = gbm_paths(100, r, q, sigma, T, T, n_paths, seed)
    flux, fin = autocall_cashflows(paths, coupon, **termes)
    df = np.exp(-(r + funding) * np.arange(1, T + 1))
    v = flux @ df
    perf_T = paths[:, -1] / 100
    perte = (fin == T) & (perf_T < termes.get("protection", 0.6))
    stats = {
        "rappel_par_an": [float(np.mean(fin == k)) for k in range(1, T)],
        "va_jusqu_au_bout": float(np.mean(fin == T)),
        "proba_perte": float(np.mean(perte)),
        "remboursement_moyen_si_perte": float(100 * perf_T[perte].mean()) if perte.any() else None,
        "duree_moyenne": float(fin.mean()),
    }
    return float(v.mean()), float(v.std() / np.sqrt(n_paths)), stats


def autocall_fair_coupon(target, T, r, q, sigma, **kw):
    """Coupon qui donne la valeur cible. La valeur est affine en coupon : deux points suffisent."""
    v0 = autocall_value(0.0, T, r, q, sigma, **kw)[0]
    v1 = autocall_value(0.10, T, r, q, sigma, **kw)[0]
    return 0.10 * (target - v0) / (v1 - v0)
