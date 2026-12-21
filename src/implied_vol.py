"""Volatilité implicite : Newton-Raphson, avec des garde-fous."""
from math import exp, isnan, nan

from src.bs import bs_price
from src.greeks import vega

SIGMA_MIN, SIGMA_MAX = 1e-4, 5.0   # volatilités extrêmes acceptées (0,01 % à 500 %)


def bornes_arbitrage(S, K, T, r, q, kind="call"):
    """Bornes de non-arbitrage du prix d'une option européenne."""
    s_actu = S * exp(-q * T)
    k_actu = K * exp(-r * T)
    if kind == "call":
        return max(0.0, s_actu - k_actu), s_actu
    return max(0.0, k_actu - s_actu), k_actu


def _dichotomie(prix, S, K, T, r, q, kind, tol=1e-10, max_iter=200):
    """Filet de sécurité : le prix croît avec sigma, on coupe l'intervalle en deux."""
    bas, haut = SIGMA_MIN, SIGMA_MAX
    if not (bs_price(S, K, T, r, q, bas, kind) <= prix <= bs_price(S, K, T, r, q, haut, kind)):
        return nan
    for _ in range(max_iter):
        milieu = 0.5 * (bas + haut)
        if bs_price(S, K, T, r, q, milieu, kind) < prix:
            bas = milieu
        else:
            haut = milieu
        if haut - bas < tol:
            break
    return 0.5 * (bas + haut)


def implied_vol(prix, S, K, T, r, q, kind="call", tol=1e-10, max_iter=50):
    """Volatilité sigma telle que bs_price(..., sigma) = prix. NaN si aucune n'existe."""
    borne_basse, borne_haute = bornes_arbitrage(S, K, T, r, q, kind)
    if not (borne_basse < prix < borne_haute):
        return nan                      # prix impossible sans arbitrage

    sigma = 0.20                        # point de départ : 20 %
    for _ in range(max_iter):
        ecart = bs_price(S, K, T, r, q, sigma, kind) - prix
        if abs(ecart) < tol:
            return sigma
        derivee = vega(S, K, T, r, q, sigma, kind) * 100.0   # dPrix/dsigma (vega est par point)
        if derivee < 1e-8:
            break                       # vega quasi nul : Newton n'avance plus
        sigma = sigma - ecart / derivee
        if not (SIGMA_MIN < sigma < SIGMA_MAX) or isnan(sigma):
            break                       # Newton est sorti de la zone raisonnable
    return _dichotomie(prix, S, K, T, r, q, kind)