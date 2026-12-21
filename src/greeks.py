"""Grecques analytiques de Black-Scholes-Merton (dividende continu q)."""
from math import pi, sqrt

import numpy as np

from src.bs import norm_cdf


def norm_pdf(x):
    """Densité de la loi normale centrée réduite : n(x)."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x**2) / sqrt(2.0 * pi)


def _prepare(S, K, T, r, q, sigma, kind):
    """Vérifie les paramètres et renvoie les quantités communes à toutes les grecques."""
    if kind not in ("call", "put"):
        raise ValueError(f"kind doit valoir 'call' ou 'put', pas {kind!r}")
    S, K, T, r, q, sigma = (np.asarray(x, dtype=float) for x in (S, K, T, r, q, sigma))
    if np.any(T <= 0) or np.any(sigma <= 0):
        raise ValueError("T et sigma doivent être strictement positifs")

    vol_sqrt_t = sigma * np.sqrt(T)
    d1 = (np.log(S / K) + (r - q + 0.5 * sigma**2) * T) / vol_sqrt_t
    d2 = d1 - vol_sqrt_t
    return S, K, T, r, q, sigma, d1, d2


def _sortie(x):
    """Renvoie un float pour une entrée scalaire, un tableau sinon (comme bs_price)."""
    return float(x) if np.ndim(x) == 0 else x


def delta(S, K, T, r, q, sigma, kind="call"):
    """Variation du prix pour +1 € sur le sous-jacent."""
    S, K, T, r, q, sigma, d1, d2 = _prepare(S, K, T, r, q, sigma, kind)
    if kind == "call":
        res = np.exp(-q * T) * norm_cdf(d1)
    else:
        res = np.exp(-q * T) * (norm_cdf(d1) - 1.0)
    return _sortie(res)


def gamma(S, K, T, r, q, sigma, kind="call"):
    """Variation du delta pour +1 € sur le sous-jacent (identique pour call et put)."""
    S, K, T, r, q, sigma, d1, d2 = _prepare(S, K, T, r, q, sigma, kind)
    res = np.exp(-q * T) * norm_pdf(d1) / (S * sigma * np.sqrt(T))
    return _sortie(res)


def vega(S, K, T, r, q, sigma, kind="call"):
    """Variation du prix pour +1 point de volatilité (d'où la division par 100)."""
    S, K, T, r, q, sigma, d1, d2 = _prepare(S, K, T, r, q, sigma, kind)
    res = S * np.exp(-q * T) * norm_pdf(d1) * np.sqrt(T) / 100.0
    return _sortie(res)


def theta(S, K, T, r, q, sigma, kind="call"):
    """Variation du prix quand le temps passe, PAR AN (diviser par 365 pour un jour)."""
    S, K, T, r, q, sigma, d1, d2 = _prepare(S, K, T, r, q, sigma, kind)
    s_actu = S * np.exp(-q * T)
    k_actu = K * np.exp(-r * T)
    erosion = -s_actu * norm_pdf(d1) * sigma / (2.0 * np.sqrt(T))  # coût du temps, commun
    if kind == "call":
        res = erosion - r * k_actu * norm_cdf(d2) + q * s_actu * norm_cdf(d1)
    else:
        res = erosion + r * k_actu * norm_cdf(-d2) - q * s_actu * norm_cdf(-d1)
    return _sortie(res)


def rho(S, K, T, r, q, sigma, kind="call"):
    """Variation du prix pour +1 point de taux sans risque (d'où la division par 100)."""
    S, K, T, r, q, sigma, d1, d2 = _prepare(S, K, T, r, q, sigma, kind)
    k_actu_t = K * T * np.exp(-r * T)
    if kind == "call":
        res = k_actu_t * norm_cdf(d2) / 100.0
    else:
        res = -k_actu_t * norm_cdf(-d2) / 100.0
    return _sortie(res)