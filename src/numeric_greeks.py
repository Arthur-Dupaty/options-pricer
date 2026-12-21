"""Grecques numériques par différences finies centrées, à partir de bs_price.

Principe d'un desk : on « choque » un paramètre, on reprice, et on regarde
de combien le prix a bougé (bump and reprice).
"""
from src.bs import bs_price

H_REL = 1e-4      # pas sur S, en proportion de S (1e-4 = 0,01 % du cours)
H_SIGMA = 1e-4    # pas sur sigma (1e-4 = 0,01 point de volatilité)


def delta_num(S, K, T, r, q, sigma, kind="call", h_rel=H_REL):
    """(prix(S+h) - prix(S-h)) / 2h : pente du prix en S."""
    h = h_rel * S
    haut = bs_price(S + h, K, T, r, q, sigma, kind)
    bas = bs_price(S - h, K, T, r, q, sigma, kind)
    return (haut - bas) / (2 * h)


def gamma_num(S, K, T, r, q, sigma, kind="call", h_rel=H_REL):
    """Formule à trois points : (prix(S+h) - 2 prix(S) + prix(S-h)) / h²."""
    h = h_rel * S
    haut = bs_price(S + h, K, T, r, q, sigma, kind)
    milieu = bs_price(S, K, T, r, q, sigma, kind)
    bas = bs_price(S - h, K, T, r, q, sigma, kind)
    return (haut - 2 * milieu + bas) / h**2


def vega_num(S, K, T, r, q, sigma, kind="call", h=H_SIGMA):
    """Dérivée en sigma par différence centrée, ramenée à 1 point de vol (÷ 100)."""
    haut = bs_price(S, K, T, r, q, sigma + h, kind)
    bas = bs_price(S, K, T, r, q, sigma - h, kind)
    return (haut - bas) / (2 * h) / 100.0