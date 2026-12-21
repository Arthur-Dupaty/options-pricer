"""Black-76 : options européennes sur futures (énergie, taux, matières premières)."""
from src.bs import bs_price


def black76_price(F, K, T, r, sigma, kind="call"):
    """Prix d'une option sur future de prix F.

    Black-76 = Black-Scholes appliqué au future : un future ne coûte rien à porter,
    donc son « rendement » vaut exactement le taux sans risque (q = r).
    Prix = e^(-rT) [F N(d1) - K N(d2)] pour un call.
    """
    return bs_price(F, K, T, r, r, sigma, kind)