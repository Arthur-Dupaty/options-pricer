import math

import numpy as np
import pytest

from src.black76 import black76_price
from src.bs import norm_cdf


def test_formule_explicite():
    F, K, T, r, sigma = 80.0, 75.0, 0.5, 0.03, 0.45   # exemple : future de gaz
    d1 = (math.log(F / K) + 0.5 * sigma**2 * T) / (sigma * math.sqrt(T))
    d2 = d1 - sigma * math.sqrt(T)
    attendu = math.exp(-r * T) * (F * norm_cdf(d1) - K * norm_cdf(d2))
    assert black76_price(F, K, T, r, sigma) == pytest.approx(float(attendu), abs=1e-12)


def test_parite_call_put_sur_future():
    # Call - put = e^(-rT) (F - K) : le forward sur future, actualisé
    F, T, r, sigma = 80.0, 0.5, 0.03, 0.45
    K = np.linspace(50.0, 110.0, 13)
    ecart = black76_price(F, K, T, r, sigma, "call") - black76_price(F, K, T, r, sigma, "put")
    assert np.allclose(ecart, math.exp(-r * T) * (F - K), atol=1e-10)