import numpy as np
import pytest

from src.greeks import delta, gamma, vega
from src.numeric_greeks import delta_num, gamma_num, vega_num

# Grille S x K x T, hors des zones où les grecques sont quasi nulles
# (loin de la monnaie à très courte échéance, un écart relatif n'a plus de sens)
S, K, T = np.meshgrid(np.linspace(80.0, 120.0, 9), [90.0, 100.0, 110.0],
                      [0.25, 0.5, 1.0, 2.0], indexing="ij")
MARCHE = dict(r=0.03, q=0.01, sigma=0.25)
TOLERANCE = 1e-4


def ecart_relatif(numerique, analytique):
    return np.max(np.abs(numerique - analytique) / np.abs(analytique))


@pytest.mark.parametrize("kind", ["call", "put"])
def test_delta_numerique(kind):
    assert ecart_relatif(delta_num(S, K, T, **MARCHE, kind=kind),
                         delta(S, K, T, **MARCHE, kind=kind)) < TOLERANCE


@pytest.mark.parametrize("kind", ["call", "put"])
def test_gamma_numerique(kind):
    assert ecart_relatif(gamma_num(S, K, T, **MARCHE, kind=kind),
                         gamma(S, K, T, **MARCHE, kind=kind)) < TOLERANCE


@pytest.mark.parametrize("kind", ["call", "put"])
def test_vega_numerique(kind):
    assert ecart_relatif(vega_num(S, K, T, **MARCHE, kind=kind),
                         vega(S, K, T, **MARCHE, kind=kind)) < TOLERANCE


def test_pas_trop_petit_degrade_gamma():
    # Avec un pas minuscule, l'erreur d'arrondi (divisée par h²) explose
    bon = ecart_relatif(gamma_num(S, K, T, **MARCHE, h_rel=1e-4), gamma(S, K, T, **MARCHE))
    mauvais = ecart_relatif(gamma_num(S, K, T, **MARCHE, h_rel=1e-7), gamma(S, K, T, **MARCHE))
    assert mauvais > 100 * bon