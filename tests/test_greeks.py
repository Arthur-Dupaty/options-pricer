import numpy as np
import pytest

from src.greeks import delta, gamma, rho, theta, vega

# Cas de référence du programme : S = K = 100, T = 1 an, r = 5 %, q = 0, sigma = 20 %
REF = dict(S=100.0, K=100.0, T=1.0, r=0.05, q=0.0, sigma=0.20)

# Grille pour les identités (avec un dividende, pour tester aussi q)
S_GRILLE = np.linspace(60.0, 140.0, 17)
PARAM = dict(K=100.0, T=0.75, r=0.03, q=0.02, sigma=0.25)


def test_valeurs_de_reference():
    assert delta(**REF) == pytest.approx(0.6368, abs=1e-4)
    assert gamma(**REF) == pytest.approx(0.01876, abs=1e-5)
    assert vega(**REF) == pytest.approx(0.3752, abs=1e-4)


def test_signes_call_achete():
    assert delta(**REF) > 0
    assert gamma(**REF) > 0
    assert vega(**REF) > 0
    assert theta(**REF) < 0
    assert rho(**REF) > 0


def test_identite_delta():
    # Parité dérivée une fois en S : delta call - delta put = e^(-qT)
    ecart = delta(S_GRILLE, **PARAM, kind="call") - delta(S_GRILLE, **PARAM, kind="put")
    assert np.allclose(ecart, np.exp(-PARAM["q"] * PARAM["T"]), atol=1e-12)


def test_identite_gamma_et_vega():
    # La parité est linéaire en S et ne dépend pas de sigma : mêmes gamma et vega
    assert np.allclose(gamma(S_GRILLE, **PARAM, kind="call"), gamma(S_GRILLE, **PARAM, kind="put"))
    assert np.allclose(vega(S_GRILLE, **PARAM, kind="call"), vega(S_GRILLE, **PARAM, kind="put"))


def test_identite_theta():
    # Parité dérivée par rapport au temps : theta call - theta put = q S e^(-qT) - r K e^(-rT)
    K, T, r, q = PARAM["K"], PARAM["T"], PARAM["r"], PARAM["q"]
    ecart = theta(S_GRILLE, **PARAM, kind="call") - theta(S_GRILLE, **PARAM, kind="put")
    attendu = q * S_GRILLE * np.exp(-q * T) - r * K * np.exp(-r * T)
    assert np.allclose(ecart, attendu, atol=1e-10)


def test_identite_rho():
    # Parité dérivée par rapport à r (par point de taux) : rho call - rho put = K T e^(-rT) / 100
    K, T, r = PARAM["K"], PARAM["T"], PARAM["r"]
    ecart = rho(S_GRILLE, **PARAM, kind="call") - rho(S_GRILLE, **PARAM, kind="put")
    assert np.allclose(ecart, K * T * np.exp(-r * T) / 100.0, atol=1e-12)


@pytest.mark.parametrize("T, sigma", [(0.0, 0.20), (1.0, 0.0)])
def test_parametres_invalides(T, sigma):
    with pytest.raises(ValueError):
        delta(100.0, 100.0, T, 0.05, 0.0, sigma)