import math

import pytest

from src.bs import bs_price
from src.implied_vol import implied_vol, bornes_arbitrage

REF = dict(S=100.0, K=100.0, T=1.0, r=0.05, q=0.0)


@pytest.mark.parametrize("kind", ["call", "put"])
def test_aller_retour_reference(kind):
    prix = bs_price(**REF, sigma=0.20, kind=kind)
    assert implied_vol(prix, **REF, kind=kind) == pytest.approx(0.20, abs=1e-8)


@pytest.mark.parametrize("sigma", [0.05, 0.35, 0.80])
def test_aller_retour_plusieurs_vols(sigma):
    prix = bs_price(100.0, 90.0, 0.5, 0.03, 0.01, sigma)
    assert implied_vol(prix, 100.0, 90.0, 0.5, 0.03, 0.01) == pytest.approx(sigma, abs=1e-8)


def test_filet_de_securite_loin_de_la_monnaie():
    # Call très hors de la monnaie : à 20 %, le vega est minuscule (0,003),
    # Newton saute à plus de 4 000 % de vol, sort de la zone, et la dichotomie prend le relais
    prix = bs_price(100.0, 250.0, 1.0, 0.03, 0.0, 1.0)
    assert implied_vol(prix, 100.0, 250.0, 1.0, 0.03, 0.0) == pytest.approx(1.0, abs=1e-8)


@pytest.mark.parametrize("prix", [-1.0, 0.0, 120.0])
def test_prix_hors_bornes_donne_nan(prix):
    # Un call ne vaut ni moins que 0 ni plus que l'action : aucune volatilité possible
    assert math.isnan(implied_vol(prix, **REF))

S0, R0, Q0 = 100.0, 0.03, 0.01


@pytest.mark.parametrize("kind", ["call", "put"])
@pytest.mark.parametrize("K", [60, 80, 100, 120, 150])
@pytest.mark.parametrize("T", [0.05, 0.5, 2.0])
@pytest.mark.parametrize("sigma", [0.05, 0.2, 0.6, 1.5])
def test_aller_retour_grille(kind, K, T, sigma):
    p = dict(S=S0, K=K, T=T, r=R0, q=Q0)
    prix = bs_price(**p, sigma=sigma, kind=kind)
    basse, haute = bornes_arbitrage(**p, kind=kind)
    # Sans valeur temps, le prix est collé à une borne : la vol n'est pas identifiable.
    if prix - basse < 1e-6 or haute - prix < 1e-6:
        pytest.skip("prix collé à une borne d'arbitrage : vol non identifiable")
    vol = implied_vol(prix, **p, kind=kind)
    assert vol == pytest.approx(sigma, abs=1e-6)

def test_parite_call_put():
    # La parité C - P = S e^{-qT} - K e^{-rT} ne dépend pas de sigma :
    # un call et un put identiques ont la même vol implicite.
    p = dict(S=100.0, K=110.0, T=0.75, r=0.03, q=0.01)
    c = bs_price(**p, sigma=0.27, kind="call")
    put = bs_price(**p, sigma=0.27, kind="put")
    assert implied_vol(c, **p, kind="call") == pytest.approx(
        implied_vol(put, **p, kind="put"), abs=1e-8)


def test_monotonie():
    # Le prix est strictement croissant en sigma : un prix plus élevé donne une vol plus élevée.
    p = dict(S=100.0, K=100.0, T=1.0, r=0.03, q=0.0)
    v1 = implied_vol(10.0, **p, kind="call")
    v2 = implied_vol(10.5, **p, kind="call")
    assert v2 > v1