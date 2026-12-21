import numpy as np
import pandas as pd
import pytest

from src.black76 import black76_price
from src.data import synthetic_chain
from src.smile import forward_from_parity, implied_rates, otm_smile, smile_metrics


def chaine_black76(vol_de_k, F=7600.0, T=21 / 365, r=0.04, largeur=0.15, n=61):
    """Chaîne fictive : calls et puts sur une grille de strikes, prix Black-76
    avec une vol qui dépend de k = ln(K/F)."""
    K = np.linspace(F * (1 - largeur), F * (1 + largeur), n)
    sigma = vol_de_k(np.log(K / F))
    morceaux = [pd.DataFrame({"type": t, "strike": K,
                              "mid": black76_price(F, K, T, r, sigma, t)})
                for t in ("call", "put")]
    return pd.concat(morceaux, ignore_index=True), F, np.exp(-r * T), T


def test_parite_retrouve_forward_et_actualisation():
    S, T, r, q = 7600.0, 30 / 365, 0.045, 0.013
    ch = synthetic_chain(S=S, T=T, r=r, q=q)
    F, DF, n = forward_from_parity(ch, S)
    assert F == pytest.approx(S * np.exp((r - q) * T), abs=1e-8)
    assert DF == pytest.approx(np.exp(-r * T), abs=1e-10)
    assert n >= 3
    assert implied_rates(F, DF, S, T) == pytest.approx((r, q), abs=1e-8)


def test_parite_avec_actualisation_connue():
    S, T, r, q = 7600.0, 30 / 365, 0.045, 0.013
    ch = synthetic_chain(S=S, T=T, r=r, q=q)
    F, DF, _ = forward_from_parity(ch, S, DF=np.exp(-r * T))
    assert F == pytest.approx(S * np.exp((r - q) * T), abs=1e-8)
    assert DF == np.exp(-r * T)


def test_parite_refuse_trop_peu_de_strikes():
    ch = synthetic_chain()
    with pytest.raises(ValueError):
        forward_from_parity(ch, spot=1.0)          # aucun strike près de 1


def test_vol_plate_donne_smile_plat():
    ch, F, DF, T = chaine_black76(lambda k: np.full_like(k, 0.20))
    s = otm_smile(ch, F, DF, T)
    assert len(s) == 61                               # un point par strike
    assert np.allclose(s["iv"], 0.20, atol=1e-6)
    m = smile_metrics(s["k"], s["iv"])
    assert m["atm"] == pytest.approx(0.20, abs=1e-6)
    assert m["skew"] == pytest.approx(0.0, abs=1e-6)


def test_options_hors_de_la_monnaie():
    ch, F, DF, T = chaine_black76(lambda k: np.full_like(k, 0.20))
    s = otm_smile(ch, F, DF, T)
    assert (s.loc[s["strike"] < F, "type"] == "put").all()
    assert (s.loc[s["strike"] >= F, "type"] == "call").all()


def test_skew_lineaire_retrouve():
    ch, F, DF, T = chaine_black76(lambda k: 0.20 - 0.5 * k)
    s = otm_smile(ch, F, DF, T)
    m = smile_metrics(s["k"], s["iv"])
    assert m["skew"] == pytest.approx(-0.5, abs=1e-6)
    assert m["atm"] == pytest.approx(0.20, abs=1e-6)
    assert m["convexite"] == pytest.approx(0.0, abs=1e-5)


def test_convexite_retrouvee():
    ch, F, DF, T = chaine_black76(lambda k: 0.20 - 0.3 * k + 2.0 * k ** 2)
    s = otm_smile(ch, F, DF, T)
    m = smile_metrics(s["k"], s["iv"])
    assert m["convexite"] == pytest.approx(2.0, abs=1e-4)
