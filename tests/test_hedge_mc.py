import numpy as np
import pytest

from src.hedge import gbm_paths, hedge_short_option
from src.hedge_mc import hedge_pnl_mc, std_theorique, subsample, summary

S0, K, T, R, SIG = 100.0, 100.0, 1.0, 0.05, 0.20


@pytest.mark.parametrize("kind,q", [("call", 0.0), ("call", 0.02), ("put", 0.0), ("put", 0.02)])
def test_identique_a_la_version_un_chemin(kind, q):
    P = gbm_paths(S0, 0.05, q, 0.25, T, 52, n_paths=20, seed=5)
    attendu = [hedge_short_option(p, K, T, R, q, SIG, kind).pnl for p in P]
    assert hedge_pnl_mc(P, K, T, R, q, SIG, kind) == pytest.approx(attendu, abs=1e-9)


def test_subsample_garde_depart_et_arrivee():
    P = gbm_paths(S0, 0.05, 0.0, SIG, T, 252, n_paths=3, seed=1)
    Q = subsample(P, 12)
    assert Q.shape == (3, 13)
    assert np.array_equal(Q[:, 0], P[:, 0]) and np.array_equal(Q[:, -1], P[:, -1])
    with pytest.raises(ValueError):
        subsample(P, 50)


def test_ecart_type_en_racine_de_n():
    P = gbm_paths(S0, 0.05, 0.0, SIG, T, 208, n_paths=4000, seed=2)
    s52 = summary(hedge_pnl_mc(subsample(P, 52), K, T, R, 0.0, SIG))
    s208 = summary(hedge_pnl_mc(P, K, T, R, 0.0, SIG))
    assert abs(s208["mean"]) < 4 * s208["se"]               # centré sur 0
    assert s52["std"] / s208["std"] == pytest.approx(2.0, rel=0.10)   # 4 fois plus de pas
    assert s208["std"] == pytest.approx(std_theorique(S0, K, T, R, 0.0, SIG, 208), rel=0.10)


def test_signe_selon_la_vol_realisee():
    for vol, signe in ((0.15, 1), (0.25, -1)):
        P = gbm_paths(S0, 0.05, 0.0, vol, T, 52, n_paths=2000, seed=3)
        s = summary(hedge_pnl_mc(P, K, T, R, 0.0, SIG))
        assert signe * s["mean"] > 4 * s["se"]


def test_un_cout_reduit_toujours_le_pnl():
    P = gbm_paths(S0, 0.05, 0.0, SIG, T, 52, n_paths=200, seed=4)
    sans = hedge_pnl_mc(P, K, T, R, 0.0, SIG)
    avec = hedge_pnl_mc(P, K, T, R, 0.0, SIG, cost=0.0005)
    assert np.all(avec < sans)
