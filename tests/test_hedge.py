import numpy as np
import pytest

from src.bs import bs_price
from src.hedge import gamma_theta_approx, gbm_paths, hedge_short_option

S0, K, T, R, Q, SIG = 100.0, 100.0, 1.0, 0.05, 0.0, 0.20


def test_gbm_forme_et_depart():
    P = gbm_paths(S0, 0.05, 0.0, 0.2, T, 252, n_paths=3, seed=1)
    assert P.shape == (3, 253)
    assert np.all(P[:, 0] == S0)
    assert np.all(P > 0)


def test_gbm_reproductible():
    a = gbm_paths(S0, 0.05, 0.0, 0.2, T, 50, seed=7)
    b = gbm_paths(S0, 0.05, 0.0, 0.2, T, 50, seed=7)
    assert np.array_equal(a, b)


def test_gbm_moyenne_du_cours_final():
    # E[S_T] = S0 * exp((mu - q) T) ; 20 000 chemins, tolérance de 4 écarts-types
    P = gbm_paths(S0, 0.05, 0.01, 0.2, T, 1, n_paths=20_000, seed=3)
    ST = P[:, -1]
    attendu = S0 * np.exp(0.04)
    assert abs(ST.mean() - attendu) < 4 * ST.std() / np.sqrt(len(ST))


def test_pnl_initial_nul():
    p = gbm_paths(S0, 0.05, 0.0, 0.2, T, 52, seed=2)[0]
    res = hedge_short_option(p, K, T, R, Q, SIG)
    assert res.pnl_path[0] == pytest.approx(0.0, abs=1e-12)
    assert res.premium == pytest.approx(10.4506, abs=1e-4)
    assert res.delta[-1] == 0.0


@pytest.mark.parametrize("kind,k", [("call", 100.0), ("call", 90.0), ("put", 100.0), ("put", 110.0)])
def test_volatilite_nulle_exact(kind, k):
    # Cours sans aléa qui croît au taux r - q : la couverture ne gagne ni ne perd rien.
    # Le vendeur garde la prime moins la valeur actualisée du payoff au forward.
    r, q = 0.03, 0.02
    p = gbm_paths(S0, r, q, 0.0, T, 100)[0]
    F = S0 * np.exp((r - q) * T)
    payoff = max(F - k, 0.0) if kind == "call" else max(k - F, 0.0)
    res = hedge_short_option(p, k, T, r, q, SIG, kind)
    assert res.pnl * np.exp(-r * T) == pytest.approx(res.premium - np.exp(-r * T) * payoff, abs=1e-9)


def test_approximation_gamma_theta():
    # Le P&L de chaque pas suit ½ Γ S² (σ² dt − R²) : corrélation > 0,99 sur un chemin quotidien
    p = gbm_paths(S0, 0.05, 0.0, 0.2, T, 252, seed=42)[0]
    res = hedge_short_option(p, K, T, R, Q, SIG)
    approx = gamma_theta_approx(p, K, T, R, Q, SIG)
    reel = np.diff(res.pnl_path)
    assert np.corrcoef(approx, reel)[0, 1] > 0.99
    assert abs(approx.sum() - reel.sum()) < 0.1


def test_couverture_plus_frequente_plus_precise():
    # Même volatilité réalisée qu'implicite : P&L centré sur 0, dispersion qui baisse avec le nombre de pas
    std = []
    for n in (52, 252):
        P = gbm_paths(S0, 0.05, 0.0, 0.2, T, n, n_paths=300, seed=1)
        pnl = np.array([hedge_short_option(x, K, T, R, Q, SIG).pnl for x in P])
        assert abs(pnl.mean()) < 4 * pnl.std() / np.sqrt(len(pnl))
        std.append(pnl.std())
    assert std[1] < std[0]


def test_kind_invalide():
    p = gbm_paths(S0, 0.05, 0.0, 0.2, T, 10, seed=0)[0]
    with pytest.raises(ValueError):
        hedge_short_option(p, K, T, R, Q, SIG, kind="spot")
