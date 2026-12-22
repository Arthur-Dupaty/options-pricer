import numpy as np
import pytest

from src.bs import bs_price
from src.structured import (autocall_cashflows, autocall_fair_coupon, autocall_value,
                            rc_fair_coupon, rc_payoff)


def test_rc_gains_a_l_echeance():
    assert rc_payoff([1.3, 1.0, 0.5], 0.08) == pytest.approx([108, 108, 58])


def test_rc_reconstitue_100():
    c, df = rc_fair_coupon(1, 0.025, 0.025, 0.2), np.exp(-0.025)
    assert 100 * (1 + c) * df - bs_price(100, 100, 1, 0.025, 0.025, 0.2, "put") == pytest.approx(100)


def test_rc_coupon_monte_avec_la_vol():
    assert rc_fair_coupon(1, 0.025, 0.025, 0.3) > rc_fair_coupon(1, 0.025, 0.025, 0.2)


@pytest.mark.parametrize("perf, attendu, fin", [
    ([1.05, 1, 1, 1, 1], [107, 0, 0, 0, 0], 1),              # rappel la 1re année
    ([0.8, 1.0, 1, 1, 1], [7, 107, 0, 0, 0], 2),              # coupon, puis rappel
    ([0.65, 0.65, 0.75, 0.8, 0.9], [0, 0, 21, 7, 107], 5),    # mémoire : 3 coupons d'un coup
    ([0.65, 0.6, 0.6, 0.6, 0.65], [0, 0, 0, 0, 100], 5),      # protégé, aucun coupon
    ([0.9, 0.8, 0.7, 0.6, 0.5], [7, 7, 7, 0, 50], 5),         # sous 60 % : toute la baisse
])
def test_autocall_scenarios_a_la_main(perf, attendu, fin):
    chemins = 100 * np.array([[1.0] + perf])
    flux, f = autocall_cashflows(chemins, 0.07)
    assert flux[0] == pytest.approx(attendu)
    assert f[0] == fin


def test_autocall_sans_rappel_ni_coupon_egale_formule():
    """Sans rappel ni coupon : obligation - put(60) - 40 puts digitaux, prix connus."""
    T, r, q, s = 5, 0.025, 0.025, 0.2
    v, err, _ = autocall_value(0.0, T, r, q, s, call_level=99, coupon_level=99)
    e = 0.001
    put60 = bs_price(100, 60, T, r, q, s, "put")
    digital = (bs_price(100, 60 + e, T, r, q, s, "put") - bs_price(100, 60 - e, T, r, q, s, "put")) / (2 * e)
    assert abs(v - (100 * np.exp(-r * T) - put60 - 40 * digital)) < 4 * err


def test_autocall_fair_coupon_redonne_la_cible():
    c = autocall_fair_coupon(98, 5, 0.025, 0.025, 0.2, n_paths=20_000)
    assert autocall_value(c, 5, 0.025, 0.025, 0.2, n_paths=20_000)[0] == pytest.approx(98)
