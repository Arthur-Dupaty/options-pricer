"""Couverture en delta d'une option vendue, pas à pas, et son P&L.

Le desk vend une option au prix de Black-Scholes calculé avec une volatilité
implicite sigma_imp, puis la couvre en détenant delta actions, réajusté à
chaque pas de temps. Le cours suit un mouvement brownien géométrique dont la
volatilité réalisée peut différer de sigma_imp.
"""
from dataclasses import dataclass

import numpy as np

from src.bs import bs_price
from src.greeks import delta, gamma


def gbm_paths(S0, mu, q, sigma, T, n_steps, n_paths=1, seed=None):
    """Chemins de cours (mouvement brownien géométrique), schéma exact.

    mu : rendement total espéré (dividende compris) ; le cours dérive donc à mu - q.
    Renvoie un tableau de forme (n_paths, n_steps + 1) ; la colonne 0 vaut S0.
    """
    if n_steps < 1 or n_paths < 1:
        raise ValueError("n_steps et n_paths doivent être au moins 1")
    if sigma < 0 or T <= 0:
        raise ValueError("sigma doit être >= 0 et T > 0")
    rng = np.random.default_rng(seed)
    dt = T / n_steps
    z = rng.standard_normal((n_paths, n_steps))
    log_inc = (mu - q - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * z
    log_path = np.concatenate([np.zeros((n_paths, 1)), np.cumsum(log_inc, axis=1)], axis=1)
    return S0 * np.exp(log_path)


@dataclass
class HedgeResult:
    t: np.ndarray        # dates de réajustement, 0 ... T (n_steps + 1 valeurs)
    S: np.ndarray        # cours aux mêmes dates
    delta: np.ndarray    # actions détenues après réajustement (la dernière vaut 0 : on solde)
    cash: np.ndarray     # compte d'espèces après réajustement
    pnl_path: np.ndarray # P&L marqué au marché : espèces + actions - valeur de l'option
    premium: float       # prime encaissée à la vente
    pnl: float           # P&L final, à l'échéance


def hedge_short_option(S, K, T, r, q, sigma_imp, kind="call"):
    """Vend une option à sigma_imp et la couvre en delta le long du chemin S.

    S : un chemin de cours de longueur n_steps + 1 (S[0] = cours initial).
    Chaque pas : le compte d'espèces rapporte r, les actions détenues touchent
    le dividende q, puis on réajuste la position au nouveau delta.
    """
    if kind not in ("call", "put"):
        raise ValueError(f"kind doit valoir 'call' ou 'put', pas {kind!r}")
    S = np.asarray(S, dtype=float)
    n = len(S) - 1
    if n < 1:
        raise ValueError("le chemin doit contenir au moins deux cours")
    dt = T / n
    t = np.linspace(0.0, T, n + 1)

    deltas = np.zeros(n + 1)
    cash = np.zeros(n + 1)
    pnl_path = np.zeros(n + 1)

    premium = bs_price(S[0], K, T, r, q, sigma_imp, kind)
    deltas[0] = delta(S[0], K, T, r, q, sigma_imp, kind)
    cash[0] = premium - deltas[0] * S[0]          # prime encaissée, actions achetées à crédit
    pnl_path[0] = cash[0] + deltas[0] * S[0] - premium   # = 0 par construction

    for i in range(1, n + 1):
        c = cash[i - 1] * np.exp(r * dt)                      # intérêts sur le cash
        c += deltas[i - 1] * S[i] * (np.exp(q * dt) - 1.0)     # dividendes des actions détenues
        tau = T - t[i]                                          # temps restant
        if i < n:
            d_new = delta(S[i], K, tau, r, q, sigma_imp, kind)
            c -= (d_new - deltas[i - 1]) * S[i]                 # réajustement
            deltas[i] = d_new
            cash[i] = c
            option_value = bs_price(S[i], K, tau, r, q, sigma_imp, kind)
            pnl_path[i] = cash[i] + deltas[i] * S[i] - option_value
        else:
            payoff = max(S[i] - K, 0.0) if kind == "call" else max(K - S[i], 0.0)
            c += deltas[i - 1] * S[i]                           # on revend les actions
            deltas[i] = 0.0
            cash[i] = c - payoff                                # on paie le payoff
            pnl_path[i] = cash[i]

    return HedgeResult(t, S, deltas, cash, pnl_path, float(premium), float(pnl_path[-1]))


def gamma_theta_approx(S, K, T, r, q, sigma_imp, kind="call"):
    """P&L de chaque pas prédit par l'approximation gamma-thêta (vendeur couvert).

    P&L du pas ≈ ½ Γ S² (sigma_imp² dt - R²), avec R le rendement du pas (ΔS/S).
    Le vendeur gagne quand le marché bouge moins que prévu, perd quand il bouge plus.
    """
    S = np.asarray(S, dtype=float)
    n = len(S) - 1
    dt = T / n
    out = np.zeros(n)
    for i in range(n):
        tau = T - i * dt
        g = gamma(S[i], K, tau, r, q, sigma_imp, kind)
        R = S[i + 1] / S[i] - 1.0
        out[i] = 0.5 * g * S[i] ** 2 * (sigma_imp**2 * dt - R**2)
    return out
