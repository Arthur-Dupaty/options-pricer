"""Smile de volatilité : forward et actualisation par la parité, vols Black-76
hors de la monnaie, et trois mesures (niveau ATM, skew, convexité)."""
import numpy as np
import pandas as pd

from src.implied_vol import implied_vol


def forward_from_parity(chain, spot, width=0.05, DF=None):
    """Forward F (et facteur d'actualisation DF) déduits de la parité call-put.

    Parité : C(K) - P(K) = DF * (F - K) = DF*F - DF*K, sur les strikes à moins
    de ±width du spot où le call ET le put sont cotés. Renvoie (F, DF, n).

    - DF inconnu (DF=None) : C - P est une droite en K, régressée par moindres
      carrés (pente = -DF, ordonnée = DF*F). Le forward en sort solide, mais la
      pente est fragile : les erreurs de prix milieu faussent DF, donc r.
    - DF connu (taux de marché) : chaque strike donne F = K + (C - P)/DF ;
      on prend la médiane, robuste aux quelques cotations aberrantes.
    """
    calls = chain[chain["type"] == "call"].groupby("strike")["mid"].mean()
    puts = chain[chain["type"] == "put"].groupby("strike")["mid"].mean()
    K = calls.index.intersection(puts.index)
    K = K[(K > spot * (1 - width)) & (K < spot * (1 + width))]
    if len(K) < 3:
        raise ValueError("moins de 3 strikes avec call et put près du spot")
    x = np.asarray(K, dtype=float)
    y = (calls[K] - puts[K]).to_numpy(dtype=float)
    if DF is None:
        pente, ordonnee = np.polyfit(x, y, 1)
        DF = -pente
        F = ordonnee / DF
    else:
        F = np.median(x + y / DF)
    return float(F), float(DF), int(len(K))


def implied_rates(F, DF, spot, T):
    """Taux sans risque r et dividende q implicites (continus) : DF = e^(-rT), F = S e^((r-q)T)."""
    r = -np.log(DF) / T
    q = r - np.log(F / spot) / T
    return float(r), float(q)


def otm_smile(chain, F, DF, T):
    """Une vol implicite par strike, avec l'option hors de la monnaie :
    put si K < F, call si K >= F. Modèle de Black-76 : sous-jacent = forward F,
    soit bs_price avec S = F et q = r. Les prix hors bornes (vol introuvable) sont écartés.
    Renvoie un tableau strike, k = ln(K/F), iv, type, trié par k.
    """
    r = -np.log(DF) / T
    put_otm = (chain["type"] == "put") & (chain["strike"] < F)
    call_otm = (chain["type"] == "call") & (chain["strike"] >= F)
    lignes = []
    for _, o in chain[put_otm | call_otm].iterrows():
        K = float(o["strike"])
        iv = implied_vol(float(o["mid"]), F, K, T, r, r, o["type"])
        lignes.append((K, np.log(K / F), iv, o["type"]))
    out = pd.DataFrame(lignes, columns=["strike", "k", "iv", "type"]).dropna()
    return out.sort_values("k").reset_index(drop=True)


def smile_metrics(k, iv, zone_skew=0.05, zone_conv=0.10):
    """Trois chiffres pour résumer un smile (vols en décimal, k = ln(K/F)) :
    atm : vol en k = 0 (interpolation linéaire) ;
    skew : pente dσ/dk, régression linéaire sur |k| < zone_skew ;
    convexite : coefficient de k², régression quadratique sur |k| < zone_conv.
    """
    k = np.asarray(k, dtype=float)
    iv = np.asarray(iv, dtype=float)
    ordre = np.argsort(k)
    k, iv = k[ordre], iv[ordre]
    m1 = np.abs(k) < zone_skew
    m2 = np.abs(k) < zone_conv
    if m1.sum() < 2 or m2.sum() < 3:
        raise ValueError("pas assez de strikes près de la monnaie")
    return {
        "atm": float(np.interp(0.0, k, iv)),
        "skew": float(np.polyfit(k[m1], iv[m1], 1)[0]),
        "convexite": float(np.polyfit(k[m2], iv[m2], 2)[0]),
    }
