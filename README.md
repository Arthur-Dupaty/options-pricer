# options-pricer

Pricer d'options européennes en Python : prix et grecques de Black-Scholes, volatilité implicite, smile du S&P 500 sur données de marché, couverture en delta simulée et deux produits structurés simples.

## Pourquoi ce projet

Je voulais comprendre d'où vient le P&L d'un desk qui vend une option et la couvre. La prime encaissée ne suffit pas à l'expliquer : ce qui compte, c'est l'écart entre la vol vendue et la vol réalisée. Le projet part donc du prix d'une option et va jusqu'à sa couverture, jour après jour.

## Résultats

### 1. Smile du S&P 500 (options du 13 novembre 2026, échéance 21 jours)

![Smile du SPX](figures/smile_final.png)

- Volatilité à la monnaie de 14,2 % et skew nettement négatif : les puts bas sont les plus chers en volatilité.
- Avec un dividende supposé de 1,3 %, les calls paraissent trop chers de 0,76 point de volatilité près de la monnaie. Avec le forward tiré de la parité call-put, l'écart moyen tombe à 0,00 point.
- Analyse complète : [resultats/smile_SPX_20261113.md](resultats/smile_SPX_20261113.md).

### 2. Couverture en delta d'un call vendu (simulation, 5 000 chemins)

![Couverture en delta](figures/hedge_monte_carlo.png)

Call à la monnaie, 1 an, vendu à 20 % de volatilité (prime 10,45 €), taux 5 %.

| Réajustements par an | Écart-type du P&L | Coût moyen à 5 pb par échange |
|---:|---:|---:|
| 12 | 1,89 € | 0,12 € |
| 48 | 1,00 € | 0,18 € |
| 252 | 0,43 € | 0,32 € |
| 1 008 | 0,22 € | 0,57 € |

- L'écart-type baisse à peu près en 1/√n, alors que le coût monte : couvrir en continu n'est pas optimal.
- Avec une couverture quotidienne sans coûts, le P&L moyen est de +1,97 € si la volatilité réalisée est de 15 %, et de −1,99 € si elle est de 25 %.

### 3. Produits structurés

`src/structured.py` calcule le coupon juste d'un reverse convertible (formule fermée) et d'un autocall (Monte-Carlo). Les paramètres sont des hypothèses rondes, pas des cotations.

## Lancer le projet (Windows, PowerShell)

```powershell
git clone https://github.com/Arthur-Dupaty/options-pricer.git
cd options-pricer
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe scripts\figure_smile_finale.py
.\.venv\Scripts\python.exe scripts\hedge_monte_carlo.py
```

Les deux figures se recalculent sans connexion : les données du 13 novembre sont dans `data/`.

## Organisation

| Fichier | Contenu |
|---|---|
| `src/bs.py`, `src/black76.py` | Prix de Black-Scholes-Merton et de Black-76 |
| `src/greeks.py`, `src/numeric_greeks.py` | Grecques analytiques et par différences finies |
| `src/implied_vol.py` | Volatilité implicite : Newton, puis dichotomie en secours |
| `src/data.py`, `src/smile.py` | Chaîne d'options, forward par la parité, mesures du smile |
| `src/hedge.py`, `src/hedge_mc.py` | Couverture en delta sur un chemin, puis sur des milliers |
| `src/structured.py` | Reverse convertible et autocall |

## Tests

177 tests passent, 26 cas sont ignorés car le prix y est trop proche d'une borne d'arbitrage pour retrouver la volatilité. Ils comparent les prix à des valeurs de référence, vérifient la parité call-put et les bornes, retrouvent la volatilité à partir du prix et comparent la couverture à un cas exact sans aléa.

## Limites

- Smile : une seule date et une seule échéance, prix milieux de Yahoo Finance.
- Couverture : volatilité constante, sans sauts ni smile ; coût proportionnel fixe.
- Produits structurés : volatilité plate, sans skew ni sauts.

## Assistance

Le code a été écrit avec l'assistance d'une IA. Je l'ai étudié module par module, je l'ai lancé et j'ai interprété les résultats.
