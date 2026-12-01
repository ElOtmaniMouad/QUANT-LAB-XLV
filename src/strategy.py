"""Règles de décision du livrable D06 : de la prévision à un poids cible.

Convention de temps (identique à D03–D05) : la ligne datée ``e`` des fichiers de prévision contient
r̂_e et la VaR de la séance ``e``, calculées à la CLÔTURE de e-1. La décision prise à cette clôture
est exécutée à l'OUVERTURE de ``e`` par le moteur de ``src/backtest.py``. Une série de poids cibles
est donc indexée par la date d'exécution, et chaque valeur n'utilise que des informations connues
la veille.

Règle commune à tous les modèles (configs/strategy.yaml) :

  - à plat  : acheter si r̂ > θ  (l'avantage attendu doit dépasser le seuil) ;
  - investi : tout vendre si r̂ < −θ ; sinon rester investi (hystérésis : évite les allers-retours) ;
  - taille quand investi : exposition maximale de D04, telle que la VaR99 de la position reste
    ≤ 2 % du capital, bornée à [0, 1] (ni levier ni vente à découvert).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REFERENCES = ("cash", "buy_and_hold", "risk_only")


def _check(pred: pd.Series, cap: pd.Series) -> pd.Series:
    if not pred.index.equals(cap.index):
        raise ValueError("Prévisions et exposition max doivent avoir les mêmes dates d'exécution.")
    if cap.isna().any() or (cap < 0).any() or (cap > 1).any():
        raise ValueError("L'exposition max doit être définie et comprise entre 0 et 1.")
    return cap.astype(float)


def direction_rule(pred: pd.Series, cap: pd.Series, theta: float, use_risk: bool = True,
                   start_invested: bool = False) -> pd.DataFrame:
    """Poids cible par date d'exécution, avec la raison de chaque décision.

    ``pred`` : r̂ prévu pour la séance (rendement log, en décimal), connu à la clôture précédente.
    ``cap``  : exposition max de D04 pour la même séance. Si ``use_risk`` est faux, la taille est 100 %.
    ``start_invested`` : état avant la première séance (reprise d'un journal de paper trading).
    """
    cap = _check(pred, cap)
    if theta < 0:
        raise ValueError("Le seuil θ doit être positif ou nul.")
    invested = bool(start_invested)
    target, reason = np.zeros(len(pred)), []
    for i, (r_hat, c) in enumerate(zip(pred.to_numpy(float), cap.to_numpy())):
        size = c if use_risk else 1.0
        if np.isnan(r_hat):                      # pas de prévision : on ne change rien
            target[i] = size if invested else 0.0
            reason.append("prévision absente : position inchangée")
            continue
        if not invested and r_hat > theta:
            invested = True
            reason.append(f"achat : r̂ = {100 * r_hat:+.3f} % > θ = {100 * theta:.3f} %")
        elif invested and r_hat < -theta:
            invested = False
            reason.append(f"vente : r̂ = {100 * r_hat:+.3f} % < −θ")
        elif invested:
            reason.append(f"reste investi : r̂ = {100 * r_hat:+.3f} % ≥ −θ")
        else:
            reason.append(f"reste à plat : r̂ = {100 * r_hat:+.3f} % ≤ θ")
        target[i] = size if invested else 0.0
    return pd.DataFrame({"target": target, "signal": pred.to_numpy(float), "cap": cap.to_numpy(),
                         "reason": reason}, index=pred.index)


def reference_rule(kind: str, cap: pd.Series) -> pd.DataFrame:
    """Références : 100 % liquidités, buy-and-hold (100 % investi), ou taille pilotée par le risque seul."""
    idx = cap.index
    if kind == "cash":
        target, reason = np.zeros(len(idx)), "liquidités"
    elif kind == "buy_and_hold":
        target, reason = np.ones(len(idx)), "achat initial puis conservation"
    elif kind == "risk_only":
        target, reason = _check(cap, cap).to_numpy(), "taille = exposition max (VaR99 ≤ 2 % du capital)"
    else:
        raise ValueError(f"Référence inconnue : {kind} (attendu : {', '.join(REFERENCES)})")
    return pd.DataFrame({"target": target, "signal": np.nan, "cap": cap.to_numpy(float),
                         "reason": reason}, index=idx)
