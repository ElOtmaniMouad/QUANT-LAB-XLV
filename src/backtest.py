"""Moteur d'ordres simulés et statistiques nettes du livrable D06.

Calendrier d'une séance ``d`` (prix ajustés des dividendes, actions fractionnaires admises) :

  1. ouverture : les liquidités ont rapporté le taux sans risque depuis la veille ; le poids cible
     décidé à la clôture de d-1 est exécuté au prix d'ouverture ajusté de d, frais et glissement
     déduits (``cost_rate`` par côté, sur le montant échangé) ;
  2. clôture : le portefeuille est valorisé au prix de clôture ajusté de d.

Un ajustement de taille n'est exécuté que s'il dépasse ``band`` ; une entrée (0 → >0) ou une sortie
complète (>0 → 0) est toujours exécutée. Les poids restent dans [0, 1] et les liquidités ≥ 0.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class Costs:
    fee: float = 0.0005
    slippage: float = 0.0005

    @property
    def rate(self) -> float:
        return self.fee + self.slippage

    def scaled(self, k: float) -> "Costs":
        return Costs(self.fee * k, self.slippage * k)


def execution_prices(ohlc: pd.DataFrame) -> pd.DataFrame:
    """Ouverture et clôture ajustées : l'ouverture reçoit le même facteur d'ajustement que la clôture."""
    factor = ohlc["adj_close"] / ohlc["close"]
    return pd.DataFrame({"open": ohlc["open"] * factor, "close": ohlc["adj_close"]})


def rebalance(cash: float, q: float, price: float, w_tgt: float, cost_rate: float, band: float = 0.0):
    """Exécute un poids cible au prix ``price`` ; renvoie (liquidités, quantité, exécution ou None).

    Le montant échangé est choisi pour que le poids APRÈS coûts soit exactement ``w_tgt``.
    Une entrée (0 → >0) ou une sortie complète est toujours exécutée ; un simple ajustement
    seulement s'il dépasse ``band``. Fonction partagée par le backtest (D06) et le paper trading (D08).
    """
    v_open = cash + q * price
    w_cur = q * price / v_open if v_open > 0 else 0.0
    w_tgt = float(np.clip(w_tgt, 0.0, 1.0))
    enter_or_exit = (w_tgt > 0) != (q > 0)
    if not (enter_or_exit or abs(w_tgt - w_cur) > band + 1e-12):
        return cash, q, None
    gap = w_tgt * v_open - q * price
    delta = gap / (1 + w_tgt * cost_rate) if gap > 0 else gap / (1 - w_tgt * cost_rate)
    if w_tgt == 0:
        delta = -q * price                                # sortie complète
    if abs(delta) <= 1e-9:
        return cash, q, None
    cost = cost_rate * abs(delta)
    cash -= delta + cost
    q += delta / price
    v_after = cash + q * price
    return cash, q, {"delta": delta, "cost": cost, "w_before": w_cur,
                     "w_after": q * price / v_after if v_after > 0 else 0.0}


def simulate(targets: pd.DataFrame, prices: pd.DataFrame, capital: float = 100_000.0,
             costs: Costs = Costs(), rf_annual: float = 0.0, band: float = 0.0,
             periods_per_year: int = 252) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Simule la stratégie ; renvoie (journal quotidien, journal des transactions).

    ``targets`` : colonnes ``target`` (poids dans [0, 1]) et ``reason``, indexées par date d'EXÉCUTION.
    ``prices``  : colonnes ``open`` et ``close`` ajustées, couvrant au moins ces dates.
    """
    w_all = targets["target"].astype(float)
    if ((w_all < -1e-12) | (w_all > 1 + 1e-12)).any():
        raise ValueError("Poids cible hors de [0, 1] : levier et vente à découvert sont interdits.")
    missing = targets.index.difference(prices.index)
    if len(missing):
        raise KeyError(f"Prix absents pour {len(missing)} date(s) d'exécution, ex. {missing[0].date()}")
    c, rf_d = costs.rate, (1 + rf_annual) ** (1 / periods_per_year) - 1
    cash, q, fees_cum = float(capital), 0.0, 0.0
    reasons = targets["reason"] if "reason" in targets else pd.Series("", index=targets.index)
    days, trades = [], []
    for d, w_tgt in w_all.items():
        cash *= 1 + rf_d
        po, pc = float(prices.at[d, "open"]), float(prices.at[d, "close"])
        cash, q, fill = rebalance(cash, q, po, w_tgt, c, band)
        if fill is not None:
            fees_cum += fill["cost"]
            delta = fill["delta"]
            trades.append({"date": d, "sens": "achat" if delta > 0 else "vente",
                           "prix_ouverture": po, "quantite": delta / po, "montant_usd": delta,
                           "frais_usd": costs.fee * abs(delta), "glissement_usd": costs.slippage * abs(delta),
                           "poids_avant": fill["w_before"], "poids_apres": fill["w_after"],
                           "raison": reasons.at[d]})
        if cash < -1e-6:
            raise RuntimeError(f"Liquidités négatives le {d.date()} : emprunt interdit.")
        value = cash + q * pc
        days.append({"date": d, "valeur": value, "liquidites": cash, "quantite": q,
                     "exposition": q * pc / value if value > 0 else 0.0, "couts_cumules": fees_cum})
    daily = pd.DataFrame(days).set_index("date")
    daily["rendement"] = daily["valeur"].pct_change()
    daily.iloc[0, daily.columns.get_loc("rendement")] = daily["valeur"].iloc[0] / capital - 1
    trades = pd.DataFrame(trades, columns=["date", "sens", "prix_ouverture", "quantite", "montant_usd",
                                           "frais_usd", "glissement_usd", "poids_avant", "poids_apres", "raison"])
    return daily, trades


# --------------------------------------------------------------------------- #
# Statistiques
# --------------------------------------------------------------------------- #
def max_drawdown(values: pd.Series) -> float:
    """Perte maximale depuis un sommet, en fraction (valeur négative ou nulle)."""
    return float((values / values.cummax() - 1).min())


def metrics(daily: pd.DataFrame, trades: pd.DataFrame, capital: float, rf_annual: float,
            periods_per_year: int = 252) -> dict:
    r = daily["rendement"].to_numpy(float)
    n = len(r)
    years = n / periods_per_year
    rf_d = (1 + rf_annual) ** (1 / periods_per_year) - 1
    end = float(daily["valeur"].iloc[-1])
    sd = r.std(ddof=1)
    excess = r - rf_d
    q05 = np.quantile(r, 0.05)
    traded = trades["montant_usd"].abs().sum() if len(trades) else 0.0
    return {
        "seances": n,
        "valeur_finale_usd": end,
        "rendement_total_%": 100 * (end / capital - 1),
        "rendement_annuel_%": 100 * ((end / capital) ** (1 / years) - 1),
        "volatilite_annuelle_%": 100 * sd * np.sqrt(periods_per_year),
        "sharpe": float(excess.mean() / sd * np.sqrt(periods_per_year)) if sd > 1e-12 else np.nan,
        "drawdown_max_%": 100 * max_drawdown(pd.concat([pd.Series([capital]), daily["valeur"]])),
        "transactions": int(len(trades)),
        "couts_usd": float(daily["couts_cumules"].iloc[-1]),
        "turnover_annuel": float(traded / daily["valeur"].mean() / years),
        "exposition_moyenne_%": 100 * float(daily["exposition"].mean()),
        "pire_seance_%": 100 * float(r.min()),
        "VaR95_%": -100 * float(q05),
        "ES95_%": -100 * float(r[r <= q05].mean()),
    }


def block_bootstrap_pvalue(diff: pd.Series | np.ndarray, block: int = 10, n_resamples: int = 2000,
                           seed: int = 0) -> float:
    """p-value bilatérale de H0 « moyenne de ``diff`` nulle » (bootstrap circulaire par blocs, centré)."""
    d = np.asarray(diff, dtype=float)
    d = d[~np.isnan(d)]
    n = len(d)
    if n < 2 * block or np.allclose(d, d[0]):
        return np.nan
    rng = np.random.default_rng(seed)
    centred = d - d.mean()
    k = int(np.ceil(n / block))
    starts = rng.integers(0, n, size=(n_resamples, k))
    idx = (starts[:, :, None] + np.arange(block)[None, None, :]).reshape(n_resamples, -1)[:, :n] % n
    means = centred[idx].mean(axis=1)
    return float((np.abs(means) >= abs(d.mean())).mean())
