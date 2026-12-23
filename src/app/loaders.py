"""Couche de données de l'application D07 : lectures, contrôles de provenance et calculs légers.

Aucune fonction de ce module n'importe Streamlit : tout est testable avec pytest. L'application
ne réécrit JAMAIS les rapports gelés de ``reports/`` ; les calculs « en direct » (laboratoire,
backtest exploratoire) restent en mémoire.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src import backtest as BT
from src import strategy as S
from src.data import (ROOT, get_ticker, latest_snapshot, load_config, load_snapshot, read_manifest,
                      sha256_file)

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
CONFIGS = ROOT / "configs"
PAPER_JOURNAL = REPORTS / "d08_paper_journal.csv"

#: livrables dont l'application affiche les résultats, avec leur fichier de sélection gelée
DELIVERABLES = {"D03": "d03_selection.json", "D04": "d04_selection.json",
                "D05": "d05_selection.json", "D06": "d06_selection.json"}


# --------------------------------------------------------------------------- #
# Configuration et provenance
# --------------------------------------------------------------------------- #
def read_yaml(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def reference_snapshot() -> str:
    """Snapshot de référence de l'application (= celui gelé pour D04–D06)."""
    return read_yaml("strategy.yaml")["snapshot"]


@dataclass(frozen=True)
class SnapshotInfo:
    path: Path
    manifest: dict
    verified: bool

    @property
    def name(self) -> str:
        return self.path.name


def snapshot_info(mode: str = "demo") -> SnapshotInfo:
    """``demo`` : snapshot gelé de référence ; ``recent`` : snapshot le plus récent du dossier."""
    cfg = load_config()
    path = cfg.snapshot_dir / reference_snapshot() if mode == "demo" else latest_snapshot(cfg.snapshot_dir)
    manifest = read_manifest(path)
    return SnapshotInfo(path, manifest, sha256_file(path) == manifest["sha256"])


def load_market(info: SnapshotInfo) -> pd.DataFrame:
    """Snapshot complet (table longue). Lève une erreur si l'empreinte SHA-256 ne correspond pas."""
    return load_snapshot(info.path, verify=True)


def list_snapshots() -> list[str]:
    return sorted(p.name for p in load_config().snapshot_dir.glob("*.csv"))


def report_csv(name: str, **kw) -> pd.DataFrame:
    path = REPORTS / name
    if not path.exists():
        raise FileNotFoundError(f"Rapport absent : reports/{name}. Lancez le pipeline du livrable correspondant.")
    return pd.read_csv(path, **kw)


def report_json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def provenance() -> pd.DataFrame:
    """Snapshot et date de gel de chaque livrable ; signale ceux produits sur un autre snapshot."""
    ref = reference_snapshot()
    rows = []
    for d, f in DELIVERABLES.items():
        path = REPORTS / f
        if not path.exists():
            rows.append({"livrable": d, "snapshot": "—", "gele_le_utc": "—", "coherent": False,
                         "remarque": f"reports/{f} absent"})
            continue
        meta = report_json(f)
        ok = meta.get("snapshot") == ref
        rows.append({"livrable": d, "snapshot": meta.get("snapshot"), "gele_le_utc": meta.get("frozen_at_utc"),
                     "coherent": ok, "remarque": "" if ok else f"produit sur un autre snapshot que {ref}"})
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Market Data
# --------------------------------------------------------------------------- #
def market_view(df: pd.DataFrame, ticker: str, start=None, end=None) -> pd.DataFrame:
    """OHLCV d'un ticker sur une période, avec rendement log ajusté (en %) et rendement cumulé."""
    x = get_ticker(df, ticker).copy()
    x["rendement_%"] = 100 * np.log(x["adj_close"] / x["adj_close"].shift())
    if start is not None:
        x = x[x.index >= pd.Timestamp(start)]
    if end is not None:
        x = x[x.index <= pd.Timestamp(end)]
    x["cumul_%"] = 100 * (x["adj_close"] / x["adj_close"].iloc[0] - 1)
    return x


def split_bounds() -> dict[str, tuple[pd.Timestamp, Optional[pd.Timestamp]]]:
    out = {}
    for k, v in load_config().splits.items():
        out[k] = (pd.Timestamp(v["start"]), pd.Timestamp(v["end"]) if v.get("end") else None)
    return out


def download_new_snapshot() -> Path:
    """Mise à jour contrôlée (réseau) : télécharge et gèle un NOUVEAU snapshot daté, sans toucher aux autres."""
    from src.data import collect, save_snapshot
    cfg = load_config()
    csv_path, _ = save_snapshot(collect(cfg), cfg)
    return csv_path


# --------------------------------------------------------------------------- #
# Model Laboratory
# --------------------------------------------------------------------------- #
def predictions() -> pd.DataFrame:
    """Prévisions datées gelées (D05, qui reprend ARIMA/SARIMAX de D03) ; ligne t = r̂_t connu à la clôture t-1."""
    return report_csv("d05_predictions.csv", parse_dates=["date"]).set_index("date")


def model_metrics(split: str = "test") -> pd.DataFrame:
    return report_csv(f"d05_{split}_metrics.csv").set_index("modele")


def stability() -> pd.DataFrame:
    """Ratio RMSE / marche aléatoire par sous-période du test (variante B05), une ligne par modèle, sans la référence."""
    rows = {m["modele"]: {**m["sous_periodes"], "test_complet": m["ratio_rw"],
                          "periodes_gagnees": f"{m['victoires_sous_periodes']}/{len(m['sous_periodes'])}"}
            for m in report_json("d10_chiffres_cles.json")["prevision"]["modeles"] if m["modele"] != "zero"}
    return pd.DataFrame.from_dict(rows, orient="index").rename_axis("modele")


def live_split(df: pd.DataFrame):
    """Jeu de modélisation (cible r_t, variable SPY retardée) partagé par les entraînements en direct."""
    from src.features import build_dataset, modelling_sample
    return modelling_sample(build_dataset(df))


def live_arima(df: pd.DataFrame, p: int, q: int, exog: bool = False) -> pd.DataFrame:
    """ARIMA(p,0,q) estimé sur le TRAIN puis appliqué sans ré-estimation : prévisions à une séance sur la validation.

    Les paramètres restent ceux du train ; chaque prévision de t n'utilise que r_{≤t-1} (filtre de Kalman).
    """
    from src.models import arima as A
    ds = live_split(df)
    ds = ds[ds["split"].isin(["train", "validation"])]
    train = ds[ds["split"] == "train"]
    spec = A.ArimaSpec("live", order=(int(p), 0, int(q)), exog=exog)
    res = A.fit(spec, train["y"], train["x_spy_lag1"] if exog else None)
    full = res.apply(ds["y"].to_numpy() * A.SCALE,
                     exog=(ds["x_spy_lag1"].to_numpy() * A.SCALE) if exog else None)
    pred = full.get_prediction().predicted_mean / A.SCALE
    out = pd.DataFrame({"y": ds["y"], "prevision": np.asarray(pred), "split": ds["split"]}, index=ds.index)
    out = out[out["split"] == "validation"].drop(columns="split")
    out.attrs.update(aic=float(res.aic), label=spec.label)
    return out


def live_ridge(df: pd.DataFrame, alpha: float) -> pd.DataFrame:
    """Ridge estimé une fois sur le TRAIN (variables standardisées sur le train), prévisions sur la validation."""
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler
    from src.ml_features import build_features, make_xy
    ds = live_split(df)
    X, y = make_xy(ds, build_features(df, read_yaml("ml.yaml")))
    split = ds.loc[X.index, "split"]
    tr, va = split == "train", split == "validation"
    est = make_pipeline(StandardScaler(), Ridge(alpha=float(alpha))).fit(X[tr], y[tr])
    out = pd.DataFrame({"y": y[va], "prevision": est.predict(X[va])}, index=X.index[va])
    out.attrs.update(label=f"Ridge(alpha={alpha:g})")
    return out


def score(frame: pd.DataFrame) -> dict:
    """RMSE du modèle et de la marche aléatoire (r̂ = 0), en %, et part de bons signes."""
    e = frame["y"] - frame["prevision"]
    rmse, rmse0 = float(np.sqrt((e ** 2).mean())), float(np.sqrt((frame["y"] ** 2).mean()))
    return {"RMSE_%": 100 * rmse, "RMSE_marche_aleatoire_%": 100 * rmse0, "ratio": rmse / rmse0,
            "bon_sens_%": 100 * float((np.sign(frame["y"]) == np.sign(frame["prevision"])).mean())}


# --------------------------------------------------------------------------- #
# Risk Management
# --------------------------------------------------------------------------- #
def risk_forecasts() -> pd.DataFrame:
    return report_csv("d04_risk_forecasts.csv", parse_dates=["date"]).set_index("date")


def var_in_usd(var_pct: float, position_usd: float) -> float:
    """Perte en USD d'une position longue pour une VaR exprimée en rendement log (%)."""
    return float(position_usd * (1 - np.exp(-var_pct / 100)))


# --------------------------------------------------------------------------- #
# Trading Strategy et Backtesting
# --------------------------------------------------------------------------- #
def strategy_config() -> dict:
    return read_yaml("strategy.yaml")


def frozen_selection() -> dict:
    return report_json("d06_selection.json")


def execution_prices(df: pd.DataFrame) -> pd.DataFrame:
    return BT.execution_prices(get_ticker(df, "XLV"))


def signals(df: pd.DataFrame, model: str, theta: float, use_risk: bool = True,
            split: str = "test", capital: Optional[float] = None) -> pd.DataFrame:
    """Signaux datés de la règle D06 pour un modèle et un seuil, avec la quantité cible (parts) et le motif.

    La quantité cible est calculée sur la valeur du portefeuille à l'ouverture d'exécution (backtest simulé).
    """
    cfg = strategy_config()
    preds, risk = predictions(), risk_forecasts()
    idx = preds.index[preds["split"] == split]
    cap = risk.loc[idx, cfg["inputs"]["exposure_column"]]
    if model in S.REFERENCES:
        tg = S.reference_rule(model, cap)
    else:
        tg = S.direction_rule(preds.loc[idx, model], cap, theta, use_risk=use_risk)
    px = execution_prices(df)
    daily, _ = run_backtest(tg, px, cfg, capital=capital)
    v_open = (daily["valeur"].shift().fillna(capital or cfg["portfolio"]["capital_usd"]))
    out = tg.copy()
    out["prix_ouverture"] = px.loc[idx, "open"]
    out["quantite_cible"] = out["target"] * v_open / out["prix_ouverture"]
    out["decision"] = np.where(out["target"] > 0, "investi", "liquidités")
    return out


def run_backtest(targets: pd.DataFrame, prices: pd.DataFrame, cfg: dict, cost_mult: float = 1.0,
                 band: Optional[float] = None, capital: Optional[float] = None):
    costs = BT.Costs(cfg["costs"]["fee_per_side"], cfg["costs"]["slippage_per_side"]).scaled(cost_mult)
    return BT.simulate(targets, prices, capital=capital or cfg["portfolio"]["capital_usd"], costs=costs,
                       rf_annual=cfg["risk_free_annual"],
                       band=cfg["execution"]["rebalance_band"] if band is None else band,
                       periods_per_year=cfg["trading_days_per_year"])


def explore_backtest(df: pd.DataFrame, model: str, theta: float, use_risk: bool, split: str,
                     cost_mult: float = 1.0, band: Optional[float] = None) -> dict:
    """Backtest exploratoire (en mémoire) d'une variante de la règle, comparée au buy-and-hold."""
    cfg = strategy_config()
    preds, risk = predictions(), risk_forecasts()
    idx = preds.index[preds["split"] == split]
    cap = risk.loc[idx, cfg["inputs"]["exposure_column"]]
    px = execution_prices(df)
    tg = (S.reference_rule(model, cap) if model in S.REFERENCES
          else S.direction_rule(preds.loc[idx, model], cap, theta, use_risk=use_risk))
    out = {}
    for name, t in (("Variante", tg), ("Buy-and-hold", S.reference_rule("buy_and_hold", cap))):
        daily, trades = run_backtest(t, px, cfg, cost_mult=cost_mult, band=band)
        out[name] = {"daily": daily, "trades": trades,
                     "stats": BT.metrics(daily, trades, cfg["portfolio"]["capital_usd"], cfg["risk_free_annual"],
                                         cfg["trading_days_per_year"])}
    return out


# --------------------------------------------------------------------------- #
# Paper Trading
# --------------------------------------------------------------------------- #
PAPER_COLUMNS = ["date_seance", "signal", "ordre", "quantite", "prix", "frais_usd", "liquidites_usd",
                 "parts", "valeur_usd", "raison"]


def paper_journal() -> pd.DataFrame:
    """Journal officiel du paper trading (livrable D08). Vide tant que D08 n'a pas produit de séance."""
    if not PAPER_JOURNAL.exists():
        return pd.DataFrame(columns=PAPER_COLUMNS)
    return pd.read_csv(PAPER_JOURNAL)


def paper_next_order() -> Optional[dict]:
    """Ordre décidé à la dernière clôture pour la séance suivante (``reports/d08_prochain_ordre.json``)."""
    path = REPORTS / "d08_prochain_ordre.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def paper_replay() -> pd.DataFrame:
    """Rejeu des séances « paper » antérieures au gel (non comptées)."""
    path = REPORTS / "d08_rejeu_journal.csv"
    return pd.read_csv(path) if path.exists() else pd.DataFrame(columns=PAPER_COLUMNS)


def paper_curves(journal: pd.DataFrame, capital: float) -> pd.DataFrame:
    """Valeur du portefeuille fictif et d'un buy-and-hold XLV sur les mêmes séances (USD).

    Le point de départ est la clôture de la veille de la première séance (décision), à la valeur du capital initial.
    Le buy-and-hold suit la clôture ajustée (dividendes réinvestis), avant frais ; il est lu dans le snapshot
    utilisé pour la dernière séance du journal, que ce soit en mode DEMO ou non (lecture seule, SHA-256 vérifié).
    """
    if journal.empty:
        return pd.DataFrame(columns=["Paper trading", "Buy-and-hold XLV"])
    j = journal.assign(date_seance=pd.to_datetime(journal["date_seance"]))
    start = pd.Timestamp(j["decide_le"].iloc[0])
    path = load_config().snapshot_dir / j["snapshot"].iloc[-1]
    px = get_ticker(load_snapshot(path, verify=True), "XLV")["adj_close"]
    px = px[(px.index >= start) & (px.index <= j["date_seance"].max())]
    out = pd.DataFrame({"Buy-and-hold XLV": capital * px / px.iloc[0]})
    out["Paper trading"] = j.set_index("date_seance")["valeur_usd"]
    out.loc[start, "Paper trading"] = capital
    return out[["Paper trading", "Buy-and-hold XLV"]]


def paper_sessions_available(df: pd.DataFrame) -> pd.DatetimeIndex:
    """Séances réelles postérieures au test (période « paper » de configs/data.yaml) présentes dans le snapshot."""
    start = split_bounds()["paper"][0]
    dates = get_ticker(df, "XLV").index
    return dates[dates >= start]
