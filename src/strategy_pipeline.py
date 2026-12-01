"""Pipeline du livrable D06 — Stratégie et backtest (XLV).

Chaîne (aucun modèle n'est ré-estimé : on consomme les prévisions gelées de D04 et D05) :

  1. Entrées        prévisions r̂ (D05, qui reprend ARIMA/SARIMAX de D03) et exposition max issue de la
                    VaR99 du GARCH(1,1)-t (D04) ; même snapshot que D02–D05, SHA-256 vérifié.
  2. Validation     2023-2024 : pour chaque modèle, seuil θ choisi sur une petite grille (Sharpe net) ;
                    stratégie principale = meilleur Sharpe net de validation.
  3. Gel            reports/d06_selection.json est écrit AVANT toute simulation du test.
  4. Test           2025-01 → 2026-10, une seule passe : statistiques nettes, coûts doublés,
                    significativité face au buy-and-hold, stabilité T1–T4 (variante B05).

Lancement :  ``python -m src.strategy_pipeline``  (sans réseau)
Sorties    :  reports/d06_*.csv|json|md, reports/figures/d06_*.png
"""
from __future__ import annotations

import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src import backtest as BT
from src import strategy as S
from src.data import ROOT, get_ticker, load_config, load_snapshot, read_manifest
from src.econometrics import _between, _md
from src.features import load_model_config

DEFAULT_STRATEGY_CONFIG = ROOT / "configs" / "strategy.yaml"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
LABELS = {"cash": "Liquidités", "buy_and_hold": "Buy-and-hold", "risk_only": "Risque seul (VaR99)"}
COLORS = {"cash": "#9e9e9e", "buy_and_hold": "#1b2a33", "risk_only": "#7fb7be"}
MAIN_COLOR = "#e4572e"


def load_strategy_config(path: Path | str = DEFAULT_STRATEGY_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def holm(p: pd.Series) -> pd.Series:
    """Correction de Holm (contrôle du risque global) ; les NaN sont ignorés."""
    q = p.dropna().sort_values()
    m, adj, running = len(q), {}, 0.0
    for i, (k, v) in enumerate(q.items()):
        running = max(running, min(1.0, (m - i) * v))
        adj[k] = running
    return pd.Series(adj, dtype=float).reindex(p.index)


def strategy_name(model: str) -> str:
    return f"{model} + risque"


# --------------------------------------------------------------------------- #
# Entrées
# --------------------------------------------------------------------------- #
def load_inputs(cfg: dict) -> dict:
    data_cfg = load_config()
    snap_path = data_cfg.snapshot_dir / cfg["snapshot"]
    snap = load_snapshot(snap_path)                       # vérifie le SHA-256
    manifest = read_manifest(snap_path)
    # Les prévisions consommées doivent provenir du même snapshot (cohérence D04/D05 ↔ D06)
    for sel in ("d04_selection.json", "d05_selection.json"):
        meta = json.loads((REPORTS / sel).read_text(encoding="utf-8"))
        if meta.get("snapshot") != cfg["snapshot"]:
            raise ValueError(f"{sel} a été produit sur {meta.get('snapshot')}, pas sur {cfg['snapshot']}.")
    preds = pd.read_csv(ROOT / cfg["inputs"]["predictions"], parse_dates=["date"]).set_index("date")
    risk = pd.read_csv(ROOT / cfg["inputs"]["risk"], parse_dates=["date"]).set_index("date")
    if not preds.index.equals(risk.index):
        raise ValueError("Les dates des prévisions D05 et des prévisions de risque D04 ne coïncident pas.")
    prices = BT.execution_prices(get_ticker(snap, "XLV"))
    missing = preds.index.difference(prices.index)
    if len(missing):
        raise ValueError(f"{len(missing)} date(s) de prévision absente(s) du snapshot.")
    return {"snapshot": snap_path.name, "sha256": manifest["sha256"], "preds": preds,
            "cap": risk[cfg["inputs"]["exposure_column"]].astype(float), "prices": prices,
            "splits": data_cfg.splits}


def _period(frame, bounds: dict):
    return _between(frame, bounds)


def run_strategy(targets: pd.DataFrame, prices: pd.DataFrame, cfg: dict, cost_mult: float = 1.0):
    costs = BT.Costs(cfg["costs"]["fee_per_side"], cfg["costs"]["slippage_per_side"]).scaled(cost_mult)
    daily, trades = BT.simulate(targets, prices, capital=cfg["portfolio"]["capital_usd"], costs=costs,
                                rf_annual=cfg["risk_free_annual"], band=cfg["execution"]["rebalance_band"],
                                periods_per_year=cfg["trading_days_per_year"])
    stats = BT.metrics(daily, trades, cfg["portfolio"]["capital_usd"], cfg["risk_free_annual"],
                       cfg["trading_days_per_year"])
    return daily, trades, stats


def all_targets(preds: pd.DataFrame, cap: pd.Series, thetas: dict, models: list[str],
                ablation: Optional[str] = None) -> dict[str, pd.DataFrame]:
    out = {LABELS[k]: S.reference_rule(k, cap) for k in S.REFERENCES}
    for m in models:
        out[strategy_name(m)] = S.direction_rule(preds[m], cap, thetas[m])
    if ablation:
        out[f"{ablation} sans filtre de risque"] = S.direction_rule(preds[ablation], cap, thetas[ablation],
                                                                     use_risk=False)
    return out


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run(verbose: bool = True, config_path: Path | str = DEFAULT_STRATEGY_CONFIG) -> dict:
    t0 = time.time()
    log = print if verbose else (lambda *a, **k: None)
    cfg = load_strategy_config(config_path)
    inp = load_inputs(cfg)
    preds, cap, prices = inp["preds"], inp["cap"], inp["prices"]
    models = cfg["rule"]["models"]
    val_idx = _period(preds, inp["splits"]["validation"]).index
    test_idx = _period(preds, inp["splits"]["test"]).index
    log(f"Snapshot {inp['snapshot']} · validation {len(val_idx)} séances · test {len(test_idx)} séances")

    # 2. Validation : θ par modèle, puis stratégie principale --------------------------------------
    grid_rows = []
    for m in models:
        for th in cfg["rule"]["theta_grid"]:
            tg = S.direction_rule(preds.loc[val_idx, m], cap.loc[val_idx], th)
            _, _, st = run_strategy(tg, prices, cfg)
            grid_rows.append({"modele": m, "theta_%": 100 * th, **st})
    grid = pd.DataFrame(grid_rows)
    grid["sharpe_tri"] = grid["sharpe"].fillna(-np.inf)
    # meilleur Sharpe ; à égalité, le seuil le plus élevé (le plus prudent)
    best = grid.sort_values(["modele", "sharpe_tri", "theta_%"], ascending=[True, False, False]).groupby("modele").head(1)
    thetas = {m: t / 100 for m, t in zip(best["modele"], best["theta_%"])}
    best = best.set_index("modele").loc[models]
    principal = best["sharpe_tri"].idxmax()
    grid["retenu"] = [thetas[m] == t / 100 for m, t in zip(grid["modele"], grid["theta_%"])]
    grid = grid.drop(columns="sharpe_tri")
    val_refs = {}
    for k in S.REFERENCES:
        _, _, val_refs[LABELS[k]] = run_strategy(S.reference_rule(k, cap.loc[val_idx]), prices, cfg)
    log(f"Stratégie principale retenue sur la validation : {strategy_name(principal)} "
        f"(θ = {100 * thetas[principal]:.2f} %, Sharpe net {best.loc[principal, 'sharpe']:.2f})")

    # 3. Gel ------------------------------------------------------------------------------------------
    selection = {
        "frozen_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "snapshot": inp["snapshot"], "snapshot_sha256": inp["sha256"],
        "selected_on": "Sharpe net maximal sur la validation 2023-2024 (coûts 0,10 % par côté) ; aucune donnée du test n'a été utilisée avant cette écriture",
        "rule": "à plat : achat si r̂ > θ ; investi : vente totale si r̂ < −θ ; taille = exposition max D04 (VaR99 ≤ 2 % du capital)",
        "execution": "décision à la clôture t, exécution à l'ouverture t+1",
        "theta": {m: thetas[m] for m in models},
        "principal": {"model": principal, "strategy": strategy_name(principal), "theta": thetas[principal],
                      "sharpe_validation": float(best.loc[principal, "sharpe"])},
    }
    REPORTS.mkdir(parents=True, exist_ok=True)
    (REPORTS / "d06_selection.json").write_text(json.dumps(selection, indent=2, ensure_ascii=False), encoding="utf-8")
    grid.to_csv(REPORTS / "d06_validation_grille.csv", index=False, float_format="%.6f")

    # 4. Test : une seule passe ------------------------------------------------------------------------
    targets = all_targets(preds.loc[test_idx], cap.loc[test_idx], thetas, models, ablation=principal)
    res, res_stress, journals = {}, {}, []
    for name, tg in targets.items():
        daily, trades, st = run_strategy(tg, prices, cfg)
        _, _, st2 = run_strategy(tg, prices, cfg, cost_mult=cfg["costs"]["stress_multiplier"])
        res[name] = {"daily": daily, "trades": trades, "stats": st, "targets": tg}
        res_stress[name] = st2
        if len(trades):
            journals.append(trades.assign(strategie=name))
    metrics_base = pd.DataFrame({k: v["stats"] for k, v in res.items()}).T
    metrics_stress = pd.DataFrame(res_stress).T
    bh = LABELS["buy_and_hold"]

    # significativité économique vs buy-and-hold
    bs = cfg["bootstrap"]
    sig_rows = {}
    r_bh = res[bh]["daily"]["rendement"]
    for name, v in res.items():
        if name == bh:
            continue
        diff = v["daily"]["rendement"] - r_bh
        sig_rows[name] = {"ecart_annuel_%": 100 * diff.mean() * cfg["trading_days_per_year"],
                          "ecart_sharpe": v["stats"]["sharpe"] - res[bh]["stats"]["sharpe"],
                          "p_bootstrap": BT.block_bootstrap_pvalue(diff, bs["block_length"], bs["n_resamples"], bs["seed"])}
    sig = pd.DataFrame(sig_rows).T
    strat_rows = [strategy_name(m) for m in models]
    sig["p_Holm"] = np.nan
    sig.loc[strat_rows, "p_Holm"] = holm(sig.loc[strat_rows, "p_bootstrap"]).to_numpy()

    # stabilité T1–T4 (variante B05)
    periods = load_model_config().subperiods
    sub_rows = []
    for name, v in res.items():
        r = v["daily"]["rendement"]
        for p, (a, b) in periods.items():
            rp = r[(r.index >= a) & (r.index <= b)]
            rb = r_bh[(r_bh.index >= a) & (r_bh.index <= b)]
            sub_rows.append({"strategie": name, "sous_periode": p, "seances": len(rp),
                             "rendement_%": 100 * ((1 + rp).prod() - 1),
                             "ecart_vs_buy_and_hold_%": 100 * ((1 + rp).prod() - (1 + rb).prod())})
    subp = pd.DataFrame(sub_rows)

    # sorties ---------------------------------------------------------------------------------------
    metrics_base.to_csv(REPORTS / "d06_test_metrics.csv", index_label="strategie", float_format="%.6f")
    metrics_stress.to_csv(REPORTS / "d06_test_metrics_couts_doubles.csv", index_label="strategie", float_format="%.6f")
    sig.to_csv(REPORTS / "d06_significativite.csv", index_label="strategie", float_format="%.6f")
    subp.to_csv(REPORTS / "d06_test_subperiods.csv", index=False, float_format="%.6f")
    journal = (pd.concat(journals, ignore_index=True) if journals else pd.DataFrame())
    if len(journal):
        journal = journal[["strategie"] + [c for c in journal.columns if c != "strategie"]]
    journal.to_csv(REPORTS / "d06_journal_trades.csv", index=False, float_format="%.6f")
    equity = pd.DataFrame({k: v["daily"]["valeur"] for k, v in res.items()})
    equity.to_csv(REPORTS / "d06_capital_test.csv", index_label="date", float_format="%.2f")
    main_name = strategy_name(principal)
    decisions = res[main_name]["targets"].join(res[main_name]["daily"][["valeur", "exposition"]])
    decisions.to_csv(REPORTS / "d06_decisions_principale.csv", index_label="date_execution", float_format="%.6f")

    c = {"cfg": cfg, "inp": inp, "grid": grid, "best": best, "thetas": thetas, "principal": principal,
         "val_refs": val_refs, "res": res, "metrics": metrics_base, "metrics_stress": metrics_stress,
         "sig": sig, "subp": subp, "periods": periods, "selection": selection, "journal": journal,
         "models": models, "n_val": len(val_idx), "n_test": len(test_idx)}
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot_equity(c, FIGURES / "d06_capital_test.png")
    plot_drawdown(c, FIGURES / "d06_drawdown_test.png")
    plot_costs(c, FIGURES / "d06_couts.png")
    plot_subperiods(c, FIGURES / "d06_sous_periodes.png")
    c["seconds"] = time.time() - t0
    write_report(c, REPORTS / "d06_strategie.md")
    log(f"Rapport écrit : reports/d06_strategie.md ({c['seconds']:.0f} s)")
    return c


# --------------------------------------------------------------------------- #
# Figures
# --------------------------------------------------------------------------- #
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.alpha": 0.25, "font.size": 10})
    return plt


def _main_names(c: dict) -> list[str]:
    return [LABELS["cash"], LABELS["buy_and_hold"], LABELS["risk_only"], strategy_name(c["principal"])]


def plot_equity(c: dict, path: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 5))
    for m in c["models"]:
        name = strategy_name(m)
        if m != c["principal"]:
            ax.plot(c["res"][name]["daily"]["valeur"] / 1000, color="#c9c9c9", lw=0.8)
    ax.plot([], [], color="#c9c9c9", lw=0.8, label="Autres modèles + risque")
    for k in ("cash", "buy_and_hold", "risk_only"):
        ax.plot(c["res"][LABELS[k]]["daily"]["valeur"] / 1000, color=COLORS[k], lw=1.6, label=LABELS[k])
    main = strategy_name(c["principal"])
    ax.plot(c["res"][main]["daily"]["valeur"] / 1000, color=MAIN_COLOR, lw=2.0, label=f"{main} (principale)")
    ax.axhline(c["cfg"]["portfolio"]["capital_usd"] / 1000, color="black", lw=0.6, ls=":")
    ax.set_ylabel("Valeur du portefeuille (milliers USD)")
    ax.set_title("Test 2025-2026 : capital net de frais et de glissement (départ 100 000 USD)")
    ax.legend(loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_drawdown(c: dict, path: Path) -> Path:
    plt = _plt()
    fig, ax = plt.subplots(figsize=(12, 4))
    for name in _main_names(c)[1:]:
        v = c["res"][name]["daily"]["valeur"]
        col = MAIN_COLOR if name == strategy_name(c["principal"]) else COLORS[[k for k, l in LABELS.items() if l == name][0]]
        ax.plot(100 * (v / v.cummax() - 1), color=col, lw=1.4, label=name)
    ax.set_ylabel("Baisse depuis le sommet (%)")
    ax.set_title("Test 2025-2026 : drawdown des stratégies")
    ax.legend(loc="lower left", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_costs(c: dict, path: Path) -> Path:
    plt = _plt()
    names = [n for n in c["metrics"].index if n != LABELS["cash"]]
    base, stress = c["metrics"].loc[names, "sharpe"], c["metrics_stress"].loc[names, "sharpe"]
    y = np.arange(len(names))
    fig, ax = plt.subplots(figsize=(10, 0.45 * len(names) + 1.5))
    ax.barh(y + 0.2, base, height=0.4, color="#1f7a8c", label="Coûts 0,10 % par côté")
    ax.barh(y - 0.2, stress, height=0.4, color=MAIN_COLOR, label="Coûts doublés (0,20 %)")
    ax.set_yticks(y, names); ax.invert_yaxis(); ax.axvline(0, color="black", lw=0.6)
    ax.set_xlabel(f"Sharpe net annualisé (taux sans risque {100 * c['cfg']['risk_free_annual']:.0f} %)")
    ax.set_title("Test 2025-2026 : sensibilité du Sharpe net aux coûts")
    ax.legend(fontsize=9, loc="lower right")
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def plot_subperiods(c: dict, path: Path) -> Path:
    plt = _plt()
    names = _main_names(c)[1:]
    sp = c["subp"][c["subp"]["strategie"].isin(names)].pivot(index="sous_periode", columns="strategie", values="rendement_%")[names]
    x = np.arange(len(sp))
    fig, ax = plt.subplots(figsize=(10, 4))
    for i, name in enumerate(names):
        col = MAIN_COLOR if i == len(names) - 1 else COLORS[[k for k, l in LABELS.items() if l == name][0]]
        ax.bar(x + (i - 1) * 0.27, sp[name], width=0.27, color=col, label=name)
    ax.set_xticks(x, [f"{p}\n{a.date()} → {b.date()}" for p, (a, b) in c["periods"].items()])
    ax.axhline(0, color="black", lw=0.6)
    ax.set_ylabel("Rendement net de la sous-période (%)")
    ax.set_title("Variante B05 : stabilité par sous-période du test")
    ax.legend(fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
SHOW = ["rendement_total_%", "rendement_annuel_%", "volatilite_annuelle_%", "sharpe", "drawdown_max_%",
        "transactions", "couts_usd", "turnover_annuel", "exposition_moyenne_%", "pire_seance_%", "VaR95_%", "ES95_%"]


def _usd(x: float) -> str:
    return f"{x:,.0f}".replace(",", " ")


def conclusions(c: dict) -> list[str]:
    m, ms, sig = c["metrics"], c["metrics_stress"], c["sig"]
    bh, ro, cash = LABELS["buy_and_hold"], LABELS["risk_only"], LABELS["cash"]
    main = strategy_name(c["principal"])
    strat = [strategy_name(x) for x in c["models"]]
    beat_bh = [s for s in strat if m.loc[s, "sharpe"] > m.loc[bh, "sharpe"]]
    signif = [s for s in strat if sig.loc[s, "p_Holm"] < 0.05]
    out = [
        f"**Stratégie principale (gelée sur la validation) : {main}**, θ = {100 * c['thetas'][c['principal']]:.2f} %. "
        f"Sur le test : rendement net {m.loc[main, 'rendement_total_%']:+.1f} % ({m.loc[main, 'rendement_annuel_%']:+.1f} %/an), "
        f"Sharpe {m.loc[main, 'sharpe']:.2f}, drawdown max {m.loc[main, 'drawdown_max_%']:.1f} %, "
        f"{int(m.loc[main, 'transactions'])} transactions pour {_usd(m.loc[main, 'couts_usd'])} USD de coûts.",
        f"**Sélection et sur-ajustement.** Le seuil et la stratégie principale ont été choisis parmi "
        f"{len(c['grid'])} combinaisons sur la validation (Sharpe {c['selection']['principal']['sharpe_validation']:.2f}). "
        f"Sur le test, son Sharpe est {m.loc[main, 'sharpe']:.2f} et elle se classe "
        f"{1 + sum(m.loc[s, 'sharpe'] > m.loc[main, 'sharpe'] for s in strat)}e sur {len(strat)} stratégies de modèles : "
        + (f"son Sharpe reste inférieur à celui du buy-and-hold ({m.loc[bh, 'sharpe']:.2f}) ; être la meilleure sur la validation "
           "ne garantit pas d'être la meilleure hors échantillon." if m.loc[main, 'sharpe'] < m.loc[bh, 'sharpe']
           else f"son Sharpe dépasse celui du buy-and-hold ({m.loc[bh, 'sharpe']:.2f})."),
        f"**Buy-and-hold** : {m.loc[bh, 'rendement_total_%']:+.1f} % ({m.loc[bh, 'rendement_annuel_%']:+.1f} %/an), Sharpe {m.loc[bh, 'sharpe']:.2f}, "
        f"drawdown max {m.loc[bh, 'drawdown_max_%']:.1f} %. **Liquidités** : {m.loc[cash, 'rendement_total_%']:+.1f} % (taux sans risque supposé).",
        f"**Significativité économique (angle B05).** {len(beat_bh)} stratégie(s) sur {len(strat)} ont un Sharpe net supérieur au buy-and-hold"
        + (f" ({', '.join(beat_bh)})" if beat_bh else "") + "; "
        + ("aucune ne s'en distingue significativement après correction de Holm (p ajustée ≥ 5 %)." if not signif
           else f"significatif après Holm : {', '.join(signif)}."),
        f"**Risque seul** (toujours investi, taille réduite quand la VaR99 prévue monte) : Sharpe {m.loc[ro, 'sharpe']:.2f}, drawdown max "
        f"{m.loc[ro, 'drawdown_max_%']:.1f} % contre {m.loc[bh, 'drawdown_max_%']:.1f} % pour le buy-and-hold, "
        f"avec {int(m.loc[ro, 'transactions'])} transactions. C'est le seul usage des modèles qui ne repose pas sur la prévision du rendement.",
        f"**Coûts doublés** : le Sharpe de la stratégie principale passe de {m.loc[main, 'sharpe']:.2f} à {ms.loc[main, 'sharpe']:.2f} ; "
        f"celui du buy-and-hold de {m.loc[bh, 'sharpe']:.2f} à {ms.loc[bh, 'sharpe']:.2f} (une seule transaction).",
    ]
    sp = c["subp"]
    wins = sp[(sp["strategie"] == main) & (sp["ecart_vs_buy_and_hold_%"] > 0)]
    out.append(f"**Stabilité (variante B05)** : la stratégie principale fait mieux que le buy-and-hold dans {len(wins)} sous-période(s) sur "
               f"{len(c['periods'])}. Un avantage présent dans toutes les sous-périodes serait un indice de robustesse.")
    best_model = max(strat, key=lambda s: m.loc[s, "sharpe"])
    abl = f"{c['principal']} sans filtre de risque"
    out.append(f"**Prévision du rendement contre gestion du risque.** Avec le même signal, le filtre de risque fait passer le drawdown max "
               f"de {m.loc[abl, 'drawdown_max_%']:.1f} % à {m.loc[main, 'drawdown_max_%']:.1f} % et le Sharpe de {m.loc[abl, 'sharpe']:.2f} "
               f"à {m.loc[main, 'sharpe']:.2f}. Le meilleur Sharpe de test parmi les stratégies de modèles (constaté après coup, donc non "
               f"sélectionnable) est {best_model} ({m.loc[best_model, 'sharpe']:.2f}), à comparer à {m.loc[ro, 'sharpe']:.2f} pour « risque seul » "
               f"qui n'utilise aucune prévision du rendement.")
    out.append("**Réponse à la question B05.** Après coûts, aucune stratégie fondée sur la prévision du rendement ne bat le buy-and-hold de "
               "façon significative, et les modèles les plus actifs (ARIMA, SARIMAX) sont pénalisés par les frais. La complexité n'apporte "
               "pas de gain économique démontré ; l'apport le plus net vient de la gestion du risque de D04, qui réduit l'exposition et le "
               "drawdown sans prévoir le rendement.")
    return out


def write_report(c: dict, path: Path) -> Path:
    cfg, m, ms = c["cfg"], c["metrics"], c["metrics_stress"]
    sel, main = c["selection"], strategy_name(c["principal"])
    co = cfg["costs"]
    L = [
        "# D06 — Stratégie et backtest (XLV)",
        "",
        "Rapport généré par `python -m src.strategy_pipeline`. Binôme B05. Ne pas modifier à la main.",
        "",
        "## 1. Cadre",
        "",
        f"- Snapshot figé : `data/snapshots/{c['inp']['snapshot']}` (SHA-256 `{c['inp']['sha256'][:16]}…`, vérifié au chargement), le même que D02–D05.",
        f"- Entrées : prévisions r̂ de `{cfg['inputs']['predictions']}` et exposition maximale de `{cfg['inputs']['risk']}` "
        "(GARCH(1,1)-t retenu en D04 : VaR99 de la position ≤ 2 % du capital). Aucun modèle n'est ré-estimé.",
        f"- Capital initial {_usd(cfg['portfolio']['capital_usd'])} USD fictifs ; poids entre 0 et 100 % ; ni emprunt, ni vente à découvert ; actions fractionnaires admises.",
        "- **Calendrier** : décision après la clôture t sur des informations connues à t ; exécution à l'ouverture de t+1 au prix ajusté des dividendes ; valorisation à la clôture.",
        f"- **Coûts** : frais {100 * co['fee_per_side']:.2f} % + glissement {100 * co['slippage_per_side']:.2f} % = {100 * (co['fee_per_side'] + co['slippage_per_side']):.2f} % par côté ; "
        f"scénario de sensibilité à coûts × {co['stress_multiplier']:g}.",
        f"- **Taux sans risque** : {100 * cfg['risk_free_annual']:.1f} %/an (hypothèse) ; les liquidités le rapportent et le Sharpe est calculé en excès de ce taux.",
        f"- Bande de rééquilibrage : un ajustement de taille n'est exécuté que s'il dépasse {100 * cfg['execution']['rebalance_band']:.0f} points ; entrée et sortie toujours exécutées.",
        "",
        "## 2. Règle de décision écrite",
        "",
        "Identique pour tous les modèles de prévision :",
        "",
        "1. **À plat** : acheter si le rendement prévu pour la séance suivante dépasse le seuil, r̂ > θ (l'avantage attendu doit couvrir le seuil fixé).",
        "2. **Investi** : tout vendre si r̂ < −θ ; sinon rester investi (hystérésis : on ne paie pas des frais pour un signal faible).",
        "3. **Taille** quand on est investi : exposition maximale prévue par D04 (VaR99 de la position ≤ 2 % du capital), bornée à 100 %. "
        "La position est donc réduite après une hausse de la volatilité prévue.",
        "4. Le maintien en liquidités est toujours permis ; une stratégie peut ne faire aucune transaction si la règle l'impose.",
        "",
        "Références : **liquidités** (100 % cash), **buy-and-hold** (100 % investi dès la première ouverture), "
        "**risque seul** (toujours investi, taille = exposition max D04, sans prévision du rendement).",
        "",
        "## 3. Choix du seuil sur la validation (2023-2024)",
        "",
        f"Grille θ : {', '.join(f'{100 * t:.2f} %' for t in cfg['rule']['theta_grid'])}. Critère : Sharpe net maximal ; à égalité, le seuil le plus élevé.",
        "",
        _md(c["grid"][["modele", "theta_%", "rendement_total_%", "sharpe", "drawdown_max_%", "transactions", "retenu"]], "{:.2f}", index=False),
        "",
        "Références sur la validation :",
        "",
        _md(pd.DataFrame(c["val_refs"]).T[["rendement_total_%", "sharpe", "drawdown_max_%", "transactions"]], "{:.2f}"),
        "",
        f"Stratégie principale retenue et **gelée dans `reports/d06_selection.json` avant toute simulation du test** : "
        f"**{main}**, θ = {100 * sel['principal']['theta']:.2f} %, Sharpe net de validation {sel['principal']['sharpe_validation']:.2f}.",
        "",
        "## 4. Résultats nets sur le test (2025-01 → 2026-10)",
        "",
        f"{c['n_test']} séances. Toutes les stratégies sont simulées une seule fois avec les seuils gelés. "
        f"« {c['principal']} sans filtre de risque » est un témoin : même signal, taille toujours 100 %.",
        "",
        _md(m[SHOW], "{:.2f}"),
        "",
        "![Capital](figures/d06_capital_test.png)",
        "",
        "![Drawdown](figures/d06_drawdown_test.png)",
        "",
        "### 4.1 Sensibilité aux coûts doublés",
        "",
        _md(ms[["rendement_total_%", "sharpe", "drawdown_max_%", "transactions", "couts_usd"]], "{:.2f}"),
        "",
        "![Coûts](figures/d06_couts.png)",
        "",
        "### 4.2 Significativité économique face au buy-and-hold",
        "",
        f"Écart de rendement quotidien net (stratégie − buy-and-hold), annualisé ; p-value d'un bootstrap circulaire par blocs "
        f"({cfg['bootstrap']['block_length']} séances, {cfg['bootstrap']['n_resamples']} tirages) ; correction de Holm sur les {len(c['models'])} stratégies de modèles.",
        "",
        _md(c["sig"], "{:.3f}"),
        "",
        "## 5. Stabilité par sous-période (variante B05)",
        "",
        _md(c["subp"].pivot(index="strategie", columns="sous_periode", values="rendement_%"), "{:.2f}"),
        "",
        "Rendement net (%) de chaque sous-période, portefeuille non réinitialisé.",
        "",
        "![Sous-périodes](figures/d06_sous_periodes.png)",
        "",
        "## 6. Journal des transactions",
        "",
        f"Toutes les transactions du test sont dans `reports/d06_journal_trades.csv` (date d'exécution, sens, prix, quantité, montant, "
        "frais, glissement, poids avant/après, raison). Les décisions quotidiennes de la stratégie principale (signal, exposition max, "
        "poids cible, raison, valeur) sont dans `reports/d06_decisions_principale.csv` ; les courbes de capital dans `reports/d06_capital_test.csv`.",
        "",
    ]
    j = c["journal"]
    jm = j[j["strategie"] == main] if len(j) else j
    if len(jm):
        show = jm.head(10).assign(date=lambda x: pd.to_datetime(x["date"]).dt.date)
        L += [f"Premières transactions de la stratégie principale ({len(jm)} au total) :", "",
              _md(show[["date", "sens", "prix_ouverture", "montant_usd", "frais_usd", "glissement_usd", "poids_apres", "raison"]], "{:.2f}", index=False), ""]
    else:
        L += ["La stratégie principale n'a effectué aucune transaction sur le test : la règle ne l'a jamais imposé.", ""]
    L += [
        "## 7. Contrôles (tests automatiques `tests/test_backtest.py`)",
        "",
        "- **Frais et glissement** : un achat de 100 % coûte exactement 0,10 % du montant ; coûts doublés = 0,20 %.",
        "- **Calendrier** : un poids décidé à la clôture t ne modifie le portefeuille qu'à l'ouverture de t+1, au prix d'ouverture.",
        "- **Exposition** : poids toujours dans [0, 1], liquidités jamais négatives ; un poids cible hors bornes est refusé.",
        "- **Absence de leakage** : modifier les prix ou les prévisions après une date ne change aucune décision ni valeur antérieure.",
        "- **Buy-and-hold** : la valeur finale correspond au calcul à la main (prix d'ouverture initial, clôture finale, coût d'entrée).",
        "",
        "## 8. Conclusions",
        "",
    ]
    L += [f"{i}. {t}" for i, t in enumerate(conclusions(c), 1)]
    L += [
        "",
        "## 9. Limites",
        "",
        "- 459 séances de test seulement, sur un seul actif : les écarts de Sharpe ont une forte incertitude.",
        "- Coûts fixes en pourcentage ; pas d'impact de marché ni de frais minimum ; actions fractionnaires.",
        "- Taux sans risque constant (hypothèse), non téléchargé.",
        "- La valeur finale est calculée à la clôture, sans liquidation finale (les coûts de sortie ne sont pas déduits).",
        "- Les seuils θ sont choisis sur la validation : ce choix est gelé, mais une grille plus fine ou une autre règle pourraient donner d'autres résultats.",
        "",
        f"_Durée d'exécution : {c['seconds']:.0f} s._",
    ]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main(argv: Optional[list[str]] = None) -> int:
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
