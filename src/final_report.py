"""Livrable D10 — rapport final du projet QUANT LAB (binôme B05 · XLV).

Le rapport ne recalcule aucun modèle : il lit les résultats gelés de D02 à D09 dans ``reports/`` et en tire
la réponse à la question B05. Tous les chiffres viennent donc des mêmes fichiers que l'application (D07) et
la vérification de reproductibilité (D09) ; aucun n'est recopié à la main.

Lancement :  ``python -m src.final_report``   (sans réseau, ~3 s)
Sorties    :  reports/d10_rapport_final.md       rapport final
              reports/d10_chiffres_cles.json     chiffres clés (lus par la présentation de soutenance)
              reports/figures/d10_synthese.png   figure de synthèse (prévision, risque, stratégie)

À relancer après chaque séance de paper trading (D08) : la section correspondante se met à jour seule.
"""
from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from src.data import ROOT, read_manifest  # noqa: E402

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
SNAPSHOTS = ROOT / "data" / "snapshots"

#: Libellés lisibles des modèles de prévision du rendement (D03, D05).
LABELS = {
    "zero": "Marche aléatoire (r̂ = 0)", "hist_mean": "Moyenne historique", "ma60": "Moyenne mobile 60 j",
    "naive": "Naïve (r̂ = r d'hier)", "ARIMA": "ARIMA(3,0,2)", "SARIMA": "SARIMA", "SARIMAX": "SARIMAX (+ SPY t-1)",
    "Ridge": "Ridge", "RandomForest": "Forêt aléatoire", "GradientBoosting": "Gradient boosting", "MLP": "MLP (PyTorch)",
}
FAMILY = {"zero": "Référence", "hist_mean": "Référence", "ma60": "Référence", "naive": "Référence",
          "ARIMA": "Économétrie", "SARIMA": "Économétrie", "SARIMAX": "Économétrie",
          "Ridge": "ML", "RandomForest": "ML", "GradientBoosting": "ML", "MLP": "DL"}
FORECAST_ORDER = ["zero", "hist_mean", "ma60", "ARIMA", "SARIMAX", "Ridge", "RandomForest", "GradientBoosting", "MLP"]
STRATEGY_ORDER = ["Buy-and-hold", "Risque seul (VaR99)", "GradientBoosting + risque", "Ridge + risque",
                  "RandomForest + risque", "MLP + risque", "ARIMA + risque", "SARIMAX + risque", "Liquidités"]

# Palette commune avec la présentation (thème de l'équipe).
INK, TEAL, ORANGE, SAND, GREY, LIGHT = "#1B2A33", "#1F7A8C", "#E4572E", "#F2A541", "#5C6B73", "#EAF2F3"


# --------------------------------------------------------------------------- #
# Lecture des résultats gelés
# --------------------------------------------------------------------------- #
def _csv(name: str, **kw) -> pd.DataFrame:
    return pd.read_csv(REPORTS / name, **kw)


def _json(name: str) -> dict:
    return json.loads((REPORTS / name).read_text(encoding="utf-8"))


def _yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def fr(x: float, d: int = 2, sign: bool = False) -> str:
    """Nombre au format français (virgule décimale, espace fine pour les milliers)."""
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "—"
    s = f"{x:+,.{d}f}" if sign else f"{x:,.{d}f}"
    return s.replace(",", " ").replace(".", ",").replace("-", "−")


def pct(x: float, d: int = 1, sign: bool = False) -> str:
    return fr(x, d, sign) + " %"


def collect() -> dict:
    """Rassemble les chiffres clés de D02 à D09 (dictionnaire sérialisable en JSON)."""
    data_cfg, strat_cfg = _yaml("data.yaml"), _yaml("strategy.yaml")
    snap = SNAPSHOTS / data_cfg["snapshot"]
    manifest = read_manifest(snap)

    # D02 — données
    checks = _csv("d02_quality_checks.csv")
    raw = pd.read_csv(snap, usecols=["date", "ticker"])
    xlv = raw[raw["ticker"] == "XLV"]["date"]
    d02 = {"snapshot": snap.name, "sha256": manifest["sha256"], "acquis_utc": manifest.get("acquired_at_utc")
           or manifest.get("acquisition_utc") or manifest.get("created_at_utc"),
           "seances_par_ticker": int(len(xlv)), "premiere": str(xlv.min()), "derniere": str(xlv.max()),
           "controles": int(len(checks)), "controles_ok": int((checks["statut"] == "OK").sum()),
           "controles_info": int((checks["statut"] == "INFO").sum()),
           "controles_echec": int((checks["statut"] == "FAIL").sum()), "splits": data_cfg["splits"]}

    # D03 + D05 — prévision du rendement (le tableau D05 reprend les références et D03)
    fc = _csv("d05_test_metrics.csv").set_index("modele")
    d03 = _csv("d03_test_metrics.csv").set_index("modele")
    sub = _csv("d05_test_subperiods.csv")
    ratio = sub.pivot(index="modele", columns="periode", values="ratio_RMSE_zero")
    val = _csv("d05_validation_metrics.csv").set_index("modele")
    forecast = []
    for m in FORECAST_ORDER:
        r = fc.loc[m]
        forecast.append({
            "modele": m, "libelle": LABELS[m], "famille": FAMILY[m], "rmse_pct": float(r["RMSE_%"]),
            "ratio_rw": float(r["ratio_RMSE_zero"]), "ratio_rw_validation": float(val.loc[m, "ratio_RMSE_zero"]),
            "da_pct": 100 * float(r["DA"]), "dm_p": None if pd.isna(r["DM_p"]) else float(r["DM_p"]),
            "p_holm": None if pd.isna(r.get("p_Holm")) else float(r["p_Holm"]),
            "pt_p": None if pd.isna(r.get("DA_PT_p")) else float(r["DA_PT_p"]),
            "pt_holm": None if pd.isna(r.get("DA_PT_Holm")) else float(r["DA_PT_Holm"]),
            "sous_periodes": {t: float(ratio.loc[m, t]) for t in ratio.columns},
            "victoires_sous_periodes": int((ratio.loc[m] < 1).sum()) if m != "zero" else None,
        })
    best_ml = min((f for f in forecast if FAMILY[f["modele"]] in {"ML", "DL"}), key=lambda f: f["rmse_pct"])
    sel05 = _json("d05_selection.json")
    params = _csv("d05_parcimonie.csv").set_index("modele")["parametres"].astype(int).to_dict()
    d03_sel = _json("d03_selection.json")

    # D04 — risque
    sel04 = _json("d04_selection.json")
    var = _csv("d04_test_var.csv")
    vol = _csv("d04_test_volatilite.csv").set_index("modele")
    risk_rows = []
    for _, r in var.iterrows():
        risk_rows.append({"modele": r["modele"], "niveau": float(r["niveau"]), "exceptions": int(r["exceptions"]),
                          "attendues": float(r["attendues"]), "kupiec_p": float(r["Kupiec_p"]),
                          "zone": r["zone_Bale"]})
    chosen = sel04["selected_model"]["name"]
    d04 = {"modele_retenu": chosen, "var": risk_rows,
           "qlike": {m: float(vol.loc[m, "QLIKE"]) for m in vol.index},
           "qlike_dm_p_vs_ewma": {m: (None if pd.isna(vol.loc[m, "DM_vs_EWMA_p"]) else float(vol.loc[m, "DM_vs_EWMA_p"]))
                                   for m in vol.index},
           "budget_var99_pct_capital": float(_yaml("risk.yaml")["position_limit"]["max_var99_pct_capital"])}

    # D06 — stratégie
    sel06 = _json("d06_selection.json")
    tm = _csv("d06_test_metrics.csv").set_index("strategie")
    td = _csv("d06_test_metrics_couts_doubles.csv").set_index("strategie")
    sig = _csv("d06_significativite.csv").set_index("strategie")
    ssub = _csv("d06_test_subperiods.csv")
    strategies = []
    for s in STRATEGY_ORDER:
        r = tm.loc[s]
        sp = ssub[ssub["strategie"] == s].set_index("sous_periode")
        strategies.append({
            "strategie": s, "rendement_pct": float(r["rendement_total_%"]), "rendement_annuel_pct": float(r["rendement_annuel_%"]),
            "volatilite_pct": float(r["volatilite_annuelle_%"]),
            "sharpe": None if pd.isna(r["sharpe"]) else float(r["sharpe"]), "drawdown_pct": float(r["drawdown_max_%"]),
            "transactions": int(r["transactions"]), "couts_usd": float(r["couts_usd"]),
            "exposition_pct": float(r["exposition_moyenne_%"]), "valeur_finale_usd": float(r["valeur_finale_usd"]),
            "sharpe_couts_doubles": None if pd.isna(td.loc[s, "sharpe"]) else float(td.loc[s, "sharpe"]),
            "p_bootstrap": None if s not in sig.index or pd.isna(sig.loc[s, "p_bootstrap"]) else float(sig.loc[s, "p_bootstrap"]),
            "p_holm": None if s not in sig.index or pd.isna(sig.loc[s, "p_Holm"]) else float(sig.loc[s, "p_Holm"]),
            "sous_periodes_pct": {t: float(sp.loc[t, "rendement_%"]) for t in sp.index},
            "sous_periodes_battues": int((sp["ecart_vs_buy_and_hold_%"] > 0).sum()) if s != "Buy-and-hold" else None,
        })
    model_strats = [s for s in strategies if s["p_holm"] is not None]
    d06 = {"principale": sel06["principal"]["strategy"], "theta_pct": 100 * float(sel06["principal"]["theta"]),
           "sharpe_validation": float(sel06["principal"]["sharpe_validation"]), "strategies": strategies,
           "frais_par_cote_pct": 100 * (strat_cfg["costs"]["fee_per_side"] + strat_cfg["costs"]["slippage_per_side"]),
           "taux_sans_risque_pct": 100 * float(strat_cfg["risk_free_annual"]),
           "capital_usd": float(strat_cfg["portfolio"]["capital_usd"]),
           "significatives_holm": [s["strategie"] for s in model_strats if s["p_holm"] < 0.05],
           # toutes les stratégies de modèles testées contre le buy-and-hold (y compris hist_mean + risque)
           "sharpe_superieur_bh": [s for s in sig.index if not pd.isna(sig.loc[s, "p_Holm"])
                                   and not pd.isna(tm.loc[s, "sharpe"]) and tm.loc[s, "sharpe"] > tm.loc["Buy-and-hold", "sharpe"]],
           "n_strategies_modeles": int(sig["p_Holm"].notna().sum())}

    # D08 — paper trading
    journal = _csv("d08_paper_journal.csv")
    replay = _csv("d08_rejeu_journal.csv")
    state = _json("d08_etat_portefeuille.json")
    nxt = _json("d08_prochain_ordre.json")
    min_sessions = int(_yaml("paper.yaml")["min_sessions"])
    d08 = {"seances": int(len(journal)), "minimum": min_sessions, "gel": state["gel_strategie"],
           "premiere_seance": state["premiere_seance_officielle"], "snapshot": state["snapshot"],
           "valeur_usd": float(journal["valeur_usd"].iloc[-1]) if len(journal) else float(state["etat"]["liquidites"]),
           "ordres": int((journal["ordre"] != "aucun").sum()) if len(journal) else 0,
           "derniere_seance": str(journal["date_seance"].iloc[-1]) if len(journal) else None,
           "prochain_ordre": {"seance": nxt["seance"], "poids_cible": float(nxt["poids_cible"]), "raison": nxt["raison"]},
           "rejeu": {"seances": int(len(replay)), "debut": str(replay["date_seance"].iloc[0]),
                     "fin": str(replay["date_seance"].iloc[-1]),
                     "rendement_pct": 100 * (float(replay["valeur_usd"].iloc[-1]) / d06["capital_usd"] - 1),
                     "buy_and_hold_pct": 100 * (float(replay["valeur_buy_and_hold_usd"].iloc[-1]) / d06["capital_usd"] - 1),
                     "achats": int((replay["ordre"] != "aucun").sum())}}

    # D09 — reproductibilité
    integ = _csv("d09_integrite.csv")
    verif = _csv("d09_verification.csv") if (REPORTS / "d09_verification.csv").exists() else pd.DataFrame()
    d09 = {"controles": int(len(integ)), "echecs": int((integ["statut"] == "ECHEC").sum()),
           "fichiers_compares": int(len(verif)),
           "identiques": int((verif["statut"] == "identique").sum()) if len(verif) else 0,
           "equivalents": int((verif["statut"] == "équivalent").sum()) if len(verif) else 0,
           "ecarts": int((~verif["statut"].isin(["identique", "équivalent", "figure différente"])).sum()) if len(verif) else 0,
           "environnement": _json("d09_environnement.json")}

    return {"genere_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "question": "Les modèles complexes apportent-ils quelque chose face à des références simples sur un "
                        "secteur relativement défensif ?",
            "d02": d02,
            "prevision": {"modeles": forecast, "meilleur_ml": best_ml["modele"],
                          "selection_d03": d03_sel["models"]["ARIMA"], "parametres": params,
                          "hyperparametres_d05": {k: v for k, v in sel05["models"].items()},
                          "n_test": int(fc.loc["zero", "n"]), "n_validation": int(val.loc["zero", "n"]),
                          "sarima_ratio_rw": float(d03.loc["SARIMA", "ratio_RMSE_zero"])},
            "d04": d04, "d06": d06, "d08": d08, "d09": d09}


# --------------------------------------------------------------------------- #
# Figure de synthèse
# --------------------------------------------------------------------------- #
def synthesis_figure(k: dict, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), gridspec_kw={"width_ratios": [1.05, 1]})

    # (a) Ratio RMSE / marche aléatoire par sous-période
    ax = axes[0]
    models = [f for f in k["prevision"]["modeles"] if f["modele"] != "zero"]
    periods = list(models[0]["sous_periodes"])
    mat = np.array([[f["sous_periodes"][t] for t in periods] + [f["ratio_rw"]] for f in models])
    lim = max(0.03, float(np.abs(mat - 1).max()))
    im = ax.imshow(mat - 1, cmap="RdBu_r", vmin=-lim, vmax=lim, aspect="auto")
    ax.set_xticks(range(len(periods) + 1), periods + ["Test"])
    ax.set_yticks(range(len(models)), [f["libelle"] for f in models])
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            ax.text(j, i, f"{mat[i, j]:.3f}".replace(".", ","), ha="center", va="center", fontsize=8.5,
                    color=INK, fontweight="bold" if j == mat.shape[1] - 1 else "normal")
    ax.axvline(len(periods) - 0.5, color="white", lw=3)
    ax.set_title("(a) Prévision du rendement : RMSE / marche aléatoire\n< 1 (bleu) = mieux que r̂ = 0", fontsize=11, loc="left")
    fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02, label="ratio − 1")

    # (b) Stratégies : rendement net et drawdown sur le test
    ax = axes[1]
    strats = [s for s in k["d06"]["strategies"] if s["strategie"] != "Liquidités"]
    names = [s["strategie"] for s in strats]
    y = np.arange(len(strats))
    colors = [GREY if n == "Buy-and-hold" else TEAL if n == "Risque seul (VaR99)" else
              ORANGE if n == k["d06"]["principale"] else "#7FB7BE" for n in names]
    ax.barh(y, [s["rendement_pct"] for s in strats], color=colors, height=0.62)
    ax.barh(y, [s["drawdown_pct"] for s in strats], color=colors, height=0.62, alpha=0.35)
    cash = next(s for s in k["d06"]["strategies"] if s["strategie"] == "Liquidités")["rendement_pct"]
    ax.axvline(cash, color=SAND, ls="--", lw=1.4)
    ax.text(cash, len(strats) - 0.35, " liquidités", color="#9A6A12", fontsize=8.5, va="bottom")
    ax.axvline(0, color=INK, lw=0.8)
    for i, s in enumerate(strats):
        sh = "—" if s["sharpe"] is None else f"{s['sharpe']:.2f}".replace(".", ",")
        ax.text(max(s["rendement_pct"], 0) + 0.8, i, f"{s['rendement_pct']:+.1f} %  (Sharpe {sh})".replace(".", ",", 1),
                va="center", fontsize=8.5, color=INK)
    ax.set_yticks(y, names)
    ax.invert_yaxis()
    ax.set_xlim(min(s["drawdown_pct"] for s in strats) - 3, max(s["rendement_pct"] for s in strats) + 22)
    ax.set_xlabel("% du capital (test 2025-01 → 2026-10, nets de coûts)")
    ax.set_title("(b) Stratégies : rendement net (barre pleine)\net drawdown maximal (barre claire)", fontsize=11, loc="left")
    for a in axes:
        a.spines[["top", "right"]].set_visible(False)
    fig.suptitle("QUANT LAB · XLV — synthèse du test final", fontsize=13, fontweight="bold", x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return path


# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
def _md(rows: list[list], header: list[str]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    out += ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]
    return "\n".join(out)


def _p(x: Optional[float]) -> str:
    if x is None:
        return "—"
    return "< 0,001" if x < 0.001 else fr(x, 3 if x < 0.1 else 2)


def write_report(k: dict, figure: Path, path: Path) -> Path:
    d02, pv, d04, d06, d08, d09 = k["d02"], k["prevision"], k["d04"], k["d06"], k["d08"], k["d09"]
    fm = {f["modele"]: f for f in pv["modeles"]}
    st = {s["strategie"]: s for s in d06["strategies"]}
    rw = fm["zero"]
    best = fm[pv["meilleur_ml"]]
    principal, bh, ro, cash = st[d06["principale"]], st["Buy-and-hold"], st["Risque seul (VaR99)"], st["Liquidités"]
    sp = d02["splits"]
    ml = [m for m in ("Ridge", "RandomForest", "GradientBoosting", "MLP")]
    ml_below = [LABELS[m] for m in ml if fm[m]["ratio_rw"] < 1]
    ml_signif = [LABELS[m] for m in ml if fm[m]["p_holm"] is not None and fm[m]["p_holm"] < 0.05]
    beats_bh = d06["sharpe_superieur_bh"]
    zone = {"vert": "verte", "jaune": "jaune", "rouge": "rouge"}
    var99 = {r["modele"]: r for r in d04["var"] if abs(r["niveau"] - 0.99) < 1e-9}
    chosen99 = var99[d04["modele_retenu"]]
    green99 = [m for m, r in var99.items() if r["zone"] == "vert"]
    stable = [LABELS[m] for m in FORECAST_ORDER[1:] if fm[m]["victoires_sous_periodes"] == 4]
    paper_done = d08["seances"] >= d08["minimum"]

    L = ["# QUANT LAB — Rapport final (D10)", "",
         "**Analyse et trading quantitatif de l'ETF XLV (Health Care Select Sector SPDR Fund)**  ",
         "Binôme B05 : EL OTMANI Mouad · Seyid Ahmed SALEM — Module Trading Intelligent, Faculté des Sciences de Rabat, "
         "Université Mohammed V (encadrant : M. Tawfik Masrour), 2026–2027.", "",
         "> Fichier généré par `python -m src.final_report` à partir des résultats gelés de `reports/` (D02 à D09). "
         "Ne pas modifier à la main : relancer la commande.", "",
         "## Résumé", "",
         f"**Question (variante B05).** {k['question']} Nous l'avons testée sur XLV (benchmark SPY), en données "
         f"journalières de {d02['premiere'][:4]} à {d02['derniere'][:4]}, avec un protocole unique : apprentissage "
         f"{sp['train']['start'][:4]}–{sp['train']['end'][:4]}, choix des réglages {sp['validation']['start'][:4]}–"
         f"{sp['validation']['end'][:4]}, test final de {pv['n_test']} séances ({sp['test']['start'][:7]} → "
         f"{sp['test']['end'][:7]}) découpé en quatre sous-périodes, décisions après la clôture et exécution à "
         f"l'ouverture suivante, coûts de {fr(d06['frais_par_cote_pct'], 2)} % par côté.", "",
         "**Réponse.**", "",
         f"1. **Prévoir le rendement : non.** Aucun modèle (ARIMA, SARIMAX, Ridge, forêt, boosting, MLP) ne bat "
         f"significativement la marche aléatoire. Le meilleur, {best['libelle']}, a une erreur égale à "
         f"{fr(best['ratio_rw'], 3)} fois celle de r̂ = 0 (p ajustée de Holm = {_p(best['p_holm'])}).",
         f"2. **Prévoir le risque : oui.** Le {d04['modele_retenu']} donne une VaR 99 % bien calibrée sur le test "
         f"({chosen99['exceptions']} dépassements pour {fr(chosen99['attendues'], 1)} attendus, zone {zone.get(chosen99['zone'], chosen99['zone'])} de Bâle).",
         f"3. **Gagner de l'argent avec la prévision : non démontré.** Après coûts, aucune stratégie de modèle ne bat "
         f"le buy-and-hold de façon significative. La stratégie principale, gelée sur la validation "
         f"({d06['principale']}), gagne {pct(principal['rendement_pct'], sign=True)} contre "
         f"{pct(bh['rendement_pct'], sign=True)} pour le buy-and-hold, avec un drawdown réduit "
         f"({pct(principal['drawdown_pct'])} contre {pct(bh['drawdown_pct'])}).",
         f"4. **L'apport utile vient de la gestion du risque.** Toujours investi mais avec une taille pilotée par la "
         f"VaR, « risque seul » obtient un Sharpe de {fr(ro['sharpe'])} (buy-and-hold : {fr(bh['sharpe'])}) et un "
         f"drawdown de {pct(ro['drawdown_pct'])}, sans aucune prévision du rendement.", "",
         "Sur ce secteur défensif, la complexité ne se justifie pas pour prévoir le rendement ; elle se justifie, "
         "modestement, pour mesurer et limiter le risque.", "",
         "## 1. Cadre et démarche", "",
         _md([["D02", "Collecte, snapshot daté et figé (SHA-256), 36 contrôles qualité", "`docs/livrables/D02_donnees.md`"],
              ["D03", "Références simples, ARIMA, SARIMA, SARIMAX, diagnostics", "`reports/d03_econometrie.md`"],
              ["D04", "ARCH-LM, GARCH(1,1), volatilité, VaR, ES, backtests", "`reports/d04_risque.md`"],
              ["D05", "Ridge, forêt aléatoire, gradient boosting, MLP", "`reports/d05_ml_dl.md`"],
              ["D06", "Règles de trading, moteur d'ordres, résultats nets de coûts", "`reports/d06_strategie.md`"],
              ["D07", "Application Streamlit (synthèse et six espaces, mode DEMO hors ligne)", "`docs/livrables/D07_application.md`"],
              ["D08", "Paper trading de la stratégie gelée sur des séances nouvelles", "`reports/d08_paper_trading.md`"],
              ["D09", "Tests, environnement figé, vérification de la reproductibilité", "`reports/d09_reproductibilite.md`"]],
             ["Livrable", "Contenu", "Détail"]), "",
         "Principes appliqués à tous les livrables :", "",
         "- **Choisir avant de tester.** Chaque choix (ordre ARIMA, modèle GARCH, hyperparamètres, seuil de trading) "
         "est fait sur la validation et écrit dans un fichier `d0X_selection.json` avant la première prévision du test.",
         "- **Pas d'information future.** Une prévision pour la séance t n'utilise que des données connues à la clôture "
         "de t-1 ; les modèles sont ré-estimés toutes les 21 séances sur les seules données passées (walk-forward). Des "
         "tests vérifient que modifier les données futures ne change aucune prévision passée.",
         "- **Toujours comparer à des références simples** : marche aléatoire (r̂ = 0), moyenne historique, moyenne "
         "mobile ; buy-and-hold et liquidités pour les stratégies.",
         "- **Stabilité (variante B05)** : chaque résultat est aussi mesuré dans les quatre sous-périodes du test "
         "(T1 = 2025 S1, T2 = 2025 S2, T3 = 2026 S1, T4 = juillet–octobre 2026).", "",
         "## 2. Données (D02)", "",
         f"- Source : Yahoo Finance via `yfinance`, XLV et SPY, prix ajustés des dividendes. Snapshot figé "
         f"`data/snapshots/{d02['snapshot']}` (SHA-256 `{d02['sha256'][:16]}…`, vérifié à chaque chargement).",
         f"- {fr(d02['seances_par_ticker'], 0)} séances par ticker, du {d02['premiere']} au {d02['derniere']} ; "
         f"l'année 2017 sert seulement à amorcer les variables retardées.",
         f"- {d02['controles']} contrôles qualité automatiques : {d02['controles_ok']} OK, {d02['controles_info']} "
         f"informations (rendements extrêmes de mars 2020, conservés et signalés), {d02['controles_echec']} échec.",
         "- Cible commune à D03 et D05 : le rendement logarithmique de XLV de la séance suivante.", "",
         "## 3. Prévision du rendement (D03 et D05)", "",
         f"Test final, {pv['n_test']} séances. Ratio = RMSE du modèle / RMSE de la marche aléatoire (< 1 = meilleur). "
         "« Sens » = part des séances où le signe du rendement est bien prévu. p (DM) : test de Diebold-Mariano "
         "contre la marche aléatoire ; p (Holm) : même test corrigé pour la comparaison de plusieurs modèles.", "",
         _md([[f["libelle"], f["famille"], fr(f["rmse_pct"], 4), fr(f["ratio_rw"], 3), pct(f["da_pct"]),
               _p(f["dm_p"]), _p(f["p_holm"]), "—" if f["victoires_sous_periodes"] is None else f"{f['victoires_sous_periodes']}/4",
               pv["parametres"].get(f["modele"], 0 if f["famille"] == "Référence" else "—")]
              for f in pv["modeles"]],
             ["Modèle", "Famille", "RMSE (%)", "Ratio", "Sens", "p (DM)", "p (Holm)", "T1–T4 < 1", "Paramètres"]), "",
         f"![Synthèse](figures/{figure.name})", "",
         "Lecture :", "",
         f"- **Aucun gain significatif.** {len(ml_below)} modèle(s) ML/DL sur 4 ont un ratio inférieur à 1 "
         f"({', '.join(ml_below) or 'aucun'}), mais aucun écart n'est significatif "
         f"({'aucun' if not ml_signif else ', '.join(ml_signif)} après correction de Holm). Les modèles économétriques "
         f"font légèrement moins bien que la marche aléatoire (ARIMA : {fr(fm['ARIMA']['ratio_rw'], 3)}).",
         f"- **Pas de stabilité.** Aucun modèle ne bat la marche aléatoire dans les quatre sous-périodes"
         + (f" (sauf {', '.join(stable)})." if stable else ".") + " L'avantage, quand il existe, change de signe d'une "
         "période à l'autre : c'est la signature du bruit, pas d'un signal exploitable.",
         f"- **Ce qui ressemblait à une structure venait de 2020.** L'autocorrélation trouvée sur le train (qui a "
         "fait retenir l'ARIMA(3,0,2)) disparaît quand on retire le krach Covid (`reports/d03_robustesse_covid.csv`).",
         f"- **Seul indice favorable : la direction de {best['libelle']}** ({pct(best['da_pct'])} de bons sens, test de "
         f"Pesaran-Timmermann p brute = {_p(best['pt_p'])}). Il ne résiste pas à la correction de Holm "
         f"(p = {_p(best['pt_holm'])}) et n'existait pas en validation : c'est une hypothèse, pas un résultat.",
         f"- **Parcimonie.** ARIMA : {pv['parametres']['ARIMA']} paramètres ; ML/DL : de "
         f"{fr(min(pv['parametres'][m] for m in ml), 0)} à {fr(max(pv['parametres'][m] for m in ml), 0)} ; marche aléatoire : "
         "aucun. Pour un résultat équivalent, la complexité n'est pas justifiée.", "",
         "## 4. Risque (D04)", "",
         "La volatilité de XLV arrive en grappes (effet ARCH significatif sur le train). Le GARCH(1,1) la prévoit à partir "
         "du dernier choc et de la variance de la veille ; la VaR est la perte qu'on ne dépasse qu'un jour sur 100 (99 %).", "",
         _md([[m, r["exceptions"], fr(r["attendues"], 1), _p(r["kupiec_p"]), r["zone"]] for m, r in var99.items()],
             ["Modèle (VaR 99 %, test)", "Dépassements", "Attendus", "Kupiec p", "Zone Bâle"]), "",
         f"- Modèle retenu sur la validation : **{d04['modele_retenu']}** (loi de Student : queues plus épaisses que la "
         f"normale). {len(green99)} modèles sur {len(var99)} restent en zone verte à 99 % ; la simulation historique, "
         "trop lente à réagir, passe en zone jaune.",
         "- Pour la prévision de la volatilité, le gain des GARCH sur EWMA ou une volatilité constante est faible et non "
         "significatif sur le test : la structure est réelle, mais son avantage hors échantillon est modeste.",
         f"- Usage dans la stratégie : on investit au plus la fraction du capital telle que la VaR 99 % de la position "
         f"reste ≤ {fr(d04['budget_var99_pct_capital'], 0)} % du capital. La position baisse quand le risque prévu monte.", "",
         "## 5. Stratégie et backtest (D06)", "",
         f"Capital fictif {fr(d06['capital_usd'], 0)} USD, positions longues ou liquidités, ni levier ni vente à découvert. "
         f"Règle commune : à plat, acheter si r̂ > θ ; investi, tout vendre si r̂ < −θ ; taille donnée par la VaR. "
         f"Coûts {fr(d06['frais_par_cote_pct'], 2)} % par côté (frais + glissement), liquidités rémunérées "
         f"{fr(d06['taux_sans_risque_pct'], 0)} %/an. Stratégie principale choisie sur la validation : "
         f"**{d06['principale']}**, θ = {fr(d06['theta_pct'], 2)} %.", "",
         _md([[("**" + s["strategie"] + "**") if s["strategie"] == d06["principale"] else s["strategie"],
               pct(s["rendement_pct"], sign=True), "—" if s["sharpe"] is None else fr(s["sharpe"]),
               "—" if s["sharpe_couts_doubles"] is None else fr(s["sharpe_couts_doubles"]),
               pct(s["drawdown_pct"]), s["transactions"], fr(s["couts_usd"], 0), _p(s["p_holm"]),
               "—" if s["sous_periodes_battues"] is None else f"{s['sous_periodes_battues']}/4"]
              for s in d06["strategies"]],
             ["Stratégie", "Rendement net", "Sharpe", "Sharpe, coûts ×2", "Drawdown max", "Transactions",
              "Coûts (USD)", "p (Holm) vs B&H", "T1–T4 > B&H"]), "",
         f"- **Aucune stratégie de modèle ne bat le buy-and-hold de façon significative** "
         f"({'aucune' if not d06['significatives_holm'] else ', '.join(d06['significatives_holm'])} après correction de Holm). "
         f"{len(beats_bh)} sur {d06['n_strategies_modeles']} ont un Sharpe supérieur ({', '.join(beats_bh)}), sans que l'écart se distingue du hasard.",
         f"- **La stratégie principale protège mais rapporte moins** : {pct(principal['rendement_pct'], sign=True)}, "
         f"drawdown {pct(principal['drawdown_pct'])}, exposition moyenne {pct(principal['exposition_pct'], 0)}. "
         f"Elle bat le buy-and-hold dans {principal['sous_periodes_battues']} sous-période(s) sur 4.",
         f"- **Les coûts tuent les modèles trop actifs** : ARIMA + risque fait {st['ARIMA + risque']['transactions']} "
         f"transactions et paie {fr(st['ARIMA + risque']['couts_usd'], 0)} USD de coûts, pour "
         f"{pct(st['ARIMA + risque']['rendement_pct'], sign=True)}.",
         f"- **« Risque seul » est la meilleure idée simple** : Sharpe {fr(ro['sharpe'])}, drawdown {pct(ro['drawdown_pct'])}, "
         "sans prévoir le rendement.", "",
         "## 6. Application (D07)", "",
         "L'application Streamlit (`streamlit run app.py`) s'ouvre sur une page de synthèse (la question, les chiffres "
         "clés de D02 à D09 et l'état du paper trading), puis réunit les livrables dans six espaces : Market Data, Model "
         "Laboratory, Risk Management, Trading Strategy, Backtesting et Paper Trading, chacun à sa propre adresse. Elle "
         "fonctionne hors ligne en mode DEMO sur le snapshot figé, affiche la provenance de chaque résultat (snapshot, "
         "SHA-256) et ne modifie jamais les résultats officiels : l'entraînement en direct (ARIMA, SARIMAX, Ridge) et les "
         "backtests exploratoires restent en mémoire. L'espace Paper Trading compare, séance par séance, le portefeuille "
         "fictif au buy-and-hold XLV, et la routine du soir s'y lance d'un clic. Les tableaux affichent unités et "
         "explications des indicateurs. Le scénario de démonstration est dans `docs/livrables/D10_soutenance.md`.", "",
         "## 7. Paper trading (D08)", "",
         f"La stratégie principale a été gelée le {d08['gel']} (empreintes SHA-256 de la règle et des sélections). Les "
         f"séances officielles commencent le {d08['premiere_seance']} ; chaque soir, le moteur exécute l'ordre décidé la "
         "veille au prix d'ouverture brut, verse les dividendes, valorise à la clôture puis décide l'ordre suivant. Le "
         "journal est en ajout seul.", ""]
    if d08["seances"]:
        L += [f"- **{d08['seances']} séance(s) officielle(s)** journalisée(s), jusqu'au {d08['derniere_seance']} : "
              f"{d08['ordres']} ordre(s) exécuté(s), valeur du portefeuille {fr(d08['valeur_usd'], 0)} USD."]
    else:
        L += ["- **Aucune séance officielle journalisée à ce jour.**"]
    L += [f"- {'Objectif atteint' if paper_done else 'Objectif non encore atteint'} : au moins {d08['minimum']} séances "
          f"({d08['seances']}/{d08['minimum']})."
          + ("" if paper_done else " Lancer chaque soir `python -m src.data collect` puis `python -m src.paper`, puis "
             "relancer `python -m src.final_report`."),
          f"- Prochain ordre (séance du {d08['prochain_ordre']['seance']}) : poids cible "
          f"{pct(100 * d08['prochain_ordre']['poids_cible'], 0)} — {d08['prochain_ordre']['raison']}.",
          f"- Rejeu, non compté, des {d08['rejeu']['seances']} séances du {d08['rejeu']['debut']} au {d08['rejeu']['fin']} "
          f"(après le test, avant le gel) : {d08['rejeu']['achats']} ordre(s), portefeuille "
          f"{pct(d08['rejeu']['rendement_pct'], 2, sign=True)} contre {pct(d08['rejeu']['buy_and_hold_pct'], 2, sign=True)} "
          "pour le buy-and-hold. La règle reste à plat tant que la prévision ne dépasse pas θ.", "",
          "## 8. Tests et reproductibilité (D09)", "",
          f"- Environnement figé (`requirements-lock.txt`, Python {d09['environnement']['python']}) ; graines fixées pour "
          "les forêts, le boosting, le réseau de neurones et le bootstrap.",
          f"- `python -m pytest` : suite de tests automatiques (données, absence de fuite d'information, modèles, "
          "moteur d'ordres, application, paper trading, reproductibilité).",
          f"- `python -m src.reproducibility` relance toute la chaîne D02 → D08 dans une copie du projet : "
          f"{d09['fichiers_compares']} fichiers comparés, {d09['identiques']} identiques octet pour octet, "
          f"{d09['equivalents']} équivalents (temps de calcul, horodatages), {d09['ecarts']} écart. "
          f"Contrôles d'intégrité : {d09['controles'] - d09['echecs']}/{d09['controles']} OK.",
          "- D09 a corrigé deux défauts : D02/D03 lisaient le snapshot le plus récent au lieu du snapshot figé, et une "
          "relance « regelait » les sélections (date de gel modifiée).", "",
          "## 9. Limites", "",
          f"- Un seul actif, une seule fréquence, un horizon d'une séance ; {pv['n_test']} séances de test : seuls des "
          "écarts assez grands sont détectables. L'absence de significativité n'est pas la preuve qu'aucun signal "
          "n'existe, seulement qu'on n'en détecte pas ici.",
          "- Grilles d'hyperparamètres volontairement petites ; LSTM et TCN (facultatifs) non explorés.",
          "- Coûts fixes en pourcentage, sans impact de marché ; actions fractionnaires ; taux sans risque constant (hypothèse).",
          "- Données Yahoo Finance (API non officielle) : historique révisable, d'où les snapshots datés et leur empreinte.",
          "- Paper trading court par construction : quelques séances ne permettent aucune conclusion statistique ; il "
          "prouve que la chaîne fonctionne en conditions réelles, pas que la stratégie est rentable.", "",
          "## 10. Conclusion", "",
          "Sur XLV, le rendement quotidien se comporte presque comme un bruit à moyenne constante : ni l'économétrie ni "
          "l'apprentissage automatique ne le prévoient mieux que « demain ressemblera en moyenne à hier », et l'avantage "
          "apparent d'un modèle change de signe d'une sous-période à l'autre. Le risque, lui, est prévisible : un "
          f"{d04['modele_retenu']} fournit une VaR fiable, et l'utiliser pour dimensionner la position améliore le "
          "couple rendement/risque sans aucune prévision du rendement. La réponse à la question B05 est donc : "
          "**pas pour prévoir le rendement, oui pour gérer le risque.**", "",
          "Pistes : tester la règle « risque seul » sur d'autres ETF sectoriels, allonger le paper trading, et confirmer ou "
          "infirmer l'indice directionnel de Ridge sur des séances nouvelles plutôt que par une recherche supplémentaire "
          "sur le même échantillon.", "",
          "## Annexe — reproduire ce rapport", "",
          "```bash",
          "pip install -r requirements-lock.txt",
          "python -m pytest",
          "python -m src.reproducibility",
          "python -m src.final_report",
          "```", "",
          f"_Généré le {k['genere_utc'][:10]} à partir du commit `{(d09['environnement'].get('commit') or '?')[:10]}` "
          "(vérification D09)._", ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return path


def run(verbose: bool = True) -> dict:
    k = collect()
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "d10_chiffres_cles.json").write_text(json.dumps(k, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    fig = synthesis_figure(k, FIGURES / "d10_synthese.png")
    rep = write_report(k, fig, REPORTS / "d10_rapport_final.md")
    if verbose:
        print(f"Rapport  : {rep.relative_to(ROOT)}\nChiffres : reports/d10_chiffres_cles.json\nFigure   : {fig.relative_to(ROOT)}")
        print(f"Paper trading : {k['d08']['seances']}/{k['d08']['minimum']} séances officielles")
    return k


def main(argv: Optional[list[str]] = None) -> int:
    run()
    return 0


if __name__ == "__main__":
    sys.exit(main())
