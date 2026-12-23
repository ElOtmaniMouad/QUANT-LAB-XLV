"""Les six espaces de l'application D07 (rendu Streamlit)."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from src.app import charts as C
from src.app import loaders as L

MODEL_LABELS = {"zero": "Marche aléatoire (r̂ = 0)", "hist_mean": "Moyenne historique", "ma60": "Moyenne mobile 60 j",
                "ARIMA": "ARIMA(3,0,2)", "SARIMAX": "SARIMAX + SPY(t-1)", "Ridge": "Ridge",
                "RandomForest": "Forêt aléatoire", "GradientBoosting": "Gradient boosting", "MLP": "MLP (PyTorch)"}
RISK_MODELS = {"garch_t": "GARCH(1,1)-t (retenu)", "garch_n": "GARCH(1,1)-N", "gjr_t": "GJR-GARCH(1,1)-t",
               "ewma": "EWMA (λ = 0,94)", "const": "Normale constante", "hs": "Simulation historique 250 j"}
STRAT_MODELS = ["hist_mean", "ARIMA", "SARIMAX", "Ridge", "RandomForest", "GradientBoosting", "MLP"]
REF_LABELS = {"buy_and_hold": "Buy-and-hold (référence)", "risk_only": "Risque seul (référence)", "cash": "Liquidités (référence)"}


# --------------------------------------------------------------------------- #
# Lectures mises en cache
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner="Chargement du snapshot et vérification SHA-256…")
def market(path: str) -> pd.DataFrame:
    return L.load_snapshot(path, verify=True)


@st.cache_data
def csv(name: str, index: str | None = None, dates: bool = False) -> pd.DataFrame:
    df = L.report_csv(name, parse_dates=[index] if dates and index else None)
    return df.set_index(index) if index else df


@st.cache_data
def preds() -> pd.DataFrame:
    return L.predictions()


@st.cache_data
def risk() -> pd.DataFrame:
    return L.risk_forecasts()


@st.cache_data(show_spinner="Estimation…")
def live_model(path: str, kind: str, params: tuple) -> tuple[pd.DataFrame, str]:
    """Entraînement en direct mis en cache : relancer avec les mêmes réglages est instantané."""
    df = market(path)
    out = L.live_arima(df, *params) if kind == "ARIMA / SARIMAX" else L.live_ridge(df, *params)
    return out, out.attrs["label"]


@st.cache_data(show_spinner="Calcul des signaux…")
def signals(path: str, model: str, theta: float, use_risk: bool, split: str) -> pd.DataFrame:
    return L.signals(market(path), model, theta, use_risk, split)


@st.cache_data(show_spinner="Backtest de la variante…")
def explore(path: str, model: str, theta: float, use_risk: bool, split: str, cost_mult: float, band: float) -> dict:
    return L.explore_backtest(market(path), model, theta, use_risk, split, cost_mult, band)


@st.cache_data(show_spinner=False)
def paper_curves(journal: pd.DataFrame, capital: float) -> pd.DataFrame:
    return L.paper_curves(journal, capital)


def _min_paper_sessions() -> int:
    return int(L.read_yaml("paper.yaml").get("min_sessions", 5))


# --------------------------------------------------------------------------- #
# Tableaux lisibles : libellé, format et info-bulle par nom de colonne (les exports CSV gardent les noms bruts)
# --------------------------------------------------------------------------- #
PCT2, PCT3, PCT4, FRAC = "%.2f %%", "%.3f %%", "%.4f %%", "frac"   # FRAC : fraction 0–1, multipliée par 100 à l'affichage
COLUMNS: dict[str, tuple] = {
    # Identifiants et textes
    "modele": ("Modèle",), "strategie": ("Stratégie",), "candidat": ("Candidat",), "famille": ("Famille",),
    "controle": ("Contrôle",), "ticker": ("Instrument",), "statut": ("Statut",), "detail": ("Détail",),
    "date": ("Date",), "date_seance": ("Séance",), "decide_le": ("Décidé le",), "sens": ("Sens",),
    "decision": ("Décision",), "signal": ("Signal",), "ordre": ("Ordre",), "raison": ("Motif",), "motif": ("Motif",),
    "snapshot": ("Snapshot",), "zone_Bale": ("Zone de Bâle", None, "Feux du comité de Bâle à 99 % : vert = modèle acceptable."),
    "retenu": ("Retenu",), "admissible": ("Admissible",), "bord_de_grille": ("Bord de grille", None,
                                                                         "Hyperparamètre retenu au bord de la grille testée."),
    # Prévision (D03 · D05)
    "n": ("N", "%d"), "RMSE_%": ("RMSE", PCT4, "Racine de l'erreur quadratique moyenne, en points de rendement."),
    "MAE_%": ("MAE", PCT4, "Erreur absolue moyenne, en points de rendement."),
    "DA": ("Sens prévu", FRAC, "Part des séances où le signe du rendement est bien prévu (50 % = hasard)."),
    "ratio_RMSE_zero": ("Ratio vs marche aléatoire", "%.4f", "RMSE du modèle / RMSE de r̂ = 0 ; < 1 signifie mieux."),
    "DM_p": ("p Diebold-Mariano", "%.3f", "H0 : même précision que la marche aléatoire."),
    "p_Holm": ("p Holm", "%.3f", "p-value corrigée des comparaisons multiples (méthode de Holm)."),
    "RMSE_val_%": ("RMSE validation", PCT4), "secondes": ("Temps (s)", "%.2f"), "secondes_test": ("Temps sur le test (s)", "%.2f"),
    "refits": ("Ré-estimations", "%d"), "ms_par_refit": ("ms par ré-estimation", "%.1f"), "parametres": ("Paramètres", "%d"),
    **{f"T{i}": (f"T{i}", "%.4f", f"Ratio vs marche aléatoire : {lib}.") for i, lib in
       enumerate(["1er semestre 2025", "2e semestre 2025", "1er semestre 2026", "juillet à octobre 2026"], start=1)},
    "test_complet": ("Test complet", "%.4f", "Ratio vs marche aléatoire sur les 459 séances de test."),
    "periodes_gagnees": ("Périodes gagnées", None, "Sous-périodes où le ratio est inférieur à 1."),
    # Risque (D04)
    "niveau": ("Niveau", FRAC), "exceptions": ("Dépassements", "%d"), "attendues": ("Attendus", "%.1f"),
    "taux_%": ("Taux de dépassement", PCT2), "Kupiec_p": ("p Kupiec", "%.3f", "H0 : le nombre de dépassements est celui attendu."),
    "independance_p": ("p indépendance", "%.3f", "H0 : un dépassement n'en annonce pas un autre le lendemain."),
    "couverture_cond_p": ("p couverture conditionnelle", "%.3f", "Kupiec et indépendance testés ensemble."),
    "exceptions_consecutives": ("Dépassements consécutifs", "%d"), "VaR_moy_%": ("VaR moyenne", PCT2),
    "tick_loss": ("Perte quantile", "%.4f", "Score de la VaR : plus bas = mieux."),
    "omega": ("ω", "%.4f", "Variance de base."), "alpha": ("α", "%.4f", "Réaction au choc de la veille."),
    "gamma": ("γ", "%.4f", "Supplément de réaction aux chocs négatifs (GJR)."), "beta": ("β", "%.4f", "Mémoire de la volatilité."),
    "nu": ("ν", "%.2f", "Degrés de liberté de la loi de Student : petit = queues épaisses."),
    "persistance": ("Persistance", "%.3f", "Proche de 1 : un choc de volatilité dure longtemps."),
    "demi_vie_seances": ("Demi-vie (séances)", "%.1f", "Séances pour qu'un choc de volatilité soit à moitié résorbé."),
    "vol_incond_annuelle_%": ("Volatilité de long terme (an)", "%.1f %%"), "AIC": ("AIC", "%.1f", "Critère d'information : plus bas = mieux."),
    # Stratégie et backtest (D06)
    "seances": ("Séances", "%d"), "valeur_finale_usd": ("Valeur finale (USD)", "%.0f"),
    "rendement_total_%": ("Rendement total", PCT2), "rendement_annuel_%": ("Rendement annuel", PCT2),
    "volatilite_annuelle_%": ("Volatilité annuelle", PCT2),
    "sharpe": ("Sharpe", "%.2f", "Rendement annuel au-delà du taux sans risque (4 %), divisé par la volatilité annuelle."),
    "drawdown_max_%": ("Drawdown max", PCT2, "Pire baisse depuis un sommet de la courbe de capital."),
    "transactions": ("Transactions", "%d"), "couts_usd": ("Frais + glissement (USD)", "%.0f"),
    "turnover_annuel": ("Rotation annuelle", "%.2f", "Montant échangé par an, en multiple de la valeur du portefeuille."),
    "exposition_moyenne_%": ("Exposition moyenne", "%.1f %%"), "pire_seance_%": ("Pire séance", PCT2),
    "VaR95_%": ("VaR 95 % réalisée", PCT2), "ES95_%": ("ES 95 % réalisée", PCT2),
    "ecart_annuel_%": ("Écart annuel vs buy-and-hold", PCT2), "ecart_sharpe": ("Écart de Sharpe", "%.2f"),
    "p_bootstrap": ("p bootstrap", "%.3f", "Bootstrap par blocs : probabilité d'obtenir un tel écart par hasard."),
    # Journaux et signaux
    "prix_ouverture": ("Prix d'ouverture (USD)", "%.2f"), "prix": ("Prix (USD)", "%.2f"), "quantite": ("Quantité (parts)", "%.2f"),
    "quantite_cible": ("Quantité cible (parts)", "%.2f"), "montant_usd": ("Montant (USD)", "%.0f"),
    "frais_usd": ("Frais (USD)", "%.2f"), "glissement_usd": ("Glissement (USD)", "%.2f"), "dividendes_usd": ("Dividendes (USD)", "%.2f"),
    "liquidites_usd": ("Liquidités (USD)", "%.2f"), "parts": ("Parts", "%.2f"), "valeur_usd": ("Valeur (USD)", "%.2f"),
    "valeur_buy_and_hold_usd": ("Buy-and-hold (USD)", "%.2f"),
    "poids_avant": ("Poids avant", FRAC), "poids_apres": ("Poids après", FRAC), "poids_cible": ("Poids cible", FRAC),
    "exposition_max": ("Exposition max", FRAC, "Part du capital telle que la VaR99 de la position reste ≤ 2 % du capital."),
    "r_prevu": ("r̂ prévu", FRAC, "Rendement prévu pour la séance, connu à la clôture de la veille."),
    "r_prevu_%": ("r̂ prévu", PCT3, "Rendement prévu pour la séance, connu à la clôture de la veille."),
    "sigma_prevue_%": ("σ prévue", PCT2, "Volatilité prévue par le GARCH-t pour la séance."),
    # Marché
    "open": ("Ouverture (USD)", "%.2f"), "close": ("Clôture (USD)", "%.2f"),
    "adj_close": ("Clôture ajustée (USD)", "%.2f", "Clôture corrigée des dividendes et divisions."),
    "volume": ("Volume (parts)", "localized"), "rendement_%": ("Rendement log", PCT3),
}


MIEUX, MOINS_BIEN = "background-color: #cfe6ea; color: #1b2a33", "background-color: #fbe0cc; color: #1b2a33"
HELP_SHARPE, HELP_DD = COLUMNS["sharpe"][2], COLUMNS["drawdown_max_%"][2]


def _column(name: str):
    spec = COLUMNS[name]
    label, fmt, helptext = (spec + (None, None))[:3]
    if fmt is None:
        return st.column_config.Column(label, help=helptext)
    # Le format « percent » de Streamlit suit la langue du navigateur (virgule) : on reste en printf partout.
    return st.column_config.NumberColumn(label, format="%.2f %%" if fmt == FRAC else fmt, help=helptext)


def _table(df: pd.DataFrame, style=None, **kw) -> None:
    """``st.dataframe`` avec libellés français, unités et info-bulles ; les colonnes inconnues restent telles quelles.

    ``style`` : fonction qui reçoit un ``Styler`` et le renvoie avec ses couleurs.
    """
    cfg = {c: _column(c) for c in df.columns if c in COLUMNS}
    frac = [c for c in df.columns if c in COLUMNS and COLUMNS[c][1:2] == (FRAC,)]
    if frac:
        df = df.assign(**{c: 100 * pd.to_numeric(df[c], errors="coerce") for c in frac})
    if df.index.name in COLUMNS:
        cfg["_index"] = st.column_config.Column(COLUMNS[df.index.name][0])
    st.dataframe(style(df.style) if style else df, column_config=cfg, width="stretch", **kw)


def _download(df: pd.DataFrame, name: str, label: str = "Exporter en CSV") -> None:
    st.download_button(label, df.to_csv(index=True).encode("utf-8"), file_name=name, mime="text/csv")


def _pct(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f} %"


def _usd(x: float) -> str:
    return f"{x:,.0f} USD".replace(",", " ")


# --------------------------------------------------------------------------- #
# Synthèse (page d'accueil)
# --------------------------------------------------------------------------- #
def synthese(info: L.SnapshotInfo) -> None:
    st.header("Synthèse du projet")
    k = L.report_json("d10_chiffres_cles.json")
    st.markdown(f"**Question de recherche** : {k['question']}")
    st.caption(f"Chiffres clés gelés (D10, générés le {k['genere_utc']}) ; le paper trading est lu en direct dans le journal D08. "
               "Chaque bloc renvoie vers l'espace qui le détaille.")

    d02, prev, d04, d06 = k["d02"], k["prevision"], k["d04"], k["d06"]
    models = pd.DataFrame(prev["modeles"]).set_index("modele")
    cand = models.drop(index="zero")
    best = cand["ratio_rw"].idxmin()
    n_sig = int((cand["p_holm"] < 0.05).sum())
    strat = {r["strategie"]: r for r in d06["strategies"]}
    main, bh = strat[d06["principale"]], strat["Buy-and-hold"]
    var99 = next(v for v in d04["var"] if v["modele"] == d04["modele_retenu"] and v["niveau"] == 0.99)

    if n_sig == 0:                                              # la réponse n'est affichée que si les résultats la soutiennent
        st.info("**Réponse** : non pour prévoir le rendement ; une aide modeste pour gérer le risque.")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("Données (D02)")
        m = st.columns(3)
        _kpi(m[0], "Séances", f"{d02['seances_par_ticker']}", f"par instrument, {d02['premiere'][:4]} → {d02['derniere'][:4]}")
        _kpi(m[1], "Contrôles qualité OK", f"{d02['controles_ok']}/{d02['controles']}",
             f"{d02['controles_echec']} échec, {d02['controles_info']} pour information")
        _kpi(m[2], "Empreinte SHA-256", "✅" if info.verified else "❌", f"`{info.name}`")
        st.page_link("views/01_market_data.py", label="Voir les données", icon=":material/arrow_forward:")
    with c2, st.container(border=True):
        st.subheader("Prévision (D03 · D05)")
        m = st.columns(3)
        _kpi(m[0], "Meilleur ratio RMSE", f"{models.loc[best, 'ratio_rw']:.4f}", f"{models.loc[best, 'libelle']} ; 1 = marche aléatoire",
             "RMSE du modèle / RMSE de r̂ = 0 sur le test ; < 1 signifie mieux.")
        da = cand["da_pct"].idxmax()
        _kpi(m[1], "Meilleur sens prévu", f"{cand.loc[da, 'da_pct']:.1f} %", f"{cand.loc[da, 'libelle']} ; 50 % = hasard",
             "Part des séances du test où le signe du rendement est bien prévu.")
        _kpi(m[2], "Modèles significatifs", f"{n_sig}/{len(cand)}", "Diebold-Mariano, Holm 5 %")
        st.page_link("views/02_model_lab.py", label="Comparer les modèles", icon=":material/arrow_forward:")

    c1, c2 = st.columns(2)
    with c1, st.container(border=True):
        st.subheader("Risque (D04)")
        m = st.columns(3)
        _kpi(m[0], "Modèle retenu", d04["modele_retenu"].replace("(1,1)", ""), "volatilité conditionnelle")
        _kpi(m[1], "Dépassements", f"{var99['exceptions']}",
             f"VaR99 : {var99['attendues']:.1f} attendus, zone {var99['zone']}".replace(".", ","),
             f"Test de Kupiec : p = {var99['kupiec_p']:.2f}.")
        _kpi(m[2], "Budget de risque", f"{d04['budget_var99_pct_capital']:.0f} %", "VaR99 maximale du capital")
        st.page_link("views/03_risk.py", label="Voir le risque", icon=":material/arrow_forward:")
    with c2, st.container(border=True):
        st.subheader("Stratégie (D06)")
        st.caption(f"**{d06['principale']}**, θ = {d06['theta_pct']:.2f} % ; test net de frais, comparé au buy-and-hold.")
        m = st.columns(3)
        m[0].metric("Rendement net", _pct(main["rendement_pct"], 1), f"{main['rendement_pct'] - bh['rendement_pct']:+.1f} pts",
                    help="Rendement total sur le test, après frais et glissement. Écart en points face au buy-and-hold.")
        m[1].metric("Sharpe", f"{main['sharpe']:.2f}", f"{main['sharpe'] - bh['sharpe']:+.2f}", help=HELP_SHARPE)
        m[2].metric("Drawdown max", f"{main['drawdown_pct']:.1f} %", f"{main['drawdown_pct'] - bh['drawdown_pct']:+.1f} pts",
                    help=HELP_DD)
        st.caption(f"Significativement meilleures que le buy-and-hold après Holm : "
                   f"{len(d06['significatives_holm'])} stratégie(s) sur {d06['n_strategies_modeles']}.")
        st.page_link("views/05_backtesting.py", label="Voir le backtest", icon=":material/arrow_forward:")

    with st.container(border=True):
        st.subheader("Paper trading (D08) et reproductibilité (D09)")
        cfg, j, need, d09 = L.strategy_config(), L.paper_journal(), _min_paper_sessions(), k["d09"]
        m = st.columns(4)
        _kpi(m[0], "Séances documentées", f"{len(j)}/{need}", "argent fictif, après le gel")
        if len(j):
            v = j["valeur_usd"].iloc[-1]
            _kpi(m[1], "Portefeuille fictif", _usd(v),
                 f"{_pct(100 * (v / cfg['portfolio']['capital_usd'] - 1))} au {j['date_seance'].iloc[-1]}")
        _kpi(m[2], "Contrôles D09 OK", f"{d09['controles'] - d09['echecs']}/{d09['controles']}", "reproductibilité")
        _kpi(m[3], "Fichiers re-générés", f"{d09['identiques'] + d09['equivalents']}/{d09['fichiers_compares']}",
             f"{d09['identiques']} identiques, {d09['equivalents']} équivalents, {d09['ecarts']} écart")
        st.progress(min(len(j) / need, 1.0), text=f"Objectif paper trading : {len(j)} séance(s) sur {need}")
        st.page_link("views/06_paper_trading.py", label="Suivre le paper trading", icon=":material/arrow_forward:")


def _kpi(col, label: str, value: str, note: str, help: str | None = None) -> None:
    """Indicateur sans flèche : le détail neutre va dans une légende, pas dans le delta."""
    col.metric(label, value, help=help)
    col.caption(note)


# --------------------------------------------------------------------------- #
# 01 — Market Data
# --------------------------------------------------------------------------- #
def market_data(info: L.SnapshotInfo, demo: bool) -> None:
    st.header("01 — Market Data")
    st.caption("Données journalières Yahoo Finance gelées dans un snapshot daté ; l'empreinte SHA-256 est vérifiée à chaque chargement.")
    df = market(str(info.path))
    bounds = L.split_bounds()
    c1, c2 = st.columns([1, 2])
    with c1:
        tickers = st.multiselect("Instruments", ["XLV", "SPY"], default=["XLV"])
    dmin, dmax = df["date"].min().date(), df["date"].max().date()
    with c2:
        start, end = st.slider("Période", min_value=dmin, max_value=dmax, value=(dmin, dmax), format="YYYY-MM-DD")
    if not tickers:
        st.info("Choisissez au moins un instrument.")
        return
    views = {t: L.market_view(df, t, start, end) for t in tickers}
    main = tickers[0]
    x = views[main]
    k = st.columns(4)
    k[0].metric("Séances", f"{len(x)}")
    k[1].metric("Dernière clôture ajustée (USD)", f"{x['adj_close'].iloc[-1]:.2f}", x.index[-1].strftime("%Y-%m-%d"),
                delta_color="off")
    k[2].metric("Performance de la période", _pct(x["cumul_%"].iloc[-1], 1))
    k[3].metric("Volatilité annualisée", f"{x['rendement_%'].std() * 252 ** 0.5:.1f} %",
                help="Écart-type des rendements quotidiens × √252.")
    st.plotly_chart(C.price_volume(x, main, bounds))
    if len(views) > 1:
        st.plotly_chart(C.cumulative(views))
    _download(x, f"{main}_{start}_{end}.csv", "Exporter les données affichées")

    st.subheader("Provenance")
    m = info.manifest
    st.markdown(
        f"- **Fichier** : `data/snapshots/{info.name}` — SHA-256 `{m['sha256'][:16]}…` "
        f"{'✅ vérifié' if info.verified else '❌ ne correspond pas au manifeste'}\n"
        f"- **Source** : {m['source']} via {m['library']} ; acquis le {m['acquired_at_utc']}\n"
        f"- **Conventions** : {m['adjustment_convention']['adj_close']} ; heure de clôture : {m['timezone']}\n"
        f"- **Périodes gelées** : " + " · ".join(f"{k} {a.date()} → {b.date() if b else 'aujourd’hui'}" for k, (a, b) in bounds.items()))

    st.subheader("Qualité des données (D02)")
    q = csv("d02_quality_checks.csv")
    counts = q["statut"].value_counts()
    st.write(" · ".join(f"**{k}** : {v}" for k, v in counts.items()))
    _table(q, hide_index=True, height=260)
    fig = L.FIGURES / "d02_coherence.png"
    if fig.exists():
        with st.expander("Graphique de cohérence XLV / SPY (D02)"):
            st.image(str(fig))

    st.subheader("Mise à jour contrôlée")
    st.write(f"Snapshots disponibles : {', '.join(L.list_snapshots())}")
    if demo:
        st.info("Mode DEMO : aucune connexion réseau. Passez en mode « Snapshot le plus récent » dans la barre latérale pour télécharger.")
    else:
        ok = st.checkbox("Je comprends que cela télécharge de nouvelles données (réseau) et crée un NOUVEAU snapshot daté, "
                         "sans modifier les snapshots ni les résultats gelés.")
        if st.button("Télécharger un nouveau snapshot", disabled=not ok):
            with st.spinner("Téléchargement Yahoo Finance…"):
                try:
                    path = L.download_new_snapshot()
                    st.success(f"Nouveau snapshot écrit : {path.name}")
                    st.cache_data.clear()
                except Exception as exc:              # réseau indisponible, API modifiée…
                    st.error(f"Téléchargement impossible : {exc}. Le mode DEMO reste utilisable.")


# --------------------------------------------------------------------------- #
# 02 — Model Laboratory
# --------------------------------------------------------------------------- #
def _stability() -> None:
    """Variante B05 : ratio de chaque modèle dans les quatre sous-périodes du test (chiffres gelés de D10)."""
    st.subheader("Stabilité par sous-période (variante B05)")
    tab = L.stability()
    periods = [c for c in tab.columns if c != "periodes_gagnees"]
    _table(tab.rename(index=MODEL_LABELS),
           style=lambda s: s.map(lambda v: MIEUX if v < 1 else MOINS_BIEN, subset=periods))
    n = len(tab)
    always = int((tab[[c for c in periods if c != "test_complet"]] < 1).all(axis=1).sum())
    st.caption("Ratio RMSE / marche aléatoire. Bleu : mieux que la marche aléatoire (< 1) ; orange : moins bien.")
    st.markdown(f"**{always} modèle(s) sur {n}** battent la marche aléatoire dans les quatre sous-périodes.")


def model_lab(info: L.SnapshotInfo) -> None:
    st.header("02 — Model Laboratory")
    st.caption("Références simples, économétrie (D03), machine learning et deep learning (D05) : même cible (rendement log de la "
               "séance suivante), même instant d'information (clôture de la veille), mêmes fenêtres.")
    tab1, tab2 = st.tabs(["Comparaison des modèles gelés", "Entraîner un modèle en direct"])
    with tab1:
        split = st.radio("Échantillon", ["test", "validation"], horizontal=True,
                         format_func=lambda s: {"test": "Test 2025-2026", "validation": "Validation 2023-2024"}[s])
        met = L.model_metrics(split).rename(index=MODEL_LABELS)
        c1, c2 = st.columns([1.1, 1])
        with c1:
            st.plotly_chart(C.ratio_bars(met, f"Erreur relative à la marche aléatoire ({split})"))
        with c2:
            cols = [c for c in ["RMSE_%", "MAE_%", "DA", "ratio_RMSE_zero", "DM_p", "p_Holm"] if c in met]
            _table(met[cols])
            st.caption("DA = part des séances où le signe est bien prévu ; DM_p = test de Diebold-Mariano contre la marche "
                       "aléatoire ; p_Holm = p-value corrigée des comparaisons multiples.")
        if split == "test":
            _stability()
        p = preds()
        p = p[p["split"] == split]
        avail = [c for c in MODEL_LABELS if c in p.columns and c != "zero"]
        chosen = st.multiselect("Modèles à tracer", avail, default=["ARIMA", "Ridge"], format_func=MODEL_LABELS.get)
        if chosen:
            st.plotly_chart(C.forecast_vs_actual(p, chosen, "Prévisions datées (faites la veille) et rendements réalisés"))
            st.plotly_chart(C.cumulative_errors(p, chosen))
            res_model = st.selectbox("Résidus du modèle", chosen, format_func=MODEL_LABELS.get)
            st.plotly_chart(C.residuals(p, res_model))
        _download(p, f"predictions_{split}.csv", "Exporter les prévisions datées")
        with st.expander("Hyperparamètres évalués sur la validation (D05)"):
            _table(csv("d05_validation_grille.csv"), hide_index=True)
        with st.expander("Temps de calcul et nombre de paramètres (parcimonie)"):
            _table(csv("d05_parcimonie.csv"), hide_index=True)
    with tab2:
        st.write("Estimation sur le **train 2018-2022**, prévisions à une séance sur la **validation 2023-2024** avec des "
                 "paramètres fixes (aucune donnée de validation n'entre dans l'estimation). Rien n'est écrit dans `reports/`.")
        kind = st.radio("Famille", ["ARIMA / SARIMAX", "Ridge"], horizontal=True)
        if kind == "ARIMA / SARIMAX":
            c = st.columns(3)
            params = (int(c[0].number_input("p (AR)", 0, 3, 3)), int(c[1].number_input("q (MA)", 0, 3, 2)),
                      bool(c[2].checkbox("Ajouter r^SPY(t-1) (SARIMAX)")))
        else:
            params = (float(st.select_slider("alpha (régularisation)", [0.1, 1, 10, 100, 1000, 10000], value=1000)),)
        request = (str(info.path), kind, params)
        if st.button("Entraîner et évaluer", type="primary"):
            st.session_state["live_request"] = request
        # Le dernier entraînement reste affiché quand on touche aux autres réglages de la page.
        last = st.session_state.get("live_request")
        if last is not None:
            if last != request:
                st.info("Les réglages ont changé : le résultat ci-dessous correspond au dernier entraînement. "
                        "Cliquez sur « Entraîner et évaluer » pour le mettre à jour.")
            out, label = live_model(*last)
            s = L.score(out)
            k = st.columns(4)
            k[0].metric("Modèle", label)
            k[1].metric("RMSE validation", f"{s['RMSE_%']:.4f} %", help=COLUMNS["RMSE_%"][2])
            k[2].metric("Ratio vs marche aléatoire", f"{s['ratio']:.4f}", delta=f"{100 * (s['ratio'] - 1):+.2f} %",
                        delta_color="inverse", help=COLUMNS["ratio_RMSE_zero"][2])
            k[3].metric("Bon sens", f"{s['bon_sens_%']:.1f} %", help=COLUMNS["DA"][2])
            st.plotly_chart(C.forecast_vs_actual(out, ["prevision"], f"{label} : prévisions sur la validation"))
            st.plotly_chart(C.residuals(out, "prevision"), key="live_residuals")
            if info.name != L.reference_snapshot():
                st.warning(f"Entraînement fait sur {info.name}, pas sur le snapshot gelé {L.reference_snapshot()}.")


# --------------------------------------------------------------------------- #
# 03 — Risk Management
# --------------------------------------------------------------------------- #
def risk_management() -> None:
    st.header("03 — Risk Management")
    st.caption("Volatilité conditionnelle, VaR et Expected Shortfall prévues la veille (D04), position longue ; perte = −rendement.")
    r = risk()
    split = st.radio("Échantillon", ["test", "validation"], horizontal=True, key="risk_split")
    rs = r[r["split"] == split]
    sel = st.multiselect("Modèles de volatilité", list(RISK_MODELS), default=["garch_t", "ewma", "const"],
                         format_func=RISK_MODELS.get)
    if sel:
        st.plotly_chart(C.volatility(rs, {f"{m}_sigma": RISK_MODELS[m] for m in sel}))
    c1, c2 = st.columns(2)
    m = c1.selectbox("Modèle pour la VaR", list(RISK_MODELS), format_func=RISK_MODELS.get)
    lvl = c2.radio("Niveau", ["95", "99"], index=1, horizontal=True)
    st.plotly_chart(C.var_backtest(rs, m, lvl, RISK_MODELS[m]))
    if split == "test":
        st.subheader(f"Backtests de la VaR {lvl} % sur le test")
        bt = csv("d04_test_var.csv")
        bt = bt[(bt["niveau"] * 100).round() == int(lvl)].reset_index(drop=True)
        kept = L.report_json("d10_chiffres_cles.json")["d04"]["modele_retenu"]
        _table(bt, hide_index=True,
               style=lambda s: s.apply(lambda row: [MIEUX if row["modele"] == kept else ""] * len(row), axis=1))
        st.caption(f"Ligne bleue : modèle retenu sur la validation ({kept}). Le niveau se choisit au-dessus du graphique.")
        st.caption("Kupiec : nombre de dépassements ; indépendance : dépassements non groupés ; zones de Bâle à 99 %.")
    st.subheader("Paramètres estimés sur le train")
    _table(csv("d04_garch_train.csv")[["modele", "omega", "alpha", "gamma", "beta", "nu", "persistance",
                                       "demi_vie_seances", "vol_incond_annuelle_%", "AIC", "admissible"]], hide_index=True)
    st.subheader("Contraintes de position et exposition")
    st.plotly_chart(C.exposure(rs, "retenu_exposition_max"))
    st.markdown("**Calculateur** : perte potentielle d'une position à une date donnée (modèle retenu GARCH(1,1)-t).")
    c = st.columns(3)
    chosen = c[0].date_input("Séance", value=rs.index[-1].date(), min_value=rs.index[0].date(),
                             max_value=rs.index[-1].date(), format="YYYY-MM-DD", key=f"risk_day_{split}")
    day = rs.index[rs.index <= pd.Timestamp(chosen)][-1]          # jour férié ou week-end : séance précédente
    if day.date() != chosen:
        c[0].caption(f"Pas de séance ce jour-là : séance du {day.strftime('%Y-%m-%d')} utilisée.")
    pos = c[1].number_input("Position (USD)", 0, 1_000_000, 100_000, step=10_000)
    row = rs.loc[day]
    var99, es99 = L.var_in_usd(row["garch_t_VaR99"], pos), L.var_in_usd(row["garch_t_ES99"], pos)
    c[2].metric("VaR 99 % / ES 99 %", f"{_usd(var99)} / {_usd(es99)}",
                help="VaR 99 % : perte qui ne devrait être dépassée qu'une séance sur cent. "
                     "ES 99 % : perte moyenne lors de ces 1 % de pires séances.")
    st.write(f"σ prévue : {row['garch_t_sigma']:.2f} % ; exposition max autorisée : {100 * row['retenu_exposition_max']:.0f} % "
             f"du capital (VaR99 de la position ≤ 2 %).")


# --------------------------------------------------------------------------- #
# 04 — Trading Strategy
# --------------------------------------------------------------------------- #
def trading_strategy(info: L.SnapshotInfo) -> None:
    st.header("04 — Trading Strategy")
    cfg, sel = L.strategy_config(), L.frozen_selection()
    st.markdown(
        "**Règle écrite (D06), identique pour tous les modèles :**\n"
        "1. Décision après la clôture t sur les seules informations connues à t ; exécution à l'ouverture de t+1.\n"
        "2. À plat : **acheter** si le rendement prévu r̂ dépasse le seuil θ.\n"
        "3. Investi : **tout vendre** si r̂ < −θ ; sinon rester investi.\n"
        "4. **Taille** : exposition max de D04 (VaR99 de la position ≤ 2 % du capital), entre 0 et 100 %.\n"
        f"5. Rester en **liquidités** est toujours permis (rémunérées {100 * cfg['risk_free_annual']:.0f} %/an, hypothèse). "
        f"Coûts : {100 * (cfg['costs']['fee_per_side'] + cfg['costs']['slippage_per_side']):.2f} % par côté.")
    st.info(f"Stratégie gelée sur la validation : **{sel['principal']['strategy']}**, θ = {100 * sel['principal']['theta']:.2f} % "
            f"(gelée le {sel['frozen_at_utc']}).")
    c = st.columns(4)
    options = STRAT_MODELS + list(REF_LABELS)
    model = c[0].selectbox("Modèle de prévision", options, index=options.index(sel["principal"]["model"]),
                           format_func=lambda m: REF_LABELS.get(m, MODEL_LABELS.get(m, m)))
    default_theta = 100 * sel["theta"].get(model, 0.0)
    theta = c[1].number_input("Seuil θ (%)", 0.0, 1.0, float(default_theta), step=0.01, format="%.2f",
                              disabled=model in REF_LABELS) / 100
    use_risk = c[2].checkbox("Filtre de risque (taille VaR99)", True, disabled=model in REF_LABELS)
    split = c[3].radio("Échantillon", ["test", "validation"], horizontal=True, key="strat_split")
    if model not in REF_LABELS and abs(theta - sel["theta"].get(model, -1)) > 1e-12:
        st.warning("Seuil différent du seuil gelé : ces signaux sont une exploration, pas la stratégie officielle.")
    sig = signals(str(info.path), model, theta, use_risk, split)
    last = sig.iloc[-1]
    st.subheader(f"Dernier signal daté : exécution à l'ouverture du {sig.index[-1].strftime('%Y-%m-%d')}")
    k = st.columns(4)
    k[0].metric("Décision", last["decision"])
    k[1].metric("Poids cible", f"{100 * last['target']:.1f} %", help="Part du capital investie dans XLV à l'ouverture.")
    k[2].metric("Quantité cible (parts)", f"{last['quantite_cible']:.2f}")
    k[3].metric("r̂ prévu", "—" if pd.isna(last["signal"]) else f"{100 * last['signal']:+.3f} %", help=COLUMNS["r_prevu"][2])
    st.write(f"**Motif** : {last['reason']}")
    st.plotly_chart(C.signal_chart(sig, theta))
    show = sig.rename(columns={"signal": "r_prevu", "cap": "exposition_max", "target": "poids_cible", "reason": "motif"})
    _table(show[["decision", "r_prevu", "exposition_max", "poids_cible", "prix_ouverture", "quantite_cible", "motif"]]
           .sort_index(ascending=False), height=320)
    _download(show, f"signaux_{model}_{split}.csv", "Exporter les signaux datés")


# --------------------------------------------------------------------------- #
# 05 — Backtesting
# --------------------------------------------------------------------------- #
def backtesting(info: L.SnapshotInfo) -> None:
    st.header("05 — Backtesting")
    tab1, tab2 = st.tabs(["Résultats gelés (D06)", "Explorer une variante"])
    with tab1:
        met = csv("d06_test_metrics.csv", "strategie")
        cap = csv("d06_capital_test.csv", "date", dates=True)
        sel = L.frozen_selection()["principal"]["strategy"]
        bh = met.loc["Buy-and-hold"]
        main = met.loc[sel]
        k = st.columns(4)
        k[0].metric("Rendement net", _pct(main["rendement_total_%"], 1), _pct(main["rendement_total_%"] - bh["rendement_total_%"], 1) + " vs B&H",
                    help=f"Stratégie gelée : {sel}. Rendement total sur le test, après frais et glissement.")
        k[1].metric("Sharpe net", f"{main['sharpe']:.2f}", f"{main['sharpe'] - bh['sharpe']:+.2f} vs B&H", help=HELP_SHARPE)
        k[2].metric("Drawdown max", f"{main['drawdown_max_%']:.1f} %", f"{main['drawdown_max_%'] - bh['drawdown_max_%']:+.1f} pts vs B&H",
                    help=HELP_DD)
        k[3].metric("Frais + glissement", _usd(main["couts_usd"]), f"{int(main['transactions'])} transactions", delta_color="off",
                    help="Frais de courtage et écart d'exécution payés sur tout le test (0,10 % par côté au total).")
        default = [c for c in ["Buy-and-hold", "Risque seul (VaR99)", "Liquidités", sel] if c in cap.columns]
        chosen = st.multiselect("Stratégies", list(cap.columns), default=default)
        if chosen:
            curves = {c: cap[c] for c in chosen}
            st.plotly_chart(C.equity(curves, highlight=sel))
            st.plotly_chart(C.drawdown(curves))
        st.subheader("Statistiques nettes (test 2025-2026)")
        _table(met)
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Coûts doublés (0,20 % par côté)**")
            _table(csv("d06_test_metrics_couts_doubles.csv", "strategie")[["rendement_total_%", "sharpe", "couts_usd"]])
        with c2:
            st.markdown("**Significativité face au buy-and-hold** (bootstrap par blocs, Holm)")
            _table(csv("d06_significativite.csv", "strategie"))
        st.subheader("Journal des opérations")
        j = csv("d06_journal_trades.csv")
        who = st.selectbox("Stratégie", sorted(j["strategie"].unique()), index=sorted(j["strategie"].unique()).index(sel))
        jj = j[j["strategie"] == who]
        _table(jj, hide_index=True, height=300)
        _download(jj, f"journal_{who}.csv", "Exporter le journal")
    with tab2:
        st.write("Backtest **en mémoire** d'une variante de la règle, comparée au buy-and-hold sur la même période et avec les mêmes "
                 "coûts. Les résultats officiels restent ceux gelés dans l'onglet précédent.")
        # Formulaire : le backtest ne se relance qu'au clic, pas à chaque mouvement de curseur.
        with st.form("bt_form"):
            c = st.columns(3)
            model = c[0].selectbox("Modèle", STRAT_MODELS + ["risk_only"], key="bt_model",
                                   format_func=lambda m: REF_LABELS.get(m, MODEL_LABELS.get(m, m)))
            theta = c[1].slider("Seuil θ (%)", 0.0, 0.30, 0.10, 0.01) / 100
            split = c[2].radio("Échantillon", ["validation", "test"], horizontal=True, key="bt_split")
            c = st.columns(3)
            use_risk = c[0].checkbox("Filtre de risque", True, key="bt_risk")
            cost_mult = c[1].select_slider("Coûts", [0.0, 1.0, 2.0, 3.0], value=1.0,
                                           format_func=lambda v: f"× {v:g} ({0.10 * v:.2f} % / côté)")
            band = c[2].slider("Bande de rééquilibrage (points)", 0, 30, 10) / 100
            st.form_submit_button("Lancer le backtest", type="primary")
        res = explore(str(info.path), model, theta, use_risk, split, cost_mult, band)
        stats = pd.DataFrame({k: v["stats"] for k, v in res.items()}).T
        _table(stats)
        st.plotly_chart(C.equity({k: v["daily"]["valeur"] for k, v in res.items()}, highlight="Variante"))
        with st.expander(f"Opérations de la variante ({len(res['Variante']['trades'])})"):
            _table(res["Variante"]["trades"], hide_index=True)


# --------------------------------------------------------------------------- #
# 06 — Paper Trading
# --------------------------------------------------------------------------- #
def paper_trading(info: L.SnapshotInfo, demo: bool = True) -> None:
    st.header("06 — Paper Trading")
    st.caption("Simulation sur de nouvelles séances réelles postérieures au gel de la stratégie ; argent fictif uniquement, "
               "aucun compte de courtage.")
    cfg, sel = L.strategy_config(), L.frozen_selection()
    j = L.paper_journal()
    sessions = L.paper_sessions_available(market(str(info.path)))
    k = st.columns(3)
    _kpi(k[0], "Seuil θ de la stratégie suivie", f"{100 * sel['principal']['theta']:.2f} %", sel["principal"]["strategy"])
    need = _min_paper_sessions()
    k[1].metric("Séances documentées", f"{len(j)} / {need}", f"objectif : au moins {need}", delta_color="off")
    k[2].metric("Nouvelles séances dans ce snapshot", f"{len(sessions)}",
                f"depuis le {sessions[0].strftime('%Y-%m-%d')}" if len(sessions) else "aucune", delta_color="off")
    st.progress(min(len(j) / need, 1.0), text=f"{len(j)} séance(s) officielle(s) sur les {need} demandées")
    st.subheader("État du portefeuille")
    if len(j):
        last = j.iloc[-1]
        s = st.columns(3)
        s[0].metric("Valeur", _usd(last["valeur_usd"]), _pct(100 * (last["valeur_usd"] / cfg["portfolio"]["capital_usd"] - 1)))
        s[1].metric("Liquidités", _usd(last["liquidites_usd"]))
        s[2].metric("Parts détenues", f"{last['parts']:.2f}")
        curves = paper_curves(j, cfg["portfolio"]["capital_usd"])
        if len(curves) > 1:
            bh = curves["Buy-and-hold XLV"].iloc[-1]
            s[0].caption(f"Buy-and-hold XLV sur la même période : {_usd(bh)} ({_pct(100 * (bh / cfg['portfolio']['capital_usd'] - 1))}).")
            st.plotly_chart(C.paper_equity(curves, cfg["portfolio"]["capital_usd"]))
    else:
        st.write(f"Aucune séance officielle encore jouée : portefeuille initial de {_usd(cfg['portfolio']['capital_usd'])} "
                 "en liquidités. Chaque soir de bourse : `python -m src.data collect` puis `python -m src.paper`.")
    nxt = L.paper_next_order()
    if nxt:
        st.subheader(f"Prochain ordre : ouverture du {nxt['seance']}")
        o = st.columns(4)
        o[0].metric("Poids cible", f"{100 * nxt['poids_cible']:.1f} %")
        o[1].metric("r̂ prévu", f"{100 * nxt['r_hat']:+.3f} %", f"θ = {100 * sel['principal']['theta']:.2f} %", delta_color="off",
                    help="On achète seulement si r̂ dépasse le seuil θ.")
        o[2].metric("σ prévue / VaR99", f"{nxt['sigma']:.2f} % / {nxt['var99']:.2f} %", help=COLUMNS["sigma_prevue_%"][2])
        o[3].metric("Exposition max", f"{100 * nxt['cap']:.0f} %", help=COLUMNS["exposition_max"][2])
        st.write(f"**Motif** : {nxt['raison']} — décidé après la clôture du {nxt['decide_le']}.")
    _evening_routine(demo)
    st.subheader("Journal officiel (signal daté, ordre fictif, état, raison)")
    _table(j, hide_index=True)
    _download(j, "journal_paper_trading.csv", "Exporter le journal")
    rp = L.paper_replay()
    if len(rp):
        with st.expander(f"Rejeu des {len(rp)} séances antérieures au gel (non comptées)"):
            _table(rp, hide_index=True)
            _download(rp, "rejeu_paper_trading.csv", "Exporter le rejeu")
    if len(sessions):
        with st.expander("Séances réelles disponibles après la période de test"):
            x = L.market_view(market(str(info.path)), "XLV", sessions[0], None)
            _table(x[["open", "close", "adj_close", "volume", "rendement_%"]])


def _evening_routine(demo: bool) -> None:
    """Bouton « routine du soir » : collecte, audit qualité, paper trading, rapport et présentation, sans terminal."""
    from src import routine as R

    st.subheader("Routine du soir")
    stt = R.routine_status()
    c = st.columns(3)
    c[0].metric("Séance attendue", stt.expected_session.strftime("%d/%m/%Y"))
    c[1].metric("Données collectées jusqu'au",
                stt.latest_snapshot_last_date.strftime("%d/%m/%Y") if stt.latest_snapshot_last_date is not None else "aucune")
    if stt.latest_snapshot:
        c[1].caption(f"`{stt.latest_snapshot}`")
    c[2].metric("Dernière séance journalisée",
                stt.last_journal_session.strftime("%d/%m/%Y") if stt.last_journal_session is not None else "aucune")
    (st.success if stt.can_run else st.info)(stt.message)
    st.caption("La routine enchaîne : collecte (nouveau snapshot daté) → audit qualité D02 → paper trading D08 → "
               "rapport final D10 → présentation D10. Elle s'arrête à la première erreur et ne modifie aucun résultat "
               "gelé ; si l'audit échoue, la séance n'est pas jouée.")
    if demo:
        st.info("Mode DEMO : aucune connexion réseau. Passez en mode « Snapshot le plus récent » dans la barre latérale "
                "pour lancer la routine.")
        return
    if st.button("Lancer la routine du soir", type="primary", disabled=not stt.can_run):
        box = st.status("Routine en cours…", expanded=True)

        def show(r) -> None:
            icon = "⏭️" if r.skipped else ("✅" if r.ok else "❌")
            box.write(f"{icon} **{r.name}** ({r.seconds:.0f} s)")
            if r.output:
                box.code(r.output[-3000:], language="text")

        res = R.run_routine(show)
        box.update(label="Routine terminée" if res.ok else "Routine interrompue",
                   state="complete" if res.ok else "error", expanded=not res.ok)
        st.cache_data.clear()
        if res.ok:
            st.success("Journal, rapport et présentation à jour. Rechargez la page pour voir la nouvelle séance.")
        elif res.steps and res.steps[-1].name == "Audit qualité du snapshot":
            st.warning("Le nouveau snapshot échoue à l'audit qualité : la séance n'a pas été jouée. Dans un terminal : "
                       "`python -m src.clean --apply` (ou une nouvelle collecte), puis "
                       "`python -m src.routine --sans-collecte`.")
