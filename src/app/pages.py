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


def _download(df: pd.DataFrame, name: str, label: str = "Exporter en CSV") -> None:
    st.download_button(label, df.to_csv(index=True).encode("utf-8"), file_name=name, mime="text/csv")


def _pct(x: float, d: int = 2) -> str:
    return f"{x:+.{d}f} %"


def _usd(x: float) -> str:
    return f"{x:,.0f} USD".replace(",", " ")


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
    k[3].metric("Volatilité annualisée", f"{x['rendement_%'].std() * 252 ** 0.5:.1f} %")
    st.plotly_chart(C.price_volume(x, main, bounds), width="stretch")
    if len(views) > 1:
        st.plotly_chart(C.cumulative(views), width="stretch")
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
    st.dataframe(q, width="stretch", hide_index=True, height=260)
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
            st.plotly_chart(C.ratio_bars(met, f"Erreur relative à la marche aléatoire ({split})"), width="stretch")
        with c2:
            cols = [c for c in ["RMSE_%", "MAE_%", "DA", "ratio_RMSE_zero", "DM_p", "p_Holm"] if c in met]
            st.dataframe(met[cols].style.format("{:.4f}"), width="stretch")
            st.caption("DA = part des séances où le signe est bien prévu ; DM_p = test de Diebold-Mariano contre la marche "
                       "aléatoire ; p_Holm = p-value corrigée des comparaisons multiples.")
        p = preds()
        p = p[p["split"] == split]
        avail = [c for c in MODEL_LABELS if c in p.columns and c != "zero"]
        chosen = st.multiselect("Modèles à tracer", avail, default=["ARIMA", "Ridge"], format_func=MODEL_LABELS.get)
        if chosen:
            st.plotly_chart(C.forecast_vs_actual(p, chosen, "Prévisions datées (faites la veille) et rendements réalisés"),
                            width="stretch")
            st.plotly_chart(C.cumulative_errors(p, chosen), width="stretch")
            res_model = st.selectbox("Résidus du modèle", chosen, format_func=MODEL_LABELS.get)
            st.plotly_chart(C.residuals(p, res_model), width="stretch")
        _download(p, f"predictions_{split}.csv", "Exporter les prévisions datées")
        with st.expander("Hyperparamètres évalués sur la validation (D05)"):
            st.dataframe(csv("d05_validation_grille.csv"), width="stretch", hide_index=True)
        with st.expander("Temps de calcul et nombre de paramètres (parcimonie)"):
            st.dataframe(csv("d05_parcimonie.csv"), width="stretch", hide_index=True)
    with tab2:
        st.write("Estimation sur le **train 2018-2022**, prévisions à une séance sur la **validation 2023-2024** avec des "
                 "paramètres fixes (aucune donnée de validation n'entre dans l'estimation). Rien n'est écrit dans `reports/`.")
        kind = st.radio("Famille", ["ARIMA / SARIMAX", "Ridge"], horizontal=True)
        if kind == "ARIMA / SARIMAX":
            c = st.columns(3)
            p_ = c[0].number_input("p (AR)", 0, 3, 3)
            q_ = c[1].number_input("q (MA)", 0, 3, 2)
            ex = c[2].checkbox("Ajouter r^SPY(t-1) (SARIMAX)")
        else:
            alpha = st.select_slider("alpha (régularisation)", [0.1, 1, 10, 100, 1000, 10000], value=1000)
        if st.button("Entraîner et évaluer", type="primary"):
            df = market(str(info.path))
            with st.spinner("Estimation…"):
                out = L.live_arima(df, p_, q_, ex) if kind == "ARIMA / SARIMAX" else L.live_ridge(df, alpha)
            s = L.score(out)
            k = st.columns(4)
            k[0].metric("Modèle", out.attrs["label"])
            k[1].metric("RMSE validation", f"{s['RMSE_%']:.4f} %")
            k[2].metric("Ratio vs marche aléatoire", f"{s['ratio']:.4f}", delta=f"{100 * (s['ratio'] - 1):+.2f} %",
                        delta_color="inverse")
            k[3].metric("Bon sens", f"{s['bon_sens_%']:.1f} %")
            st.plotly_chart(C.forecast_vs_actual(out, ["prevision"], f"{out.attrs['label']} : prévisions sur la validation"),
                            width="stretch")
            st.plotly_chart(C.residuals(out, "prevision"), width="stretch")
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
        st.plotly_chart(C.volatility(rs, {f"{m}_sigma": RISK_MODELS[m] for m in sel}), width="stretch")
    c1, c2 = st.columns(2)
    m = c1.selectbox("Modèle pour la VaR", list(RISK_MODELS), format_func=RISK_MODELS.get)
    lvl = c2.radio("Niveau", ["95", "99"], index=1, horizontal=True)
    st.plotly_chart(C.var_backtest(rs, m, lvl, RISK_MODELS[m]), width="stretch")
    if split == "test":
        st.subheader("Backtests de la VaR sur le test")
        st.dataframe(csv("d04_test_var.csv"), width="stretch", hide_index=True)
        st.caption("Kupiec : nombre de dépassements ; indépendance : dépassements non groupés ; zones de Bâle à 99 %.")
    st.subheader("Paramètres estimés sur le train")
    st.dataframe(csv("d04_garch_train.csv")[["modele", "omega", "alpha", "gamma", "beta", "nu", "persistance",
                                              "demi_vie_seances", "vol_incond_annuelle_%", "AIC", "admissible"]],
                 width="stretch", hide_index=True)
    st.subheader("Contraintes de position et exposition")
    st.plotly_chart(C.exposure(rs, "retenu_exposition_max"), width="stretch")
    st.markdown("**Calculateur** : perte potentielle d'une position à une date donnée (modèle retenu GARCH(1,1)-t).")
    c = st.columns(3)
    day = c[0].selectbox("Séance", rs.index[::-1], format_func=lambda d: d.strftime("%Y-%m-%d"))
    pos = c[1].number_input("Position (USD)", 0, 1_000_000, 100_000, step=10_000)
    row = rs.loc[day]
    var99, es99 = L.var_in_usd(row["garch_t_VaR99"], pos), L.var_in_usd(row["garch_t_ES99"], pos)
    c[2].metric("VaR 99 % / ES 99 %", f"{_usd(var99)} / {_usd(es99)}")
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
    sig = L.signals(market(str(info.path)), model, theta, use_risk, split)
    last = sig.iloc[-1]
    st.subheader(f"Dernier signal daté : exécution à l'ouverture du {sig.index[-1].strftime('%Y-%m-%d')}")
    k = st.columns(4)
    k[0].metric("Décision", last["decision"])
    k[1].metric("Poids cible", f"{100 * last['target']:.1f} %")
    k[2].metric("Quantité cible (parts)", f"{last['quantite_cible']:.2f}")
    k[3].metric("r̂ prévu", "—" if pd.isna(last["signal"]) else f"{100 * last['signal']:+.3f} %")
    st.write(f"**Motif** : {last['reason']}")
    st.plotly_chart(C.signal_chart(sig, theta), width="stretch")
    show = sig.rename(columns={"signal": "r_prevu", "cap": "exposition_max", "target": "poids_cible", "reason": "motif"})
    st.dataframe(show[["decision", "r_prevu", "exposition_max", "poids_cible", "prix_ouverture", "quantite_cible", "motif"]]
                 .sort_index(ascending=False), width="stretch", height=320)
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
        k[0].metric(f"{sel} : rendement net", _pct(main["rendement_total_%"], 1), _pct(main["rendement_total_%"] - bh["rendement_total_%"], 1) + " vs B&H")
        k[1].metric("Sharpe net", f"{main['sharpe']:.2f}", f"{main['sharpe'] - bh['sharpe']:+.2f} vs B&H")
        k[2].metric("Drawdown max", f"{main['drawdown_max_%']:.1f} %", f"{main['drawdown_max_%'] - bh['drawdown_max_%']:+.1f} pts vs B&H")
        k[3].metric("Frais + glissement", _usd(main["couts_usd"]), f"{int(main['transactions'])} transactions", delta_color="off")
        default = [c for c in ["Buy-and-hold", "Risque seul (VaR99)", "Liquidités", sel] if c in cap.columns]
        chosen = st.multiselect("Stratégies", list(cap.columns), default=default)
        if chosen:
            curves = {c: cap[c] for c in chosen}
            st.plotly_chart(C.equity(curves, highlight=sel), width="stretch")
            st.plotly_chart(C.drawdown(curves), width="stretch")
        st.subheader("Statistiques nettes (test 2025-2026)")
        st.dataframe(met.style.format("{:.2f}"), width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("**Coûts doublés (0,20 % par côté)**")
            st.dataframe(csv("d06_test_metrics_couts_doubles.csv", "strategie")[["rendement_total_%", "sharpe", "couts_usd"]]
                         .style.format("{:.2f}"), width="stretch")
        with c2:
            st.markdown("**Significativité face au buy-and-hold** (bootstrap par blocs, Holm)")
            st.dataframe(csv("d06_significativite.csv", "strategie").style.format("{:.3f}"), width="stretch")
        st.subheader("Journal des opérations")
        j = csv("d06_journal_trades.csv")
        who = st.selectbox("Stratégie", sorted(j["strategie"].unique()), index=sorted(j["strategie"].unique()).index(sel))
        jj = j[j["strategie"] == who]
        st.dataframe(jj, width="stretch", hide_index=True, height=300)
        _download(jj, f"journal_{who}.csv", "Exporter le journal")
    with tab2:
        st.write("Backtest **en mémoire** d'une variante de la règle, comparée au buy-and-hold sur la même période et avec les mêmes "
                 "coûts. Les résultats officiels restent ceux gelés dans l'onglet précédent.")
        c = st.columns(3)
        model = c[0].selectbox("Modèle", STRAT_MODELS + ["risk_only"], key="bt_model",
                               format_func=lambda m: REF_LABELS.get(m, MODEL_LABELS.get(m, m)))
        theta = c[1].slider("Seuil θ (%)", 0.0, 0.30, 0.10, 0.01) / 100
        split = c[2].radio("Échantillon", ["validation", "test"], horizontal=True, key="bt_split")
        c = st.columns(3)
        use_risk = c[0].checkbox("Filtre de risque", True, key="bt_risk")
        cost_mult = c[1].select_slider("Coûts", [0.0, 1.0, 2.0, 3.0], value=1.0, format_func=lambda v: f"× {v:g} ({0.10 * v:.2f} % / côté)")
        band = c[2].slider("Bande de rééquilibrage (points)", 0, 30, 10) / 100
        res = L.explore_backtest(market(str(info.path)), model, theta, use_risk, split, cost_mult, band)
        stats = pd.DataFrame({k: v["stats"] for k, v in res.items()}).T
        st.dataframe(stats.style.format("{:.2f}"), width="stretch")
        st.plotly_chart(C.equity({k: v["daily"]["valeur"] for k, v in res.items()}, highlight="Variante"), width="stretch")
        with st.expander(f"Opérations de la variante ({len(res['Variante']['trades'])})"):
            st.dataframe(res["Variante"]["trades"], width="stretch", hide_index=True)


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
    k[0].metric("Stratégie suivie", sel["principal"]["strategy"], f"θ = {100 * sel['principal']['theta']:.2f} %", delta_color="off")
    k[1].metric("Séances documentées", f"{len(j)}", "objectif : au moins 5", delta_color="off")
    k[2].metric("Nouvelles séances dans ce snapshot", f"{len(sessions)}",
                f"depuis le {sessions[0].strftime('%Y-%m-%d')}" if len(sessions) else "aucune", delta_color="off")
    st.subheader("État du portefeuille")
    if len(j):
        last = j.iloc[-1]
        s = st.columns(3)
        s[0].metric("Valeur", _usd(last["valeur_usd"]), _pct(100 * (last["valeur_usd"] / cfg["portfolio"]["capital_usd"] - 1)))
        s[1].metric("Liquidités", _usd(last["liquidites_usd"]))
        s[2].metric("Parts détenues", f"{last['parts']:.2f}")
    else:
        st.write(f"Aucune séance officielle encore jouée : portefeuille initial de {_usd(cfg['portfolio']['capital_usd'])} "
                 "en liquidités. Chaque soir de bourse : `python -m src.data collect` puis `python -m src.paper`.")
    nxt = L.paper_next_order()
    if nxt:
        st.subheader(f"Prochain ordre : ouverture du {nxt['seance']}")
        o = st.columns(4)
        o[0].metric("Poids cible", f"{100 * nxt['poids_cible']:.1f} %")
        o[1].metric("r̂ prévu", f"{100 * nxt['r_hat']:+.3f} %", f"θ = {100 * sel['principal']['theta']:.2f} %", delta_color="off")
        o[2].metric("σ prévue / VaR99", f"{nxt['sigma']:.2f} % / {nxt['var99']:.2f} %")
        o[3].metric("Exposition max", f"{100 * nxt['cap']:.0f} %")
        st.write(f"**Motif** : {nxt['raison']} — décidé après la clôture du {nxt['decide_le']}.")
    _evening_routine(demo)
    st.subheader("Journal officiel (signal daté, ordre fictif, état, raison)")
    st.dataframe(j, width="stretch", hide_index=True)
    _download(j, "journal_paper_trading.csv", "Exporter le journal")
    rp = L.paper_replay()
    if len(rp):
        with st.expander(f"Rejeu des {len(rp)} séances antérieures au gel (non comptées)"):
            st.dataframe(rp, width="stretch", hide_index=True)
            _download(rp, "rejeu_paper_trading.csv", "Exporter le rejeu")
    fig = L.FIGURES / "d08_paper_capital.png"
    if fig.exists():
        st.image(str(fig))
    if len(sessions):
        with st.expander("Séances réelles disponibles après la période de test"):
            x = L.market_view(market(str(info.path)), "XLV", sessions[0], None)
            st.dataframe(x[["open", "close", "adj_close", "volume", "rendement_%"]], width="stretch")


def _evening_routine(demo: bool) -> None:
    """Bouton « routine du soir » : collecte, paper trading, rapport et présentation, sans terminal."""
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
    st.caption("La routine enchaîne : collecte (nouveau snapshot daté) → paper trading D08 → rapport final D10 → "
               "présentation D10. Elle s'arrête à la première erreur et ne modifie aucun résultat gelé.")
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
