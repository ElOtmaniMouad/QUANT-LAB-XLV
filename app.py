"""QUANT-LAB-XLV — application Streamlit (livrable D07, binôme B05).

Lancement :  ``streamlit run app.py``

Le mode DEMO (par défaut) fonctionne sans réseau à partir du snapshot gelé et des résultats gelés de
D02–D06 : la donnée alimente les variables, les variables les modèles, les modèles la règle de
décision, puis le moteur de simulation mesure les résultats.
"""
from __future__ import annotations

import streamlit as st

from src.app import loaders as L
from src.app import pages as P

st.set_page_config(page_title="QUANT-LAB-XLV", page_icon="📈", layout="wide")

SPACES = {
    "01 — Market Data": lambda info, demo: P.market_data(info, demo),
    "02 — Model Laboratory": lambda info, demo: P.model_lab(info),
    "03 — Risk Management": lambda info, demo: P.risk_management(),
    "04 — Trading Strategy": lambda info, demo: P.trading_strategy(info),
    "05 — Backtesting": lambda info, demo: P.backtesting(info),
    "06 — Paper Trading": lambda info, demo: P.paper_trading(info, demo),
}

with st.sidebar:
    st.title("QUANT-LAB-XLV")
    st.caption("ETF santé XLV · benchmark SPY · binôme B05")
    space = st.radio("Espace", list(SPACES), label_visibility="collapsed")
    st.divider()
    mode = st.radio("Données", ["demo", "recent"],
                    format_func=lambda m: {"demo": "Mode DEMO (snapshot gelé, sans réseau)",
                                           "recent": "Snapshot le plus récent"}[m])
    try:
        info = L.snapshot_info(mode)
    except FileNotFoundError as exc:
        st.error(str(exc))
        st.stop()
    st.write(f"**Snapshot** : `{info.name}`")
    st.write("SHA-256 vérifié ✅" if info.verified else "SHA-256 invalide ❌")
    prov = L.provenance()
    if not prov["coherent"].all():
        bad = ", ".join(prov.loc[~prov["coherent"], "livrable"])
        st.warning(f"Résultats de {bad} produits sur un autre snapshot que {L.reference_snapshot()}.")
    with st.expander("Provenance des résultats"):
        st.dataframe(prov[["livrable", "snapshot", "gele_le_utc"]], hide_index=True, width="stretch")
    st.caption("Argent fictif uniquement. Les résultats officiels sont ceux gelés dans `reports/` ; "
               "les explorations de l'application ne les modifient pas.")

if not info.verified:
    st.error(f"Le snapshot {info.name} ne correspond pas à son empreinte SHA-256 : il a été modifié.")
    st.stop()

SPACES[space](info, mode == "demo")
