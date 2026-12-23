"""Tests du livrable D07 — application Streamlit.

On teste la couche de données (src/app/loaders.py) et la construction des graphiques, puis on
exécute chaque espace avec le testeur officiel de Streamlit (AppTest), sans réseau ni navigateur.
"""
from __future__ import annotations

import hashlib

import numpy as np
import pandas as pd
import pytest

from src.app import charts as C
from src.app import loaders as L


@pytest.fixture(scope="module")
def market():
    return L.load_market(L.snapshot_info("demo"))


def _digest(path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# --------------------------------------------------------------------------- #
# Mode DEMO et provenance
# --------------------------------------------------------------------------- #
def test_demo_mode_uses_frozen_reference_snapshot():
    info = L.snapshot_info("demo")
    assert info.name == L.reference_snapshot() == "XLV_SPY_1d_20261116.csv"
    assert info.verified


def test_provenance_lists_every_deliverable_and_flags_snapshot():
    prov = L.provenance()
    assert list(prov["livrable"]) == ["D03", "D04", "D05", "D06"]
    ok = prov.set_index("livrable")
    for d in ("D04", "D05", "D06"):
        assert ok.loc[d, "coherent"], d
    assert set(prov.columns) >= {"snapshot", "gele_le_utc", "coherent", "remarque"}


def test_market_view_returns_and_cumulative(market):
    x = L.market_view(market, "XLV", "2025-01-02", "2025-12-31")
    assert x.index.min() >= pd.Timestamp("2025-01-02") and x.index.max() <= pd.Timestamp("2025-12-31")
    assert x["cumul_%"].iloc[0] == pytest.approx(0.0)
    expected = 100 * np.log(x["adj_close"].iloc[5] / x["adj_close"].iloc[4])
    assert x["rendement_%"].iloc[5] == pytest.approx(expected)


# --------------------------------------------------------------------------- #
# Model Laboratory
# --------------------------------------------------------------------------- #
def test_live_ridge_trains_on_train_and_scores_validation(market):
    out = L.live_ridge(market, 1000)
    assert out.index.min() >= pd.Timestamp("2023-01-01") and out.index.max() <= pd.Timestamp("2024-12-31")
    s = L.score(out)
    assert 0.9 < s["ratio"] < 1.1
    assert s["RMSE_marche_aleatoire_%"] == pytest.approx(100 * np.sqrt((out["y"] ** 2).mean()))


def test_live_arima_forecast_uses_only_past(market):
    """Changer les rendements après une date ne modifie pas les prévisions antérieures."""
    a = L.live_arima(market, 1, 1)
    cut = a.index[100]
    df2 = market.copy()
    mask = (df2["ticker"] == "XLV") & (df2["date"] > cut)
    df2.loc[mask, "adj_close"] *= 1.5
    b = L.live_arima(df2, 1, 1)
    pd.testing.assert_series_equal(a.loc[:cut, "prevision"], b.loc[:cut, "prevision"])


def test_score_on_known_values():
    f = pd.DataFrame({"y": [0.01, -0.01], "prevision": [0.01, 0.01]})
    s = L.score(f)
    assert s["RMSE_%"] == pytest.approx(100 * np.sqrt(0.0002))
    assert s["bon_sens_%"] == pytest.approx(50.0)


# --------------------------------------------------------------------------- #
# Risque, stratégie, backtest
# --------------------------------------------------------------------------- #
def test_var_in_usd():
    assert L.var_in_usd(0.0, 100_000) == 0.0
    assert L.var_in_usd(2.0, 100_000) == pytest.approx(100_000 * (1 - np.exp(-0.02)))


def test_frozen_signals_match_d06_decisions(market):
    sel = L.frozen_selection()["principal"]
    sig = L.signals(market, sel["model"], sel["theta"])
    frozen = L.report_csv("d06_decisions_principale.csv", parse_dates=["date_execution"]).set_index("date_execution")
    np.testing.assert_allclose(sig["target"].to_numpy(), frozen["target"].to_numpy())
    assert (sig["quantite_cible"] >= 0).all()
    assert set(sig["decision"]) <= {"investi", "liquidités"}


def test_explore_backtest_reproduces_frozen_results(market):
    sel = L.frozen_selection()
    res = L.explore_backtest(market, "Ridge", sel["theta"]["Ridge"], True, "test")
    frozen = L.report_csv("d06_test_metrics.csv").set_index("strategie")
    assert res["Variante"]["stats"]["sharpe"] == pytest.approx(frozen.loc["Ridge + risque", "sharpe"], abs=1e-6)
    assert res["Buy-and-hold"]["stats"]["sharpe"] == pytest.approx(frozen.loc["Buy-and-hold", "sharpe"], abs=1e-6)


def test_paper_journal_is_empty_until_d08():
    j = L.paper_journal()
    assert list(j.columns) == L.PAPER_COLUMNS or L.PAPER_JOURNAL.exists()


def test_paper_sessions_are_after_test(market):
    s = L.paper_sessions_available(market)
    assert len(s) == 0 or s.min() > pd.Timestamp("2026-10-30")


# --------------------------------------------------------------------------- #
# Graphiques
# --------------------------------------------------------------------------- #
def test_charts_have_titles(market):
    x = L.market_view(market, "XLV")
    risk = L.risk_forecasts()
    figs = [C.price_volume(x, "XLV", L.split_bounds()), C.volatility(risk, {"garch_t_sigma": "GARCH-t"}),
            C.var_backtest(risk, "garch_t", "99", "GARCH-t"), C.exposure(risk, "retenu_exposition_max"),
            C.ratio_bars(L.model_metrics("test"), "ratio")]
    for f in figs:
        assert f.layout.title.text


# --------------------------------------------------------------------------- #
# Application complète (AppTest) : chaque espace s'exécute sans erreur et sans écrire dans reports/
# --------------------------------------------------------------------------- #
SPACES = {"views/00_synthese.py": "Synthèse du projet", "views/01_market_data.py": "01 — Market Data",
          "views/02_model_lab.py": "02 — Model Laboratory", "views/03_risk.py": "03 — Risk Management",
          "views/04_strategy.py": "04 — Trading Strategy", "views/05_backtesting.py": "05 — Backtesting",
          "views/06_paper_trading.py": "06 — Paper Trading"}


@pytest.mark.parametrize("page,space", SPACES.items())
def test_every_space_runs_without_exception(page, space):
    from streamlit.testing.v1 import AppTest
    before = {p.name: _digest(p) for p in L.REPORTS.glob("*.*")}
    at = AppTest.from_file(str(L.ROOT / "app.py"), default_timeout=120)
    at.run()
    at.switch_page(page).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.header[0].value == space
    after = {p.name: _digest(p) for p in L.REPORTS.glob("*.*")}
    assert before == after, "l'application ne doit pas modifier les rapports gelés"


def test_live_training_survives_other_interactions():
    """Le résultat de l'entraînement en direct reste affiché quand on touche à un autre réglage."""
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(L.ROOT / "app.py"), default_timeout=120)
    at.run()
    at.switch_page("views/02_model_lab.py").run()
    at.button[0].click().run()                                  # « Entraîner et évaluer » (ARIMA(3,0,2) par défaut)
    assert not at.exception, [e.message for e in at.exception]
    assert any(m.label == "RMSE validation" for m in at.metric)
    at.radio[0].set_value("validation").run()                   # autre réglage de la page
    assert not at.exception, [e.message for e in at.exception]
    assert any(m.label == "RMSE validation" for m in at.metric), "le résultat ne doit pas disparaître"


def test_default_page_is_the_summary():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(L.ROOT / "app.py"), default_timeout=120).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.header[0].value == "Synthèse du projet"


def test_paper_curves_start_at_capital_and_cover_journal():
    j = L.paper_journal()
    if j.empty:
        pytest.skip("journal D08 vide")
    curves = L.paper_curves(j, 100_000)
    assert curves.iloc[0].tolist() == [100_000, 100_000]
    assert curves.index[0] == pd.Timestamp(j["decide_le"].iloc[0])
    assert len(curves) == len(j) + 1 and curves.notna().all().all()


# --------------------------------------------------------------------------- #
# Ajouts pour la démonstration : réponse, stabilité, VaR au niveau choisi
# --------------------------------------------------------------------------- #
def test_stability_matches_frozen_subperiods():
    """Le tableau de stabilité reprend exactement les sous-périodes gelées de D05."""
    tab = L.stability()
    assert list(tab.columns) == ["T1", "T2", "T3", "T4", "test_complet", "periodes_gagnees"]
    frozen = L.report_csv("d05_test_subperiods.csv").pivot(index="modele", columns="periode", values="ratio_RMSE_zero")
    for m in tab.index:
        np.testing.assert_allclose(tab.loc[m, ["T1", "T2", "T3", "T4"]].astype(float), frozen.loc[m, ["T1", "T2", "T3", "T4"]], atol=1e-6)
        assert tab.loc[m, "periodes_gagnees"] == f"{int((frozen.loc[m, ['T1', 'T2', 'T3', 'T4']] < 1).sum())}/4"


def test_summary_shows_the_answer():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(L.ROOT / "app.py"), default_timeout=120).run()
    assert any("non pour prévoir le rendement" in i.value for i in at.info)


def test_var_table_follows_selected_level():
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(L.ROOT / "app.py"), default_timeout=120).run()
    at.switch_page("views/03_risk.py").run()

    def table():
        return next(d.value for d in at.dataframe if "exceptions" in d.value.columns).set_index("modele")

    assert table()["niveau"].unique().tolist() == [99.0] and table().loc["GARCH(1,1)-t", "exceptions"] == 3
    next(r for r in at.radio if r.label == "Niveau").set_value("95").run()
    assert not at.exception, [e.message for e in at.exception]
    assert table()["niveau"].unique().tolist() == [95.0] and table().loc["GARCH(1,1)-t", "exceptions"] == 21
