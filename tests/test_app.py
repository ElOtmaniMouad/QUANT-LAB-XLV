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
SPACES = ["01 — Market Data", "02 — Model Laboratory", "03 — Risk Management",
          "04 — Trading Strategy", "05 — Backtesting", "06 — Paper Trading"]


@pytest.mark.parametrize("space", SPACES)
def test_every_space_runs_without_exception(space):
    from streamlit.testing.v1 import AppTest
    before = {p.name: _digest(p) for p in L.REPORTS.glob("*.*")}
    at = AppTest.from_file(str(L.ROOT / "app.py"), default_timeout=120)
    at.run()
    at.sidebar.radio[0].set_value(space).run()
    assert not at.exception, [e.message for e in at.exception]
    assert at.header[0].value == space
    after = {p.name: _digest(p) for p in L.REPORTS.glob("*.*")}
    assert before == after, "l'application ne doit pas modifier les rapports gelés"
