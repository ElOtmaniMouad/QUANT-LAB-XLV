"""Tests du livrable D08 — paper trading.

Critère d'acceptation du cahier : journal cohérent avec les règles fixées et absence d'argent réel.
On vérifie que le moteur reproduit les modèles gelés, n'utilise pas d'information future, exécute
exactement l'ordre décidé la veille, n'efface jamais une séance du journal et s'arrête si la
stratégie change. Aucun test n'utilise le réseau ni n'écrit dans reports/.
"""
from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest

from src import paper as P
from src.data import ROOT, load_snapshot
from src.ml_features import build_features

SNAP_REF = ROOT / "data" / "snapshots" / "XLV_SPY_1d_20261116.csv"
CFG = P._yaml("strategy.yaml")


@pytest.fixture(scope="module")
def df_ref():
    return load_snapshot(SNAP_REF)


@pytest.fixture
def isolated(tmp_path, monkeypatch):
    """Redirige toutes les sorties de D08 vers un dossier temporaire."""
    for name in ("JOURNAL", "STATE", "NEXT_ORDER", "REPLAY", "REPORT"):
        monkeypatch.setattr(P, name, tmp_path / getattr(P, name).name)
    monkeypatch.setattr(P, "FIGURES", tmp_path)
    return tmp_path


def _bar(open_, close, div=0.0):
    return pd.Series({"open": open_, "close": close, "dividends": div})


def _order(w, r_hat=0.002):
    return {"seance": "2026-12-02", "decide_le": "2026-12-01", "r_hat": r_hat, "sigma": 1.0, "var99": 2.5,
            "cap": w, "poids_cible": w, "raison": "test", "modele_estime_le": "2026-12-02"}


# --------------------------------------------------------------------------- #
# Mêmes modèles que D04/D05, sans information future
# --------------------------------------------------------------------------- #
def test_forecasts_reproduce_frozen_d04_d05(df_ref):
    preds = pd.read_csv(ROOT / "reports" / "d05_predictions.csv", parse_dates=["date"]).set_index("date")
    risk = pd.read_csv(ROOT / "reports" / "d04_risk_forecasts.csv", parse_dates=["date"]).set_index("date")
    block = preds.index[preds["split"] == "test"][:21]
    fc = P.forecast(df_ref, block, block[0])
    np.testing.assert_allclose(fc["r_hat"], preds.loc[block, "GradientBoosting"], atol=1e-7)
    np.testing.assert_allclose(fc["sigma"], risk.loc[block, "garch_t_sigma"], atol=1e-5)
    np.testing.assert_allclose(fc["cap"], risk.loc[block, "retenu_exposition_max"], atol=1e-5)


def test_forecast_ignores_data_after_decision_day(df_ref):
    sessions = pd.DatetimeIndex(["2026-11-02", "2026-11-03", "2026-11-04"])
    a = P.forecast(df_ref, sessions, sessions[0])
    df2 = df_ref.copy()
    later = df2["date"] >= pd.Timestamp("2026-11-03")
    df2.loc[later, ["open", "high", "low", "close", "adj_close"]] *= 1.3
    b = P.forecast(df2, sessions[:2], sessions[0])
    pd.testing.assert_frame_equal(a.iloc[:2], b)


def test_features_lag0_is_lag1_shifted(df_ref):
    cfg = P._yaml("ml.yaml")
    x1, x0 = build_features(df_ref, cfg), build_features(df_ref, cfg, lag=0)
    pd.testing.assert_frame_equal(x1.iloc[1:], x0.shift(1).iloc[1:])
    assert x0.iloc[-1].notna().all()               # la séance suivante est prévisible dès la dernière clôture


def test_next_session_skips_weekend_and_holidays():
    assert P.next_session(pd.Timestamp("2026-11-25")) == pd.Timestamp("2026-11-27")    # Thanksgiving
    assert P.next_session(pd.Timestamp("2026-12-04")) == pd.Timestamp("2026-12-07")    # week-end


# --------------------------------------------------------------------------- #
# Exécution d'une séance
# --------------------------------------------------------------------------- #
def test_buy_at_open_with_costs_and_value_at_close():
    st = P.new_state(100_000)
    row = P.execute_session(st, pd.Timestamp("2026-12-02"), _bar(100.0, 102.0), _order(1.0), CFG, "snap")
    rf_d = 1.04 ** (1 / 252) - 1
    cash0 = 100_000 * (1 + rf_d)
    assert row["ordre"] == "achat" and row["prix"] == 100.0
    assert row["frais_usd"] == pytest.approx(0.001 * cash0 / 1.001)
    assert row["parts"] == pytest.approx(cash0 / 1.001 / 100.0)
    assert row["valeur_usd"] == pytest.approx(row["parts"] * 102.0 + row["liquidites_usd"])
    assert 0 <= row["poids_cible"] <= 1


def test_dividend_paid_in_cash_to_holders():
    st = {"liquidites": 0.0, "parts": 100.0, "investi": True, "derniere_seance": None, "ordre_en_attente": None}
    row = P.execute_session(st, pd.Timestamp("2026-12-02"), _bar(100.0, 100.0, div=0.6), _order(1.0), CFG, "snap")
    assert row["dividendes_usd"] == pytest.approx(60.0)
    assert row["ordre"] == "aucun"                  # 60 USD de liquidités : écart de poids < bande


def test_staying_in_cash_earns_risk_free_rate_and_trades_nothing():
    st = P.new_state(100_000)
    row = P.execute_session(st, pd.Timestamp("2026-12-02"), _bar(100.0, 90.0), _order(0.0), CFG, "snap")
    assert row["ordre"] == "aucun" and row["parts"] == 0
    assert row["valeur_usd"] == pytest.approx(100_000 * 1.04 ** (1 / 252))


def test_decision_follows_frozen_rule_with_hysteresis():
    theta = 0.001
    s = pd.Timestamp("2026-12-02")
    fc = pd.Series({"r_hat": 0.0005, "sigma": 1.0, "var99": 2.5, "cap": 0.8, "decide_le": "2026-12-01",
                    "modele_estime_le": "2026-12-02"})
    flat = P.new_state(100_000)
    assert P.decide(flat, fc, s, theta)["poids_cible"] == 0.0          # à plat : r̂ < θ, on reste en liquidités
    held = dict(P.new_state(100_000), investi=True)
    assert P.decide(held, fc, s, theta)["poids_cible"] == 0.8          # investi : r̂ ≥ −θ, on reste investi
    fc_neg = fc.copy(); fc_neg["r_hat"] = -0.002
    assert P.decide(held, fc_neg, s, theta)["poids_cible"] == 0.0      # r̂ < −θ : vente totale
    assert held["investi"] is False


# --------------------------------------------------------------------------- #
# Journal : ordre de la veille, ajout seul, version gelée
# --------------------------------------------------------------------------- #
def test_incremental_runs_equal_one_batch(df_ref):
    sessions = pd.DatetimeIndex(["2026-11-02", "2026-11-03", "2026-11-04", "2026-11-05", "2026-11-06"])
    a = P.new_state(100_000)
    rows_a, _ = P.simulate_sessions(df_ref, sessions, sessions[0], CFG, a, "s", 21)
    b = P.new_state(100_000)
    rows_b1, pending = P.simulate_sessions(df_ref, sessions[:2], sessions[0], CFG, b, "s", 21)
    rows_b2, _ = P.simulate_sessions(df_ref, sessions[2:], sessions[0], CFG, b, "s", 21, pending)
    pd.testing.assert_frame_equal(pd.DataFrame(rows_a), pd.DataFrame(rows_b1 + rows_b2))


def test_pending_order_written_yesterday_is_executed_verbatim(df_ref):
    s = pd.DatetimeIndex(["2026-11-02"])
    pending = _order(0.5)
    pending["seance"] = "2026-11-02"
    rows, _ = P.simulate_sessions(df_ref, s, s[0], CFG, P.new_state(100_000), "s", 21, pending)
    assert rows[0]["poids_cible"] == 0.5 and rows[0]["raison"] == "test" and rows[0]["ordre"] == "achat"


def test_run_is_append_only_and_writes_proofs(isolated):
    snap = ROOT / "data" / "snapshots" / "XLV_SPY_1d_20261116.csv"
    c1 = P.run(snap, verbose=False)
    assert P.NEXT_ORDER.exists() and P.STATE.exists() and P.REPORT.exists() and P.REPLAY.exists()
    assert len(c1["journal"]) == len(pd.read_csv(P.JOURNAL))
    first = pd.read_csv(P.JOURNAL)
    P.run(snap, verbose=False)                                       # relance : rien n'est réécrit
    pd.testing.assert_frame_equal(first, pd.read_csv(P.JOURNAL))
    assert "argent fictif" in P.REPORT.read_text(encoding="utf-8").lower()


def test_run_stops_if_strategy_changed(isolated):
    snap = ROOT / "data" / "snapshots" / "XLV_SPY_1d_20261116.csv"
    P.run(snap, verbose=False)
    st = json.loads(P.STATE.read_text(encoding="utf-8"))
    st["empreintes"]["configs/strategy.yaml"] = "0" * 64
    P.STATE.write_text(json.dumps(st), encoding="utf-8")
    with pytest.raises(RuntimeError, match="nouvelle version"):
        P.run(snap, verbose=False)


def test_official_journal_only_after_freeze():
    j = pd.read_csv(ROOT / "reports" / "d08_paper_journal.csv") if (ROOT / "reports" / "d08_paper_journal.csv").exists() else None
    if j is not None and len(j):
        assert (pd.to_datetime(j["date_seance"]) > P.freeze_date()).all()
        assert (j["poids_cible"].between(0, 1)).all() and (j["liquidites_usd"] >= -1e-6).all()
