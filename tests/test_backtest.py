"""Tests du livrable D06 — règles de décision, moteur d'ordres simulés et statistiques nettes.

Critère d'acceptation du cahier : frais, glissement, calendrier, exposition et absence de leakage testés.
Aucun test n'utilise le réseau.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src import backtest as BT
from src import strategy as S
from src.data import ROOT, get_ticker, load_snapshot

CAPITAL = 100_000.0


# --------------------------------------------------------------------------- #
# Données synthétiques
# --------------------------------------------------------------------------- #
def make_prices(n: int = 60, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    open_ = close * np.exp(rng.normal(0, 0.003, n))
    return pd.DataFrame({"open": open_, "close": close}, index=pd.bdate_range("2025-01-02", periods=n))


def targets(values, index) -> pd.DataFrame:
    return pd.DataFrame({"target": np.asarray(values, dtype=float), "reason": "test"}, index=index)


# --------------------------------------------------------------------------- #
# Frais et glissement
# --------------------------------------------------------------------------- #
def test_full_buy_costs_exactly_ten_basis_points():
    px = make_prices(5)
    daily, trades = BT.simulate(targets([1, 1, 1, 1, 1], px.index), px, CAPITAL, BT.Costs())
    assert len(trades) == 1
    t = trades.iloc[0]
    assert t["frais_usd"] + t["glissement_usd"] == pytest.approx(0.001 * t["montant_usd"])
    assert t["frais_usd"] == pytest.approx(t["glissement_usd"])
    # tout le capital est utilisé : montant + coûts = capital
    assert t["montant_usd"] * 1.001 == pytest.approx(CAPITAL)
    assert daily["couts_cumules"].iloc[-1] == pytest.approx(CAPITAL - CAPITAL / 1.001)


def test_doubled_costs_double_the_bill():
    px = make_prices(30, seed=1)
    tg = targets(np.r_[np.ones(10), np.zeros(10), np.ones(10)], px.index)
    base = BT.simulate(tg, px, CAPITAL, BT.Costs())[1]
    stress = BT.simulate(tg, px, CAPITAL, BT.Costs().scaled(2.0))[1]
    assert len(base) == len(stress) == 3
    ratio = (stress["frais_usd"] + stress["glissement_usd"]).iloc[0] / (base["frais_usd"] + base["glissement_usd"]).iloc[0]
    assert ratio == pytest.approx(2.0 / 1.002 * 1.001, rel=1e-9)   # même capital, montant net un peu plus faible


def test_round_trip_without_price_change_loses_only_costs():
    idx = pd.bdate_range("2025-01-02", periods=3)
    px = pd.DataFrame({"open": [100.0] * 3, "close": [100.0] * 3}, index=idx)
    daily, trades = BT.simulate(targets([1, 0, 0], idx), px, CAPITAL, BT.Costs())
    assert len(trades) == 2
    cost = trades["frais_usd"].sum() + trades["glissement_usd"].sum()
    assert daily["valeur"].iloc[-1] == pytest.approx(CAPITAL - cost)
    assert cost == pytest.approx(0.001 * CAPITAL / 1.001 + 0.001 * CAPITAL / 1.001 * 1.0, rel=1e-3)


# --------------------------------------------------------------------------- #
# Calendrier
# --------------------------------------------------------------------------- #
def test_order_is_filled_at_open_of_execution_day():
    px = make_prices(6, seed=2)
    tg = targets([0, 0, 1, 1, 1, 1], px.index)          # décision à la clôture du 2e jour -> exécution le 3e
    daily, trades = BT.simulate(tg, px, CAPITAL, BT.Costs())
    assert trades["date"].iloc[0] == px.index[2]
    assert trades["prix_ouverture"].iloc[0] == pytest.approx(px["open"].iloc[2])
    assert (daily["exposition"].iloc[:2] == 0).all()
    # le jour de l'achat, le gain vient seulement de l'ouverture à la clôture
    q = trades["quantite"].iloc[0]
    assert daily["valeur"].iloc[2] == pytest.approx(daily["liquidites"].iloc[2] + q * px["close"].iloc[2])


def test_signal_dates_follow_forecast_convention():
    """La ligne datée e contient r̂_e calculé à la clôture e-1 : elle pilote l'exécution à l'ouverture de e."""
    idx = pd.bdate_range("2025-01-02", periods=4)
    pred = pd.Series([0.002, -0.002, 0.002, 0.002], index=idx)
    out = S.direction_rule(pred, pd.Series(1.0, index=idx), theta=0.001)
    assert out.index.equals(idx)
    assert list(out["target"]) == [1.0, 0.0, 1.0, 1.0]


def test_cash_earns_risk_free_rate():
    px = make_prices(252, seed=3)
    daily, trades = BT.simulate(targets(np.zeros(252), px.index), px, CAPITAL, BT.Costs(), rf_annual=0.04)
    assert len(trades) == 0
    assert daily["valeur"].iloc[-1] == pytest.approx(CAPITAL * 1.04, rel=1e-9)


# --------------------------------------------------------------------------- #
# Exposition
# --------------------------------------------------------------------------- #
def test_weights_stay_between_zero_and_one_and_cash_never_negative():
    px = make_prices(200, seed=4)
    rng = np.random.default_rng(5)
    daily, _ = BT.simulate(targets(rng.uniform(0, 1, 200), px.index), px, CAPITAL, BT.Costs(), band=0.0)
    assert (daily["exposition"] >= -1e-12).all() and (daily["exposition"] <= 1 + 1e-12).all()
    assert (daily["liquidites"] >= -1e-6).all()


@pytest.mark.parametrize("bad", [1.2, -0.1])
def test_leverage_and_short_selling_are_refused(bad):
    px = make_prices(3)
    with pytest.raises(ValueError):
        BT.simulate(targets([0.5, bad, 0.5], px.index), px, CAPITAL)


def test_rebalance_band_skips_small_resizes():
    px = make_prices(4, seed=6)
    _, trades = BT.simulate(targets([1.0, 0.95, 0.80, 0.0], px.index), px, CAPITAL, BT.Costs(), band=0.10)
    assert list(trades["sens"]) == ["achat", "vente", "vente"]          # 0,95 ignoré ; 0,80 exécuté ; sortie
    assert trades["poids_apres"].iloc[1] == pytest.approx(0.80, abs=1e-9)


def test_risk_size_is_applied_when_invested():
    idx = pd.bdate_range("2025-01-02", periods=3)
    out = S.direction_rule(pd.Series([0.01, 0.01, 0.01], index=idx), pd.Series([0.5, 0.7, 0.9], index=idx), 0.0)
    assert list(out["target"]) == [0.5, 0.7, 0.9]
    raw = S.direction_rule(pd.Series([0.01, 0.01, 0.01], index=idx), pd.Series([0.5, 0.7, 0.9], index=idx), 0.0, use_risk=False)
    assert list(raw["target"]) == [1.0, 1.0, 1.0]


def test_hysteresis_rule():
    idx = pd.bdate_range("2025-01-02", periods=6)
    pred = pd.Series([0.0005, 0.0015, 0.0005, -0.0005, -0.0015, 0.0005], index=idx)
    out = S.direction_rule(pred, pd.Series(1.0, index=idx), theta=0.001)
    # à plat sous le seuil ; achat > θ ; reste investi tant que r̂ ≥ −θ ; vente < −θ
    assert list(out["target"]) == [0, 1, 1, 1, 0, 0]


# --------------------------------------------------------------------------- #
# Absence de leakage
# --------------------------------------------------------------------------- #
def test_future_data_cannot_change_past_decisions_or_values():
    px = make_prices(80, seed=7)
    rng = np.random.default_rng(8)
    pred = pd.Series(rng.normal(0, 0.002, 80), index=px.index)
    cap = pd.Series(rng.uniform(0.5, 1, 80), index=px.index)
    cut = 50
    tg1 = S.direction_rule(pred, cap, 0.0005)
    d1, _ = BT.simulate(tg1, px, CAPITAL, BT.Costs(), rf_annual=0.04, band=0.1)

    pred2, cap2, px2 = pred.copy(), cap.copy(), px.copy()
    pred2.iloc[cut:] = -pred2.iloc[cut:] * 10
    cap2.iloc[cut:] = 0.3
    px2.iloc[cut:] *= 2.0
    tg2 = S.direction_rule(pred2, cap2, 0.0005)
    d2, _ = BT.simulate(tg2, px2, CAPITAL, BT.Costs(), rf_annual=0.04, band=0.1)

    pd.testing.assert_frame_equal(tg1.iloc[:cut], tg2.iloc[:cut])
    pd.testing.assert_frame_equal(d1.iloc[:cut], d2.iloc[:cut])


def test_engine_rejects_execution_dates_without_prices():
    px = make_prices(5)
    late = pd.bdate_range(px.index[-1] + pd.offsets.BDay(1), periods=2)
    with pytest.raises(KeyError):
        BT.simulate(targets([1, 1], late), px, CAPITAL)


# --------------------------------------------------------------------------- #
# Références et statistiques
# --------------------------------------------------------------------------- #
def test_buy_and_hold_matches_hand_calculation():
    px = make_prices(40, seed=9)
    cap = pd.Series(1.0, index=px.index)
    daily, trades = BT.simulate(S.reference_rule("buy_and_hold", cap), px, CAPITAL, BT.Costs())
    expected = CAPITAL / 1.001 / px["open"].iloc[0] * px["close"].iloc[-1]
    assert len(trades) == 1
    assert daily["valeur"].iloc[-1] == pytest.approx(expected)


def test_adjusted_open_uses_close_adjustment_factor():
    ohlc = pd.DataFrame({"open": [10.0], "close": [20.0], "adj_close": [18.0]}, index=[pd.Timestamp("2025-01-02")])
    out = BT.execution_prices(ohlc)
    assert out["open"].iloc[0] == pytest.approx(9.0)
    assert out["close"].iloc[0] == pytest.approx(18.0)


def test_metrics_on_known_series():
    idx = pd.bdate_range("2025-01-02", periods=4)
    daily = pd.DataFrame({"valeur": [110.0, 99.0, 99.0, 121.0], "exposition": 1.0, "couts_cumules": 0.0}, index=idx)
    daily["rendement"] = daily["valeur"].pct_change()
    daily.iloc[0, daily.columns.get_loc("rendement")] = 0.10
    st = BT.metrics(daily, pd.DataFrame(columns=["montant_usd"]), 100.0, 0.0)
    assert st["rendement_total_%"] == pytest.approx(21.0)
    assert st["drawdown_max_%"] == pytest.approx(-10.0)
    assert st["pire_seance_%"] == pytest.approx(-10.0)
    assert st["transactions"] == 0


def test_bootstrap_pvalue_detects_strong_and_null_effects():
    rng = np.random.default_rng(10)
    assert BT.block_bootstrap_pvalue(rng.normal(0.01, 0.01, 500), seed=1) < 0.01
    assert BT.block_bootstrap_pvalue(rng.normal(0.0, 0.01, 500), seed=1) > 0.05


def test_unknown_reference_is_refused():
    with pytest.raises(ValueError):
        S.reference_rule("short_only", pd.Series([1.0]))


# --------------------------------------------------------------------------- #
# Données réelles (snapshot gelé, sans réseau)
# --------------------------------------------------------------------------- #
def test_real_snapshot_execution_prices_are_consistent():
    snap = load_snapshot(ROOT / "data" / "snapshots" / "XLV_SPY_1d_20261116.csv")
    px = BT.execution_prices(get_ticker(snap, "XLV"))
    assert px.notna().all().all()
    assert (px["open"] > 0).all()
    # écart d'ouverture raisonnable : l'ajustement ne crée pas de saut artificiel
    gap = np.log(px["open"] / px["close"].shift()).dropna()
    assert gap.abs().max() < 0.15
