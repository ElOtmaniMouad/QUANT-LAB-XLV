"""Tests du nettoyage (src/clean.py) sur une copie volontairement abîmée du snapshot figé, sans réseau."""
from __future__ import annotations

import dataclasses
import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from src import clean as K
from src.data import frozen_snapshot, load_config, load_snapshot, save_snapshot, sha256_file
from src.quality import FAIL, run_quality_checks

ACQUIRED = datetime(2026, 12, 7, 23, 0, tzinfo=timezone.utc)


@pytest.fixture(scope="module")
def config():
    return load_config()


@pytest.fixture(scope="module")
def clean_df():
    return load_snapshot(frozen_snapshot())


def damage(df: pd.DataFrame) -> pd.DataFrame:
    """Doublon, ligne un samedi, bornes OHLC fausses, prix nul et lignes mélangées."""
    x = df.copy()
    xlv = x.index[x["ticker"] == "XLV"]
    dup = x.loc[[xlv[100]]]                                        # doublon identique
    sat = x.loc[[xlv[200]]].assign(date=pd.Timestamp("2019-06-15"))  # samedi
    x.loc[xlv[300], "high"] = x.loc[xlv[300], "close"] * 0.99         # high < close
    x.loc[xlv[301], "low"] = x.loc[xlv[301], "open"] * 1.01           # low > open
    x = pd.concat([x, dup, sat], ignore_index=True)
    return x.sample(frac=1.0, random_state=0).reset_index(drop=True)  # ordre perdu


def write(df: pd.DataFrame, config, tmp_path):
    cfg = dataclasses.replace(config, snapshot_dir=tmp_path)
    csv, _ = save_snapshot(df, cfg, acquired_at_utc=ACQUIRED)
    return csv


def fails(checks: pd.DataFrame) -> set:
    return set(checks.loc[checks["statut"] == FAIL, "controle"])


def test_damaged_snapshot_fails_then_passes_after_cleaning(clean_df, config):
    bad = damage(clean_df)
    assert {"dates_dupliquees", "dates_triees", "seances_inattendues", "coherence_ohlc"} <= fails(run_quality_checks(bad, config))
    res = K.clean(bad, config)
    assert fails(run_quality_checks(res.data, config)) == set()
    actions = {c["action"] for c in res.corrections}
    assert {"doublons_supprimes", "dates_triees", "hors_seance_supprimees", "bornes_ohlc"} <= actions


def test_cleaning_restores_the_original_rows(clean_df, config):
    """Doublon et samedi retirés, ordre rétabli : hors des 2 lignes OHLC corrigées, on retrouve l'original."""
    bad = damage(clean_df)
    out = K.clean(bad, config).data
    ref = clean_df.sort_values(["ticker", "date"]).reset_index(drop=True)
    assert len(out) == len(ref)
    same = (out[["date", "ticker", "open", "close", "adj_close", "volume"]]
            .equals(ref[["date", "ticker", "open", "close", "adj_close", "volume"]]))
    assert same, "open, close, adj_close et volume ne doivent jamais être modifiés"
    assert (out["high"] >= out[["open", "close"]].max(axis=1)).all()
    assert (out["low"] <= out[["open", "close"]].min(axis=1)).all()


def test_no_price_is_invented(clean_df, config):
    """Séance manquante et clôture manquante : signalées, pas comblées."""
    x = clean_df.copy()
    xlv = x.index[x["ticker"] == "XLV"]
    x = x.drop(index=xlv[500])
    x.loc[xlv[600], "close"] = float("nan")
    res = K.clean(x, config)
    left = fails(run_quality_checks(res.data, config))
    assert {"seances_manquantes", "valeurs_manquantes"} <= left
    assert res.data["close"].isna().sum() == 1
    assert len(res.data) == len(x)


def test_zero_price_becomes_missing(clean_df, config):
    x = clean_df.copy()
    x.loc[x.index[x["ticker"] == "SPY"][50], "open"] = 0.0
    res = K.clean(x, config)
    assert "prix_non_positifs" in {c["action"] for c in res.corrections}
    assert "prix_positifs" not in fails(run_quality_checks(res.data, config))


def test_apply_writes_new_snapshot_and_keeps_original(clean_df, config, tmp_path, capsys):
    path = write(damage(clean_df), config, tmp_path)
    sha_before = sha256_file(path)
    assert K.main(["--snapshot", str(path)]) == 0                 # aperçu : rien d'écrit
    assert not K.cleaned_path(path).exists()

    assert K.main(["--snapshot", str(path), "--apply"]) == 0
    target = K.cleaned_path(path)
    assert target.name == "XLV_SPY_1d_20261207.nettoye.csv"
    assert sha256_file(path) == sha_before, "l'original ne doit pas changer"
    manifest = json.loads(target.with_suffix(".json").read_text(encoding="utf-8"))
    assert manifest["sha256"] == sha256_file(target)
    assert manifest["cleaning"]["derived_from"] == path.name
    assert manifest["cleaning"]["derived_from_sha256"] == sha_before
    assert manifest["cleaning"]["remaining_fail"] == []
    assert load_snapshot(target).shape[0] == clean_df.shape[0]   # empreinte vérifiée au chargement

    with pytest.raises(FileExistsError):                           # jamais écrasé
        K.main(["--snapshot", str(path), "--apply"])


def test_cleaned_snapshot_is_picked_as_latest_and_keeps_routine_naming(tmp_path):
    """Rangé juste après l'original, avant le snapshot du lendemain ; préfixe de nom inchangé."""
    from src.data import latest_snapshot
    for name in ["XLV_SPY_1d_20261207.csv", "XLV_SPY_1d_20261207.nettoye.csv"]:
        (tmp_path / name).write_text("x")
    assert latest_snapshot(tmp_path).name == "XLV_SPY_1d_20261207.nettoye.csv"
    assert latest_snapshot(tmp_path).stem.rsplit("_", 1)[0] == "XLV_SPY_1d"
    (tmp_path / "XLV_SPY_1d_20261208.csv").write_text("x")
    assert latest_snapshot(tmp_path).name == "XLV_SPY_1d_20261208.csv"


def test_clean_snapshot_needs_nothing(clean_df, config):
    res = K.clean(clean_df, config)
    assert res.corrections == []
    assert res.data.reset_index(drop=True).equals(clean_df.sort_values(["ticker", "date"]).reset_index(drop=True))


def test_check_mode_flags_failures_without_writing(clean_df, config, tmp_path, capsys):
    path = write(damage(clean_df), config, tmp_path)
    assert K.main(["--snapshot", str(path), "--check"]) == 1
    out = capsys.readouterr().out
    assert "Séance NON jouée" in out and "python -m src.clean --apply" in out and "--sans-collecte" in out
    assert not K.cleaned_path(path).exists()


def test_check_mode_passes_on_frozen_snapshot():
    assert K.main(["--snapshot", str(frozen_snapshot()), "--check"]) == 0
