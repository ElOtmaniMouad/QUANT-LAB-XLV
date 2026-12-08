"""Routine du soir (src/routine.py) : quand peut-elle tourner, et que lance-t-elle."""
from __future__ import annotations

import json
from datetime import datetime, timezone
from types import SimpleNamespace

import pandas as pd
import pytest

from src import routine as R


def utc(s: str) -> datetime:
    return datetime.fromisoformat(s).replace(tzinfo=timezone.utc)


@pytest.fixture
def snapdir(tmp_path, monkeypatch):
    """Dossier de snapshots isolé contenant XLV_SPY_1d_20261204.csv (données jusqu'au 03/12/2026)."""
    d = tmp_path / "snapshots"
    d.mkdir()

    def add(day: str, last: str) -> None:
        (d / f"XLV_SPY_1d_{day}.csv").write_text("date\n", encoding="utf-8")
        tick = {"last_date": last}
        (d / f"XLV_SPY_1d_{day}.json").write_text(json.dumps({"tickers": {"XLV": tick, "SPY": tick}}),
                                                   encoding="utf-8")

    add("20261204", "2026-12-03")
    journal = tmp_path / "journal.csv"
    journal.write_text("date_seance\n2026-12-02\n2026-12-03\n", encoding="utf-8")
    cfg = SimpleNamespace(snapshot_dir=d)
    monkeypatch.setattr(R, "load_config", lambda: cfg)
    monkeypatch.setattr(R, "JOURNAL", journal)
    return SimpleNamespace(dir=d, add=add)


def test_before_close_nothing_to_do(snapdir):
    s = R.routine_status(utc("2026-12-04T17:30:00"))   # 12 h 30 à New York : séance du 4 non clôturée
    assert not s.can_run
    assert s.expected_session == pd.Timestamp("2026-12-03")
    assert "Rien à faire" in s.message


def test_same_utc_day_blocked_by_existing_snapshot(snapdir):
    s = R.routine_status(utc("2026-12-04T23:30:00"))   # 18 h 30 NY, mais 20261204.csv existe déjà
    assert not s.can_run
    assert s.next_snapshot_name == "XLV_SPY_1d_20261204.csv"
    assert "00 h 00 UTC" in s.message


def test_after_midnight_utc_ready(snapdir):
    s = R.routine_status(utc("2026-12-05T00:30:00"))
    assert s.can_run
    assert s.expected_session == pd.Timestamp("2026-12-04")
    assert s.next_snapshot_name == "XLV_SPY_1d_20261205.csv"
    assert s.n_sessions == 2 and s.last_journal_session == pd.Timestamp("2026-12-03")


def test_weekend_expects_friday(snapdir):
    snapdir.add("20261205", "2026-12-04")
    s = R.routine_status(utc("2026-12-06T15:00:00"))   # dimanche
    assert s.expected_session == pd.Timestamp("2026-12-04")
    assert not s.can_run and "Rien à faire" in s.message


def test_blocked_run_launches_nothing(snapdir, monkeypatch):
    monkeypatch.setattr(R, "routine_status", lambda: SimpleNamespace(can_run=False, message="non"))
    monkeypatch.setattr(R.subprocess, "run", lambda *a, **k: pytest.fail("aucune commande ne doit partir"))
    res = R.run_routine()
    assert not res.ok and res.steps[0].output == "non"


def test_steps_order_and_stop_on_failure(monkeypatch):
    names = [s[0] for s in R.steps()]
    assert names == ["Collecte (nouveau snapshot)", "Audit qualité du snapshot", "Paper trading D08",
                     "Rapport final D10", "Présentation D10"]
    monkeypatch.setattr(R, "routine_status", lambda: SimpleNamespace(can_run=True, message="ok"))
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=1 if "src.paper" in cmd else 0, stdout="", stderr="erreur")

    monkeypatch.setattr(R.subprocess, "run", fake_run)
    res = R.run_routine()
    assert not res.ok
    assert [s.name for s in res.steps] == ["Collecte (nouveau snapshot)", "Audit qualité du snapshot", "Paper trading D08"]
    assert len(calls) == 3


def test_failed_audit_stops_before_paper_trading(monkeypatch):
    """Snapshot en échec d'audit : la séance n'est pas jouée (le journal est en ajout seul)."""
    monkeypatch.setattr(R, "routine_status", lambda: SimpleNamespace(can_run=True, message="ok"))
    calls = []

    def fake_run(cmd, **kw):
        calls.append(cmd)
        return SimpleNamespace(returncode=1 if "--check" in cmd else 0, stdout="2 contrôle(s) bloquant(s)", stderr="")

    monkeypatch.setattr(R.subprocess, "run", fake_run)
    res = R.run_routine()
    assert not res.ok
    assert [s.name for s in res.steps] == ["Collecte (nouveau snapshot)", "Audit qualité du snapshot"]
    assert not any("src.paper" in c for c in calls)


def test_resume_without_collect_ignores_schedule(monkeypatch):
    """--sans-collecte : reprend à l'audit, même si le snapshot du jour existe déjà (status bloquant)."""
    monkeypatch.setattr(R, "routine_status", lambda: SimpleNamespace(can_run=False, message="Rien à faire",
                                                                     latest_snapshot="X.nettoye.csv"))
    calls = []
    monkeypatch.setattr(R.subprocess, "run",
                        lambda cmd, **kw: calls.append(cmd) or SimpleNamespace(returncode=0, stdout="", stderr=""))
    res = R.run_routine(collect=False)
    assert res.ok
    assert res.steps[0].name == "Audit qualité du snapshot"
    assert not any("collect" in c for c in calls)
    assert R.main(["--sans-collecte"]) == 0
