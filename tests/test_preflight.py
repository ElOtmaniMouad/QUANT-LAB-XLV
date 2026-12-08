"""Vérification d'avant soutenance (src/preflight.py), sur un petit dépôt Git temporaire, sans réseau."""
from __future__ import annotations

import json
import subprocess
import zipfile

import pandas as pd
import pytest

from src import preflight as F

SNAP = "XLV_SPY_1d_20261207"


def git(root, *args):
    subprocess.run(["git", *args], cwd=root, check=True, capture_output=True)


def write_deck(root, text: str):
    deck = root / "soutenance" / F.DECK.name
    deck.parent.mkdir(exist_ok=True)
    with zipfile.ZipFile(deck, "w") as z:
        z.writestr("ppt/slides/slide1.xml", "<p:sld><a:t>Titre</a:t></p:sld>")
        z.writestr("ppt/slides/slide11.xml", f"<p:sld>{text}</p:sld>")
        z.writestr("ppt/notesSlides/notesSlide11.xml", "<p:notes>5 / 5 dans les notes seulement</p:notes>")


@pytest.fixture
def repo(tmp_path):
    """Dépôt minimal et cohérent : 5 séances, rapport, chiffres clés et présentation à jour, tout commité."""
    root = tmp_path
    (root / "configs").mkdir()
    (root / "configs" / "paper.yaml").write_text("min_sessions: 5\n")
    (root / "reports").mkdir()
    dates = ["2026-12-02", "2026-12-03", "2026-12-04", "2026-12-07", "2026-12-08"]
    pd.DataFrame({"date_seance": dates, "valeur_usd": [1e5] * 4 + [100062.27], "snapshot": f"{SNAP}.csv"}) \
        .to_csv(root / "reports" / "d08_paper_journal.csv", index=False)
    (root / "reports" / "d10_chiffres_cles.json").write_text(json.dumps(
        {"d08": {"seances": 5, "minimum": 5, "derniere_seance": "2026-12-08", "valeur_usd": 100062.27}}))
    (root / "reports" / "d10_rapport_final.md").write_text("- **5 séance(s) officielle(s)** journalisée(s)\n")
    snaps = root / "data" / "snapshots"
    snaps.mkdir(parents=True)
    (snaps / f"{SNAP}.csv").write_text("date,ticker\n")
    from src.data import sha256_file
    (snaps / f"{SNAP}.json").write_text(json.dumps({"sha256": sha256_file(snaps / f"{SNAP}.csv")}))
    write_deck(root, "<a:t>5</a:t><a:t> / </a:t><a:t>5</a:t> <a:t>Valeur : 100 062 USD</a:t>")
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "init")
    return root


def test_consistent_repo_passes_every_static_check(repo):
    for fn in (F.check_git_clean, F.check_cited_snapshots, F.check_snapshot_hashes, F.check_paper_sessions,
               F.check_report_up_to_date, F.check_deck_up_to_date):
        c = fn(repo)
        assert c.status == F.OK, (c.name, c.detail)


def test_modified_file_fails_untracked_file_warns(repo):
    (repo / "notes.txt").write_text("brouillon")
    assert F.check_git_clean(repo).status == F.WARN
    (repo / "configs" / "paper.yaml").write_text("min_sessions: 6\n")
    c = F.check_git_clean(repo)
    assert c.status == F.FAIL and "configs/paper.yaml" in c.detail


def test_cited_but_uncommitted_snapshot_fails(repo):
    """Cas réel : un snapshot cité par le contrôle d'intégrité D09 mais jamais commité."""
    other = "XLV_SPY_1d_20261120"
    (repo / "data" / "snapshots" / f"{other}.csv").write_text("x")
    (repo / "data" / "snapshots" / f"{other}.json").write_text("{}")
    (repo / "reports" / "d09_integrite.csv").write_text(f"controle,statut\nsnapshot {other}.csv,OK\n")
    c = F.check_cited_snapshots(repo)
    assert c.status == F.FAIL and f"{other}.csv non commité" in c.detail and "d09_integrite.csv" in c.detail
    git(repo, "add", "-A")
    assert F.check_cited_snapshots(repo).status == F.OK


def test_cited_missing_snapshot_fails(repo):
    (repo / "reports" / "d09_integrite.csv").write_text("snapshot XLV_SPY_1d_20250101.csv,OK\n")
    assert "absent" in F.check_cited_snapshots(repo).detail


def test_altered_snapshot_fails(repo):
    (repo / "data" / "snapshots" / f"{SNAP}.csv").write_text("date,ticker\n2026-12-08,XLV\n")
    assert F.check_snapshot_hashes(repo).status == F.FAIL


def test_too_few_sessions_fails(repo):
    j = pd.read_csv(repo / "reports" / "d08_paper_journal.csv").iloc[:4]
    j.to_csv(repo / "reports" / "d08_paper_journal.csv", index=False)
    c = F.check_paper_sessions(repo)
    assert c.status == F.FAIL and c.detail == "4/5 séances officielles" and "src.routine" in c.fix


def test_stale_report_fails(repo):
    """Cas réel du 8 décembre : le journal avance, le rapport reste à l'ancienne séance."""
    (repo / "reports" / "d10_chiffres_cles.json").write_text(json.dumps(
        {"d08": {"seances": 2, "minimum": 5, "derniere_seance": "2026-12-03", "valeur_usd": 100031.0}}))
    c = F.check_report_up_to_date(repo)
    assert c.status == F.FAIL and "2 séance(s), journal : 5" in c.detail and c.fix == "python -m src.final_report"


def test_stale_deck_fails_and_notes_do_not_count(repo):
    write_deck(repo, "<a:t>4 / 5</a:t> Valeur : 100 062 USD")
    c = F.check_deck_up_to_date(repo)
    assert c.status == F.FAIL and "5 / 5" in c.detail and "npm run build" in c.fix


def test_crashing_check_is_a_failure_not_a_crash(monkeypatch):
    monkeypatch.setattr(F, "check_git_clean", lambda: (_ for _ in ()).throw(RuntimeError("git absent")))
    for name in ("check_cited_snapshots", "check_snapshot_hashes", "check_paper_sessions", "check_report_up_to_date",
                 "check_deck_up_to_date", "check_app_offline"):
        monkeypatch.setattr(F, name, lambda n=name: F.Check(n, F.OK, "ok"))
    checks = F.run(quick=True)
    assert checks[0].status == F.FAIL and "git absent" in checks[0].detail
    assert len(checks) == 7


def test_verdict_and_exit_code(monkeypatch, capsys):
    monkeypatch.setattr(F, "run", lambda **kw: [F.Check("a", F.OK, "ok"), F.Check("b", F.WARN, "bof")])
    assert F.main(["--rapide"]) == 0
    assert "PRÊT, 1 avertissement(s)" in capsys.readouterr().out
    monkeypatch.setattr(F, "run", lambda **kw: [F.Check("a", F.FAIL, "non", "faire x")])
    assert F.main(["--rapide"]) == 1
    assert "PAS PRÊT (1 échec(s))" in capsys.readouterr().out
