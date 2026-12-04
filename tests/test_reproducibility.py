"""Tests du livrable D09 : reproductibilité (snapshot figé, sélections idempotentes, comparateur)."""
from __future__ import annotations

import ast
import json
from pathlib import Path

import pandas as pd
import pytest
import yaml

from src import data as D
from src import reproducibility as R

ROOT = D.ROOT


# --------------------------------------------------------------------------- #
# Un seul snapshot figé, partout
# --------------------------------------------------------------------------- #
def test_every_config_pins_the_same_existing_snapshot():
    pins = {n: yaml.safe_load((ROOT / "configs" / n).read_text(encoding="utf-8")).get("snapshot")
            for n in R.PINNED_CONFIGS}
    assert all(pins.values()), pins
    assert len(set(pins.values())) == 1, pins
    snap = ROOT / "data" / "snapshots" / pins["data.yaml"]
    assert snap.exists() and D.sha256_file(snap) == D.read_manifest(snap)["sha256"]
    assert D.frozen_snapshot() == snap


@pytest.mark.parametrize("module", ["quality", "econometrics", "risk_management", "ml_pipeline", "strategy_pipeline"])
def test_frozen_pipelines_never_use_the_latest_snapshot(module):
    """Les résultats gelés ne dépendent pas des snapshots collectés ensuite (D08 en ajoute un par séance)."""
    tree = ast.parse((ROOT / "src" / f"{module}.py").read_text(encoding="utf-8"))
    calls = [n.func.id if isinstance(n.func, ast.Name) else getattr(n.func, "attr", "")
             for n in ast.walk(tree) if isinstance(n, ast.Call)]
    assert "latest_snapshot" not in calls


# --------------------------------------------------------------------------- #
# Sélections gelées : relance idempotente
# --------------------------------------------------------------------------- #
def test_rerun_with_same_selection_keeps_the_original_freeze_date(tmp_path):
    path = tmp_path / "sel.json"
    first = {"frozen_at_utc": "2026-11-22T23:36:43Z", "snapshot": "s.csv", "theta": {"a": 0.001}, "n": [1, 2]}
    D.write_frozen_selection(path, first)
    before = path.read_bytes()
    D.write_frozen_selection(path, {**first, "frozen_at_utc": "2026-12-04T10:00:00Z"})
    assert path.read_bytes() == before                      # même contenu => fichier identique (empreinte D08 stable)


def test_changed_selection_gets_a_new_freeze_date(tmp_path):
    path = tmp_path / "sel.json"
    D.write_frozen_selection(path, {"frozen_at_utc": "2026-11-22T23:36:43Z", "theta": 0.001})
    D.write_frozen_selection(path, {"frozen_at_utc": "2026-12-04T10:00:00Z", "theta": 0.0005}, trailing_newline=False)
    out = json.loads(path.read_text(encoding="utf-8"))
    assert out == {"frozen_at_utc": "2026-12-04T10:00:00Z", "theta": 0.0005}
    assert not path.read_text(encoding="utf-8").endswith("\n")


@pytest.mark.parametrize("name", ["d03", "d04", "d05", "d06"])
def test_rewriting_official_selection_is_byte_identical(name, tmp_path):
    src = ROOT / "reports" / f"{name}_selection.json"
    dst = tmp_path / src.name
    dst.write_bytes(src.read_bytes())
    sel = json.loads(src.read_text(encoding="utf-8"))
    D.write_frozen_selection(dst, {**sel, "frozen_at_utc": "2099-01-01T00:00:00Z"},
                             trailing_newline=src.read_text(encoding="utf-8").endswith("\n"))
    assert dst.read_bytes() == src.read_bytes()


# --------------------------------------------------------------------------- #
# Comparateur de la vérification
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("a,b,ok", [
    ("0.709772", "0.709772", True), ("0.709772", "0.709773", True), ("0.709772", "0.709775", False),
    ("16,2", "16,3", True), ("16,2", "16,4", False), ("1.2e-05", "1.2000001e-05", True), ("abc", "abd", False),
])
def test_numbers_close_tolerates_only_the_last_displayed_digit(a, b, ok):
    assert R.numbers_close(a, b) is ok


def _write(path: Path, text: str) -> Path:
    path.write_text(text, encoding="utf-8")
    return path


def test_csv_comparison_ignores_timings_but_catches_results(tmp_path):
    ref = _write(tmp_path / "a.csv", "modele,rmse,secondes\nRidge,0.709772,0.0122\n")
    same = _write(tmp_path / "b.csv", "modele,rmse,secondes\nRidge,0.709773,9.9\n")
    diff = _write(tmp_path / "c.csv", "modele,rmse,secondes\nRidge,0.710000,0.0122\n")
    assert R.compare_file(ref, same)[0] == "équivalent"
    assert R.compare_file(ref, diff)[0] == "écart"
    assert R.compare_file(ref, tmp_path / "absent.csv")[0] == "absent"


def test_json_comparison_ignores_freeze_timestamp_only(tmp_path):
    ref = _write(tmp_path / "a.json", '{"frozen_at_utc": "2026-11-22T00:00:00Z", "theta": 0.001}')
    same = _write(tmp_path / "b.json", '{"frozen_at_utc": "2026-12-04T00:00:00Z", "theta": 0.001}')
    diff = _write(tmp_path / "c.json", '{"frozen_at_utc": "2026-11-22T00:00:00Z", "theta": 0.002}')
    assert R.compare_file(ref, same)[0] == "équivalent"
    assert R.compare_file(ref, diff)[0] == "écart"


def test_markdown_comparison_skips_timing_columns_and_lines(tmp_path):
    ref = _write(tmp_path / "a.md", "| candidat | RMSE | secondes_calcul |\n|---|---|---|\n| Ridge | 0.7098 | 0.0117 |\n\n"
                                     "_Durée d'exécution : 113 s._\nSharpe 0,62\n")
    same = _write(tmp_path / "b.md", "| candidat | RMSE | secondes_calcul |\n|---|---|---|\n| Ridge | 0.7098 | 0.0171 |\n\n"
                                      "_Durée d'exécution : 98 s._\nSharpe 0,62\n")
    diff = _write(tmp_path / "c.md", "| candidat | RMSE | secondes_calcul |\n|---|---|---|\n| Ridge | 0.7200 | 0.0117 |\n\n"
                                      "_Durée d'exécution : 113 s._\nSharpe 0,62\n")
    text = _write(tmp_path / "d.md", "| candidat | RMSE | secondes_calcul |\n|---|---|---|\n| Ridge | 0.7098 | 0.0117 |\n\n"
                                      "_Durée d'exécution : 113 s._\nSharpe 0,91\n")
    assert R.compare_file(ref, same)[0] == "équivalent"
    assert R.compare_file(ref, diff)[0] == "écart"
    assert R.compare_file(ref, text)[0] == "écart"


def test_integrity_checks_cover_every_frozen_deliverable():
    checks = R.integrity_checks()
    names = " ".join(checks["controle"])
    for key in ("D02", "D03", "D04", "D05", "D06", "D08", "snapshot fixé"):
        assert key in names
    snaps = checks[checks["controle"].str.startswith("snapshot XLV")]
    assert len(snaps) == len(list((ROOT / "data" / "snapshots").glob("*.csv")))
    assert (snaps["statut"] == "OK").all()                  # aucun snapshot altéré


def test_environment_lists_every_direct_requirement():
    env = R.environment()
    assert set(env["paquets"]) == set(R._requirements())
    assert all(v is not None for v in env["paquets"].values()), env["paquets"]


def test_lock_file_matches_the_installed_environment():
    lock = ROOT / "requirements-lock.txt"
    pins = dict(line.split("==", 1) for line in lock.read_text(encoding="utf-8").splitlines()
                if "==" in line and not line.startswith("#"))
    from importlib import metadata
    for name in R._requirements():
        assert name in pins or name.lower() in {k.lower() for k in pins}, name
        installed = metadata.version(name)
        pinned = next(v for k, v in pins.items() if k.lower() == name.lower())
        assert pinned == installed, f"{name} : verrouillé {pinned}, installé {installed}"


def test_sandbox_copies_only_project_inputs(tmp_path):
    box = R.make_sandbox(tmp_path / "p")
    assert (box / "src" / "reproducibility.py").exists()
    assert (box / "configs" / "data.yaml").exists()
    assert sorted(p.name for p in (box / "data" / "snapshots").iterdir()) == \
        sorted(p.name for p in (ROOT / "data" / "snapshots").iterdir())
    assert not list(box.rglob("__pycache__"))
    assert pd.read_csv(box / "reports" / "d06_test_metrics.csv").equals(pd.read_csv(ROOT / "reports" / "d06_test_metrics.csv"))
