"""Tests du livrable D10 : le rapport final et la présentation reprennent exactement les résultats gelés."""
from __future__ import annotations

import json
import re

import pandas as pd
import pytest

from src import final_report as F

ROOT = F.ROOT


@pytest.fixture(scope="module")
def k():
    return F.collect()


def test_key_figures_match_the_frozen_results(k):
    d05 = pd.read_csv(ROOT / "reports" / "d05_test_metrics.csv").set_index("modele")
    ml = d05.loc[["Ridge", "RandomForest", "GradientBoosting", "MLP"]]
    best = ml["RMSE_%"].idxmin()
    assert k["prevision"]["meilleur_ml"] == best
    f = {m["modele"]: m for m in k["prevision"]["modeles"]}
    assert f[best]["ratio_rw"] == pytest.approx(d05.loc[best, "ratio_RMSE_zero"])

    d06 = pd.read_csv(ROOT / "reports" / "d06_test_metrics.csv").set_index("strategie")
    sel06 = json.loads((ROOT / "reports" / "d06_selection.json").read_text(encoding="utf-8"))
    s = {x["strategie"]: x for x in k["d06"]["strategies"]}
    principal = sel06["principal"]["strategy"]
    assert k["d06"]["principale"] == principal
    assert s[principal]["rendement_pct"] == pytest.approx(d06.loc[principal, "rendement_total_%"])
    assert s["Buy-and-hold"]["drawdown_pct"] == pytest.approx(d06.loc["Buy-and-hold", "drawdown_max_%"])

    var = pd.read_csv(ROOT / "reports" / "d04_test_var.csv")
    chosen = json.loads((ROOT / "reports" / "d04_selection.json").read_text(encoding="utf-8"))["selected_model"]["name"]
    row = var[(var["modele"] == chosen) & (var["niveau"].round(2) == 0.99)].iloc[0]
    got = next(r for r in k["d04"]["var"] if r["modele"] == chosen and round(r["niveau"], 2) == 0.99)
    assert got["exceptions"] == row["exceptions"]

    journal = pd.read_csv(ROOT / "reports" / "d08_paper_journal.csv")
    assert k["d08"]["seances"] == len(journal)


def test_significance_counts_every_model_strategy(k):
    sig = pd.read_csv(ROOT / "reports" / "d06_significativite.csv")
    assert k["d06"]["n_strategies_modeles"] == int(sig["p_Holm"].notna().sum())
    assert set(k["d06"]["significatives_holm"]) == set(sig.loc[sig["p_Holm"] < 0.05, "strategie"])


def test_report_has_every_section_and_no_missing_value(k, tmp_path):
    fig = F.synthesis_figure(k, tmp_path / "fig.png")
    assert fig.stat().st_size > 30_000
    text = F.write_report(k, fig, tmp_path / "rapport.md").read_text(encoding="utf-8")
    for title in ["## Résumé", "## 1. Cadre", "## 2. Données", "## 3. Prévision", "## 4. Risque", "## 5. Stratégie",
                  "## 6. Application", "## 7. Paper trading", "## 8. Tests", "## 9. Limites", "## 10. Conclusion"]:
        assert title in text, title
    assert not re.search(r"\bnan\b|None|\{|\}", text.split("## Annexe")[0])
    assert f"{k['d08']['seances']}/{k['d08']['minimum']}" in text


def test_french_number_format():
    assert F.fr(1234.5, 1) == "1 234,5"
    assert F.fr(-0.0436, 3) == "−0,044"
    assert F.pct(16.236, 1, sign=True) == "+16,2 %"


def test_deck_only_reads_figures_that_exist(k):
    """Chaque chemin ``K.a.b`` lu par la présentation existe dans le JSON des chiffres clés."""
    script = (ROOT / "soutenance" / "build_deck.js").read_text(encoding="utf-8")
    paths = set(re.findall(r"\bK\.([a-z0-9_]+(?:\.[a-z0-9_]+)*)", script))
    assert paths
    for p in paths:
        node = k
        for part in p.split("."):
            if not isinstance(node, dict):      # méthode JavaScript (map, slice…) appelée sur une valeur
                break
            assert isinstance(node, dict) and part in node, f"K.{p} absent de d10_chiffres_cles.json"
            node = node[part]
