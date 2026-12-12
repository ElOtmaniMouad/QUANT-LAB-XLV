"""Vérification d'avant soutenance : le projet est-il prêt à être rendu et présenté ?

Usage :

    python -m src.preflight             # tous les contrôles rapides + la suite de tests (~30 s)
    python -m src.preflight --rapide    # sans la suite de tests (~5 s)
    python -m src.preflight --complet   # + python -m src.reproducibility (~4 min)

Chaque contrôle reprend un point de la liste de docs/livrables/D10_soutenance.md et répond OK, AVERTISSEMENT ou ÉCHEC, avec la raison
et la commande qui corrige. Le script ne modifie rien : il lit le dépôt, lance les tests et l'application en mode
DEMO (hors ligne) dans le même processus de test que pytest.

Code de sortie : 0 si aucun ÉCHEC (« prêt »), 1 sinon.
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import time
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Optional

import pandas as pd
import yaml

from src.data import ROOT, read_manifest, sha256_file

DECK = ROOT / "soutenance" / "QUANT-LAB-XLV_soutenance_D10.pptx"
SNAPSHOT_NAME = re.compile(r"[A-Z]+_[A-Z]+_1d_\d{8}(?:\.nettoye)?\.csv")
OK, WARN, FAIL = "OK", "AVERTISSEMENT", "ÉCHEC"


@dataclass
class Check:
    name: str
    status: str
    detail: str
    fix: str = ""


# --------------------------------------------------------------------------- #
# Outils
# --------------------------------------------------------------------------- #
def _git(*args: str, root: Path = ROOT) -> str:
    return subprocess.run(["git", *args], cwd=root, capture_output=True, text=True, check=True).stdout


def _min_sessions(root: Path = ROOT) -> int:
    return int(yaml.safe_load((root / "configs" / "paper.yaml").read_text(encoding="utf-8")).get("min_sessions", 5))


def _deck_text(path: Path) -> str:
    """Texte de toutes les diapositives (sans les notes), balises XML retirées."""
    with zipfile.ZipFile(path) as z:
        slides = sorted((n for n in z.namelist() if re.fullmatch(r"ppt/slides/slide\d+\.xml", n)),
                        key=lambda n: int(re.search(r"\d+", n.rsplit("/", 1)[1]).group()))
        return "\n".join(re.sub(r"<[^>]+>", " ", z.read(n).decode("utf-8")) for n in slides)


def _fr_int(x: float) -> str:
    """100062.27 → « 100 062 » (format de la présentation et du rapport)."""
    return f"{x:,.0f}".replace(",", " ")


# --------------------------------------------------------------------------- #
# Contrôles
# --------------------------------------------------------------------------- #
def check_git_clean(root: Path = ROOT) -> Check:
    lines = [l for l in _git("status", "--porcelain", root=root).splitlines() if l]
    modified = [l[3:] for l in lines if not l.startswith("??")]
    untracked = [l[3:] for l in lines if l.startswith("??")]
    if modified:
        return Check("Modifications commitées", FAIL, f"{len(modified)} fichier(s) modifié(s) non commité(s) : "
                     + ", ".join(modified[:5]) + (" …" if len(modified) > 5 else ""),
                     "git add … && git commit, puis une PR")
    if untracked:
        return Check("Modifications commitées", WARN, f"tout est commité ; {len(untracked)} fichier(s) non suivi(s) : "
                     + ", ".join(untracked[:4]) + (" …" if len(untracked) > 4 else ""),
                     "commiter ce qui fait partie du rendu, sinon l'ignorer")
    return Check("Modifications commitées", OK, "aucune modification en attente")


def check_cited_snapshots(root: Path = ROOT) -> Check:
    """Chaque snapshot cité dans configs/ ou reports/ existe et est commité (sinon : référence morte sur un clone)."""
    tracked = set(_git("ls-files", "data/snapshots", root=root).split())
    cited: dict[str, set[str]] = {}
    for f in list((root / "configs").glob("*.yaml")) + [p for p in (root / "reports").glob("*") if p.is_file()]:
        if f.suffix not in {".yaml", ".md", ".csv", ".json"}:
            continue
        for name in set(SNAPSHOT_NAME.findall(f.read_text(encoding="utf-8", errors="ignore"))):
            cited.setdefault(name, set()).add(f.name)
    problems = []
    for name, where in sorted(cited.items()):
        for part in (name, name[:-4] + ".json"):
            if f"data/snapshots/{part}" not in tracked:
                state = "absent" if not (root / "data" / "snapshots" / part).exists() else "non commité"
                problems.append(f"{part} {state} (cité par {', '.join(sorted(where))})")
    if problems:
        return Check("Snapshots cités commités", FAIL, " ; ".join(problems),
                     "git add data/snapshots/<fichier>.csv et .json, puis commit")
    return Check("Snapshots cités commités", OK, f"{len(cited)} snapshot(s) cité(s), tous présents et commités")


def check_snapshot_hashes(root: Path = ROOT) -> Check:
    bad = []
    files = sorted((root / "data" / "snapshots").glob("*.csv"))
    for csv in files:
        man = csv.with_suffix(".json")
        if not man.exists():
            bad.append(f"{csv.name} : manifeste absent")
        elif read_manifest(csv)["sha256"] != sha256_file(csv):
            bad.append(f"{csv.name} : SHA-256 différent du manifeste")
    if bad:
        return Check("Empreintes des snapshots", FAIL, " ; ".join(bad), "re-télécharger le snapshot modifié")
    return Check("Empreintes des snapshots", OK, f"{len(files)} snapshot(s), SHA-256 conformes")


def check_paper_sessions(root: Path = ROOT) -> Check:
    path = root / "reports" / "d08_paper_journal.csv"
    j = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["date_seance"])
    need = _min_sessions(root)
    if len(j) < need:
        return Check("Séances de paper trading", FAIL, f"{len(j)}/{need} séances officielles",
                     "routine du soir après la clôture de New York : python -m src.routine")
    return Check("Séances de paper trading", OK, f"{len(j)}/{need} séances, dernière le {j['date_seance'].iloc[-1]}")


def check_report_up_to_date(root: Path = ROOT) -> Check:
    """Chiffres clés et rapport D10 au même point que le journal D08."""
    path = root / "reports" / "d08_paper_journal.csv"
    j = pd.read_csv(path) if path.exists() else pd.DataFrame(columns=["date_seance", "valeur_usd"])
    key = json.loads((root / "reports" / "d10_chiffres_cles.json").read_text(encoding="utf-8"))["d08"]
    last = j["date_seance"].iloc[-1] if len(j) else None
    issues = []
    if key.get("seances") != len(j):
        issues.append(f"chiffres clés : {key.get('seances')} séance(s), journal : {len(j)}")
    if len(j) and key.get("derniere_seance") != last:
        issues.append(f"dernière séance {key.get('derniere_seance')} au lieu de {last}")
    report = (root / "reports" / "d10_rapport_final.md").read_text(encoding="utf-8")
    if f"**{len(j)} séance(s) officielle(s)**" not in report:
        issues.append(f"le rapport n'annonce pas {len(j)} séance(s)")
    if issues:
        return Check("Rapport final à jour", FAIL, " ; ".join(issues), "python -m src.final_report")
    return Check("Rapport final à jour", OK, f"rapport et chiffres clés à {len(j)} séance(s), jusqu'au {last}")


def check_deck_up_to_date(root: Path = ROOT) -> Check:
    deck = root / "soutenance" / DECK.name
    if not deck.exists():
        return Check("Présentation à jour", FAIL, f"{deck.name} absente", "cd soutenance && npm run build")
    key = json.loads((root / "reports" / "d10_chiffres_cles.json").read_text(encoding="utf-8"))["d08"]
    text = re.sub(r"\s+", " ", _deck_text(deck))
    expected = [f"{key['seances']} / {key['minimum']}"]
    if key.get("seances"):
        expected.append(f"{_fr_int(key['valeur_usd'])} USD")
    missing = [e for e in expected if e not in text]
    if missing:
        return Check("Présentation à jour", FAIL, f"la diapositive D08 ne montre pas : {', '.join(missing)}",
                     "python -m src.final_report && cd soutenance && npm run build")
    return Check("Présentation à jour", OK, f"diapositive D08 à {expected[0]} séances")


def check_app_offline() -> Check:
    """Chaque page de l'application s'ouvre sans erreur en mode DEMO (AppTest, sans navigateur ni réseau)."""
    import logging
    from streamlit.testing.v1 import AppTest
    logging.disable(logging.WARNING)                          # « missing ScriptRunContext » : bruit du mode test
    pages = sorted((ROOT / "views").glob("*.py"))
    errors = []
    try:
        for page in pages:
            at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120)
            at.run()
            at.switch_page(str(page.relative_to(ROOT))).run()
            if at.exception:
                errors.append(f"{page.stem} : {at.exception[0].message[:80]}")
    finally:
        logging.disable(logging.NOTSET)
    if errors:
        return Check("Application hors ligne", FAIL, " ; ".join(errors), "streamlit run app.py et lire l'erreur")
    return Check("Application hors ligne", OK, f"{len(pages)} pages ouvertes sans erreur en mode DEMO")


def check_tests() -> Check:
    t0 = time.time()
    p = subprocess.run([sys.executable, "-m", "pytest", "-q", "-p", "no:warnings", "-p", "no:cacheprovider"],
                       cwd=ROOT, capture_output=True, text=True)
    summary = (p.stdout.strip().splitlines() or ["(aucune sortie)"])[-1]
    if p.returncode:
        return Check("Tests automatiques", FAIL, summary, "python -m pytest et corriger")
    return Check("Tests automatiques", OK, f"{summary} ({time.time() - t0:.0f} s)")


def check_reproducibility() -> Check:
    p = subprocess.run([sys.executable, "-m", "src.reproducibility"], cwd=ROOT, capture_output=True, text=True)
    last = (p.stdout.strip().splitlines() or ["(aucune sortie)"])[-1]
    return Check("Reproductibilité complète", OK if p.returncode == 0 else FAIL, last,
                 "" if p.returncode == 0 else "python -m src.reproducibility et lire le rapport D09")


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run(quick: bool = False, full: bool = False,
        on_check: Optional[Callable[[Check], None]] = None) -> list[Check]:
    checks: list[Callable[[], Check]] = [check_git_clean, check_cited_snapshots, check_snapshot_hashes,
                                         check_paper_sessions, check_report_up_to_date, check_deck_up_to_date,
                                         check_app_offline]
    if not quick:
        checks.append(check_tests)
    if full:
        checks.append(check_reproducibility)
    out = []
    for fn in checks:
        try:
            c = fn()
        except Exception as exc:                      # un contrôle qui plante est un échec, pas un crash du script
            c = Check(fn.__name__.replace("check_", ""), FAIL, f"erreur : {exc}")
        out.append(c)
        if on_check:
            on_check(c)
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Vérification d'avant soutenance (liste de contrôle de docs/livrables/D10_soutenance.md)")
    ap.add_argument("--rapide", action="store_true", help="sans la suite de tests")
    ap.add_argument("--complet", action="store_true", help="avec la reproductibilité complète (~4 min)")
    args = ap.parse_args(argv)
    mark = {OK: "✅", WARN: "⚠️ ", FAIL: "❌"}

    def show(c: Check) -> None:
        print(f"{mark[c.status]} {c.name} : {c.detail}")
        if c.fix and c.status != OK:
            print(f"     → {c.fix}")

    print("Vérification d'avant soutenance\n")
    checks = run(quick=args.rapide, full=args.complet, on_check=show)
    n_fail = sum(c.status == FAIL for c in checks)
    n_warn = sum(c.status == WARN for c in checks)
    print("\nVerdict : " + ("PRÊT" if not n_fail else f"PAS PRÊT ({n_fail} échec(s))")
          + (f", {n_warn} avertissement(s)" if n_warn else ""))
    if args.rapide:
        print("Tests non lancés (--rapide).")
    if not args.complet:
        print("Reproductibilité complète non lancée : python -m src.preflight --complet (~4 min).")
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
