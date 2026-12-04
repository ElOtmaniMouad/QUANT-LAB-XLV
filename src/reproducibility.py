"""Livrable D09 — vérification de la reproductibilité des résultats (binôme B05 · XLV).

Deux niveaux de vérification, sans réseau :

  1. Contrôles d'intégrité (quelques secondes) : empreinte SHA-256 de chaque snapshot, snapshot unique
     fixé dans toutes les configurations, provenance des sélections gelées D03–D06, empreintes de la
     stratégie gelée enregistrées par le paper trading D08, état Git de ``reports/``.
  2. Ré-exécution complète (quelques minutes) : le projet (src/, configs/, data/snapshots/, reports/) est
     copié dans un dossier temporaire, les pipelines D02 → D03 → D04 → D05 → D06 → D08 y sont relancés
     dans l'ordre, puis chaque fichier régénéré est comparé au fichier officiel de ``reports/``.
     Les fichiers officiels ne sont JAMAIS réécrits par la vérification.

Règles de comparaison :
  * identique         : même contenu octet pour octet ;
  * équivalent        : seuls diffèrent des temps de calcul, des horodatages, ou le dernier chiffre affiché
                        d'un nombre (écart ≤ 1 unité de la dernière décimale écrite) ;
  * figure différente : PNG dont les pixels diffèrent (polices, version de matplotlib) — avertissement ;
  * écart / absent    : résultat non reproduit — échec.

Lancement :  ``python -m src.reproducibility``          (intégrité + ré-exécution complète)
             ``python -m src.reproducibility --quick``  (intégrité seulement, n'écrit aucun fichier)
Sorties    :  reports/d09_verification.csv, reports/d09_integrite.csv, reports/d09_environnement.json,
              reports/d09_reproductibilite.md
"""
from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from importlib import metadata
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import yaml

from src.data import ROOT, read_manifest, sha256_file

REPORTS = ROOT / "reports"
SNAPSHOTS = ROOT / "data" / "snapshots"

#: Étapes ré-exécutées, dans l'ordre de la chaîne (chaque étape lit les sorties des précédentes).
STEPS: list[tuple[str, str, list[str]]] = [
    ("D02", "Audit des données", ["-m", "src.quality"]),
    ("D03", "Économétrie", ["-m", "src.econometrics", "-q"]),
    ("D04", "Risque", ["-m", "src.risk_management", "-q"]),
    ("D05", "ML / DL", ["-m", "src.ml_pipeline"]),
    ("D06", "Stratégie et backtest", ["-m", "src.strategy_pipeline"]),
    ("D08", "Paper trading (relance idempotente)", ["-m", "src.paper"]),
]

#: Configurations qui doivent toutes fixer le même snapshot.
PINNED_CONFIGS = ("data.yaml", "models.yaml", "risk.yaml", "ml.yaml", "strategy.yaml")

#: Colonnes, en-têtes, clés et lignes qui mesurent un temps de calcul ou une date d'exécution.
TIMING = re.compile(r"seconde|ms_par|dur[ée]e|elapsed|_utc$|frozen_at|mis_a_jour", re.IGNORECASE)
MD_VOLATILE_LINE = re.compile(r"Durée d'exécution|\(UTC\)")
NUMBER = re.compile(r"\d+(?:[.,]\d+)?(?:e[-+]?\d+)?", re.IGNORECASE)

OK_STATUSES = {"identique", "équivalent", "figure différente"}


# --------------------------------------------------------------------------- #
# Comparaison de fichiers
# --------------------------------------------------------------------------- #
def _decimals(token: str) -> int:
    m = re.search(r"[.,](\d+)", token)
    return len(m.group(1)) if m else 0


def numbers_close(a: str, b: str) -> bool:
    """Deux nombres écrits sont égaux à la précision affichée près (± 1 unité de la dernière décimale)."""
    if a == b:
        return True
    try:
        x, y = float(a.replace(",", ".")), float(b.replace(",", "."))
    except ValueError:
        return False
    if np.isnan(x) and np.isnan(y):
        return True
    if "e" in a.lower() or "e" in b.lower():
        return bool(np.isclose(x, y, rtol=1e-6, atol=0.0))
    tol = 1.01 * 10.0 ** (-max(_decimals(a), _decimals(b)))
    return abs(x - y) <= tol + 1e-9 * max(abs(x), abs(y))


def compare_csv(ref: Path, new: Path) -> tuple[str, str]:
    a = pd.read_csv(ref, dtype=str, keep_default_na=False)
    b = pd.read_csv(new, dtype=str, keep_default_na=False)
    if list(a.columns) != list(b.columns):
        return "écart", f"colonnes différentes : {sorted(set(a.columns) ^ set(b.columns))}"
    if a.shape != b.shape:
        return "écart", f"{a.shape[0]} lignes officielles, {b.shape[0]} régénérées"
    skipped = [c for c in a.columns if TIMING.search(str(c))]
    rounded, bad = 0, []
    for col in a.columns:
        if col in skipped:
            continue
        for i, (x, y) in enumerate(zip(a[col], b[col])):
            if x == y:
                continue
            if numbers_close(x, y):
                rounded += 1
            else:
                bad.append(f"{col}[ligne {i + 2}] : {x} ≠ {y}")
    if bad:
        return "écart", f"{len(bad)} cellule(s) différente(s), ex. {bad[0]}"
    notes = []
    if skipped:
        notes.append(f"temps ignorés : {', '.join(skipped)}")
    if rounded:
        notes.append(f"{rounded} arrondi(s) au dernier chiffre")
    return "équivalent", "; ".join(notes) or "mise en forme seulement"


def _json_diff(a, b, path: str = "") -> list[str]:
    if isinstance(a, dict) and isinstance(b, dict):
        out = []
        for k in sorted(set(a) | set(b)):
            if TIMING.search(k):
                continue
            if k not in a or k not in b:
                out.append(f"{path}/{k} présent d'un seul côté")
            else:
                out += _json_diff(a[k], b[k], f"{path}/{k}")
        return out
    if isinstance(a, list) and isinstance(b, list):
        if len(a) != len(b):
            return [f"{path} : longueurs {len(a)} ≠ {len(b)}"]
        return [d for i, (x, y) in enumerate(zip(a, b)) for d in _json_diff(x, y, f"{path}[{i}]")]
    if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(a, bool):
        return [] if np.isclose(a, b, rtol=1e-7, atol=1e-10, equal_nan=True) else [f"{path} : {a} ≠ {b}"]
    return [] if a == b else [f"{path} : {a!r} ≠ {b!r}"]


def compare_json(ref: Path, new: Path) -> tuple[str, str]:
    diff = _json_diff(json.loads(ref.read_text(encoding="utf-8")), json.loads(new.read_text(encoding="utf-8")))
    if diff:
        return "écart", f"{len(diff)} valeur(s) différente(s), ex. {diff[0]}"
    return "équivalent", "seuls les horodatages ou temps de calcul diffèrent"


def compare_markdown(ref: Path, new: Path) -> tuple[str, str]:
    la = ref.read_text(encoding="utf-8").splitlines()
    lb = new.read_text(encoding="utf-8").splitlines()
    if len(la) != len(lb):
        return "écart", f"{len(la)} lignes officielles, {len(lb)} régénérées"
    headers: list[str] = []
    timing, rounded, bad = 0, 0, []
    for i, (x, y) in enumerate(zip(la, lb)):
        nxt = la[i + 1] if i + 1 < len(la) else ""
        if x.startswith("|") and re.match(r"^\|[-|: ]+\|$", nxt.strip()):
            headers = [h.strip() for h in x.strip().strip("|").split("|")]
        elif not x.startswith("|"):
            headers = []
        if x == y:
            continue
        if MD_VOLATILE_LINE.search(x) and NUMBER.sub("#", x) == NUMBER.sub("#", y):
            timing += 1
            continue
        if x.startswith("|") and headers:
            ca = [c.strip() for c in x.strip().strip("|").split("|")]
            cb = [c.strip() for c in y.strip().strip("|").split("|")]
            if len(ca) == len(cb) == len(headers):
                cells_ok, cell_timing = True, False
                for h, p, q in zip(headers, ca, cb):
                    if p == q:
                        continue
                    if TIMING.search(h) and NUMBER.sub("#", p) == NUMBER.sub("#", q):
                        cell_timing = True
                    elif NUMBER.sub("#", p) == NUMBER.sub("#", q) and \
                            all(numbers_close(u, v) for u, v in zip(NUMBER.findall(p), NUMBER.findall(q))):
                        rounded += 1
                    else:
                        cells_ok = False
                if cells_ok:
                    timing += int(cell_timing)
                    continue
        na, nb = NUMBER.findall(x), NUMBER.findall(y)
        if NUMBER.sub("#", x) == NUMBER.sub("#", y) and all(numbers_close(u, v) for u, v in zip(na, nb)):
            rounded += 1
            continue
        bad.append(f"ligne {i + 1} : « {x[:80]} » ≠ « {y[:80]} »")
    if bad:
        return "écart", f"{len(bad)} ligne(s) différente(s), ex. {bad[0]}"
    notes = []
    if timing:
        notes.append(f"{timing} ligne(s) de temps de calcul ignorée(s)")
    if rounded:
        notes.append(f"{rounded} arrondi(s) au dernier chiffre")
    return "équivalent", "; ".join(notes) or "mise en forme seulement"


def compare_png(ref: Path, new: Path) -> tuple[str, str]:
    import matplotlib.image as mpimg

    a, b = mpimg.imread(ref), mpimg.imread(new)
    if a.shape != b.shape:
        return "figure différente", f"dimensions {a.shape} ≠ {b.shape}"
    diff = float(np.abs(a.astype(float) - b.astype(float)).max())
    if diff == 0.0:
        return "équivalent", "pixels identiques (métadonnées PNG différentes)"
    share = float((np.abs(a - b).max(axis=-1) > 0).mean()) if a.ndim == 3 else float((a != b).mean())
    return "figure différente", f"{100 * share:.2f} % des pixels diffèrent"


COMPARATORS: dict[str, Callable[[Path, Path], tuple[str, str]]] = {
    ".csv": compare_csv, ".json": compare_json, ".md": compare_markdown, ".png": compare_png,
}


def compare_file(ref: Path, new: Path) -> tuple[str, str]:
    """Compare un fichier officiel et sa version régénérée ; renvoie (statut, détail)."""
    if not new.exists():
        return "absent", "fichier non régénéré"
    if ref.read_bytes() == new.read_bytes():
        return "identique", ""
    comparator = COMPARATORS.get(ref.suffix.lower())
    if comparator is None:
        return "écart", "contenu différent (format non comparé finement)"
    return comparator(ref, new)


# --------------------------------------------------------------------------- #
# Contrôles d'intégrité (sans ré-exécution)
# --------------------------------------------------------------------------- #
def _yaml(name: str) -> dict:
    return yaml.safe_load((ROOT / "configs" / name).read_text(encoding="utf-8"))


def _json_file(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.rstrip()
    except (OSError, subprocess.CalledProcessError):
        return ""


def integrity_checks() -> pd.DataFrame:
    rows: list[dict] = []

    def add(name: str, ok: bool, detail: str, blocking: bool = True) -> None:
        rows.append({"controle": name, "statut": "OK" if ok else ("ECHEC" if blocking else "AVERTISSEMENT"),
                     "detail": detail})

    # 1. Snapshots : empreinte SHA-256 = manifeste
    for csv in sorted(SNAPSHOTS.glob("*.csv")):
        man = csv.with_suffix(".json")
        if not man.exists():
            add(f"snapshot {csv.name}", False, "manifeste JSON absent")
            continue
        expected, actual = read_manifest(csv)["sha256"], sha256_file(csv)
        add(f"snapshot {csv.name}", expected == actual, f"SHA-256 {actual[:16]}…"
            + ("" if expected == actual else f" ≠ manifeste {expected[:16]}…"))

    # 2. Un seul snapshot figé dans toutes les configurations
    pins = {name: _yaml(name).get("snapshot") for name in PINNED_CONFIGS}
    frozen = pins.get("data.yaml")
    add("snapshot fixé dans chaque configuration", all(pins.values()) and len(set(pins.values())) == 1,
        ", ".join(f"{k}={v}" for k, v in pins.items()))
    frozen_sha = read_manifest(SNAPSHOTS / frozen)["sha256"] if frozen and (SNAPSHOTS / frozen).exists() else None

    # 3. Provenance des résultats gelés D02–D06
    audit = (REPORTS / "d02_data_audit.md").read_text(encoding="utf-8") if (REPORTS / "d02_data_audit.md").exists() else ""
    add("D02 : audit réalisé sur le snapshot figé", bool(frozen_sha) and frozen_sha in audit,
        f"rapport d02_data_audit.md {'contient' if frozen_sha and frozen_sha in audit else 'ne contient pas'} l'empreinte du snapshot figé")
    for k in ("d03", "d04", "d05", "d06"):
        path = REPORTS / f"{k}_selection.json"
        if not path.exists():
            add(f"{k.upper()} : sélection gelée", False, "fichier absent")
            continue
        sel = _json_file(path)
        ok = sel.get("snapshot") == frozen and sel.get("snapshot_sha256") == frozen_sha
        add(f"{k.upper()} : sélection produite sur le snapshot figé", ok,
            f"{sel.get('snapshot')} (gel {sel.get('frozen_at_utc')})")

    # 4. Stratégie gelée du paper trading (D08)
    state_path = REPORTS / "d08_etat_portefeuille.json"
    if state_path.exists():
        prints = _json_file(state_path).get("empreintes", {})
        changed = [f for f, h in prints.items() if not (ROOT / f).exists() or sha256_file(ROOT / f) != h]
        add("D08 : empreintes de la stratégie gelée", not changed,
            "fichiers identiques à ceux enregistrés au début du paper trading" if not changed
            else "modifié(s) depuis le début du paper trading : " + ", ".join(changed))

    # 5. reports/ identique au dernier commit
    dirty = [line[3:] for line in git("status", "--porcelain", "--", "reports").splitlines()
             if line[:2].strip() in {"M", "D"}]
    add("reports/ identique au dernier commit", not dirty,
        "aucun fichier officiel modifié localement" if not dirty
        else f"{len(dirty)} fichier(s) modifié(s) localement, ex. {dirty[0]}", blocking=False)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Environnement
# --------------------------------------------------------------------------- #
def _requirements() -> list[str]:
    names = []
    for line in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = line.split("#")[0].strip()
        if line:
            names.append(re.split(r"[<>=!~\[ ]", line, maxsplit=1)[0])
    return names


def environment() -> dict:
    packages = {}
    for name in _requirements():
        try:
            packages[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            packages[name] = None
    return {
        "genere_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "python": platform.python_version(),
        "implementation": platform.python_implementation(),
        "systeme": f"{platform.system()} {platform.release()} ({platform.machine()})",
        "commit": git("rev-parse", "HEAD") or None,
        "branche": git("rev-parse", "--abbrev-ref", "HEAD") or None,
        "modifications_locales": bool(git("status", "--porcelain")),
        "paquets": packages,
    }


# --------------------------------------------------------------------------- #
# Ré-exécution dans une copie du projet
# --------------------------------------------------------------------------- #
def make_sandbox(dest: Path) -> Path:
    ignore = shutil.ignore_patterns("__pycache__", "*.pyc")
    for sub in ("src", "configs", "reports"):
        shutil.copytree(ROOT / sub, dest / sub, ignore=ignore)
    shutil.copytree(SNAPSHOTS, dest / "data" / "snapshots")
    return dest


def official_outputs(prefix: str) -> list[Path]:
    """Fichiers officiels d'un livrable (rapports et figures), chemins relatifs à reports/."""
    files = sorted(p.relative_to(REPORTS) for p in REPORTS.glob(f"{prefix}*") if p.is_file())
    files += sorted(p.relative_to(REPORTS) for p in (REPORTS / "figures").glob(f"{prefix}*") if p.is_file())
    return files


def run_steps(sandbox: Path, steps: list[str], log: Callable[[str], None]) -> pd.DataFrame:
    env = {**os.environ, "PYTHONHASHSEED": "0", "MPLBACKEND": "Agg", "PYTHONDONTWRITEBYTECODE": "1"}
    rows = []
    for key, label, args in STEPS:
        if key not in steps:
            continue
        cmd = [sys.executable, *args]
        if key == "D08":                      # même snapshot que la dernière exécution officielle
            state = _json_file(REPORTS / "d08_etat_portefeuille.json")
            cmd += ["--snapshot", str(sandbox / "data" / "snapshots" / state["snapshot"])]
        log(f"[{key}] {label} : python {' '.join(args)}")
        t0 = time.time()
        proc = subprocess.run(cmd, cwd=sandbox, env=env, capture_output=True, text=True)
        seconds = time.time() - t0
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-1:] if proc.returncode else []
        for rel in official_outputs(key.lower() + "_"):
            if proc.returncode:
                status, detail = "écart", f"le pipeline a échoué : {tail[0] if tail else proc.returncode}"
            else:
                status, detail = compare_file(REPORTS / rel, sandbox / "reports" / rel)
            rows.append({"livrable": key, "fichier": f"reports/{rel.as_posix()}", "statut": status,
                         "detail": detail, "secondes_pipeline": round(seconds, 1)})
        log(f"[{key}] terminé en {seconds:.0f} s" + (f" — ÉCHEC : {tail[0] if tail else ''}" if proc.returncode else ""))
    return pd.DataFrame(rows, columns=["livrable", "fichier", "statut", "detail", "secondes_pipeline"])


# --------------------------------------------------------------------------- #
# Rapport
# --------------------------------------------------------------------------- #
def _md_table(df: pd.DataFrame) -> str:
    if df.empty:
        return "_(aucune ligne)_"
    cols = list(df.columns)
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in df.iterrows():
        lines.append("| " + " | ".join(str(r[c]).replace("|", "/").replace("\n", " ") for c in cols) + " |")
    return "\n".join(lines)


def write_report(checks: pd.DataFrame, verif: Optional[pd.DataFrame], env: dict, path: Path) -> Path:
    n_fail = int((checks["statut"] == "ECHEC").sum())
    L = ["# D09 — Tests et reproductibilité", "",
         "> Fichier généré par `python -m src.reproducibility`. Ne pas modifier à la main : relancer la commande.", "",
         "## 1. Environnement", "",
         f"- Python {env['python']} ({env['implementation']}), {env['systeme']}",
         f"- Code : commit `{(env['commit'] or '?')[:10]}` sur la branche `{env['branche']}`"
         + (" — **modifications locales non commitées**" if env["modifications_locales"] else ""),
         "- Versions exactes : `requirements-lock.txt` ; versions des dépendances directes : `reports/d09_environnement.json`.", "",
         _md_table(pd.DataFrame({"paquet": list(env["paquets"]), "version": list(env["paquets"].values())})), "",
         "## 2. Contrôles d'intégrité", "",
         "Sans ré-exécution : empreintes des snapshots, snapshot unique, provenance des sélections gelées, "
         "empreintes de la stratégie gelée du paper trading.", "",
         _md_table(checks), ""]
    L += ["## 3. Ré-exécution complète", ""]
    if verif is None:
        L += ["_Non lancée (option `--quick`)._", ""]
        verdict_ok = n_fail == 0
    else:
        bad = verif[~verif["statut"].isin(OK_STATUSES)]
        summary = (verif.groupby(["livrable", "statut"]).size().unstack(fill_value=0).reset_index())
        secs = verif.groupby("livrable")["secondes_pipeline"].first()
        summary.insert(1, "secondes", summary["livrable"].map(secs))
        L += ["Le projet est copié dans un dossier temporaire ; les pipelines y sont relancés dans l'ordre de la chaîne "
              "(D02 → D03 → D04 → D05 → D06 → D08), chacun lisant les sorties régénérées des précédents. Chaque fichier "
              "régénéré est comparé au fichier officiel de `reports/`, qui n'est jamais réécrit.", "",
              "- **identique** : même contenu octet pour octet ;",
              "- **équivalent** : seuls diffèrent des temps de calcul, des horodatages ou le dernier chiffre affiché ;",
              "- **figure différente** : pixels différents (polices, version de matplotlib) — avertissement, non bloquant ;",
              "- **écart** / **absent** : résultat non reproduit.", "",
              _md_table(summary), "",
              "Détail fichier par fichier : `reports/d09_verification.csv`.", ""]
        if len(bad):
            L += ["### Fichiers non reproduits", "", _md_table(bad[["livrable", "fichier", "statut", "detail"]]), ""]
        verdict_ok = n_fail == 0 and bad.empty
    L += ["## 4. Verdict", "",
          ("**Résultats reproduits** : aucun contrôle bloquant, aucun écart." if verdict_ok
           else "**Reproductibilité non démontrée** : voir les lignes ECHEC / écart ci-dessus."), ""]
    path.write_text("\n".join(L), encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def run(quick: bool = False, steps: Optional[list[str]] = None, keep: bool = False, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    REPORTS.mkdir(exist_ok=True)
    env = environment()
    checks = integrity_checks()
    log(checks.to_string(index=False, max_colwidth=80))
    verif = None
    if quick:                     # lecture seule : le rapport officiel de la vérification complète est conservé
        ok = not (checks["statut"] == "ECHEC").any()
        log(f"\nVerdict (intégrité seulement) : {'OK' if ok else 'ÉCHEC'} — aucun fichier écrit")
        return {"ok": ok, "checks": checks, "verification": None, "environment": env}
    (REPORTS / "d09_environnement.json").write_text(json.dumps(env, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    checks.to_csv(REPORTS / "d09_integrite.csv", index=False)
    steps = steps or [k for k, _, _ in STEPS]
    tmp = Path(tempfile.mkdtemp(prefix="quantlab_d09_"))
    try:
        log(f"\nCopie du projet dans {tmp}")
        verif = run_steps(make_sandbox(tmp / "projet"), steps, log)
    finally:
        if keep:
            log(f"Copie conservée : {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)
    verif.to_csv(REPORTS / "d09_verification.csv", index=False)
    log("\n" + verif.groupby(["livrable", "statut"]).size().to_string())
    report = write_report(checks, verif, env, REPORTS / "d09_reproductibilite.md")
    ok = not (checks["statut"] == "ECHEC").any() and (verif is None or verif["statut"].isin(OK_STATUSES).all())
    log(f"\nRapport : {report.relative_to(ROOT)}\nVerdict : {'reproductible' if ok else 'ÉCARTS DÉTECTÉS'}")
    return {"ok": ok, "checks": checks, "verification": verif, "environment": env}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Vérification de la reproductibilité — livrable D09")
    ap.add_argument("--quick", action="store_true", help="contrôles d'intégrité seulement (sans ré-exécution)")
    ap.add_argument("--steps", help="livrables à relancer, ex. D04,D06 (défaut : tous)")
    ap.add_argument("--keep", action="store_true", help="conserver la copie temporaire du projet")
    args = ap.parse_args(argv)
    steps = [s.strip().upper() for s in args.steps.split(",")] if args.steps else None
    return 0 if run(quick=args.quick, steps=steps, keep=args.keep)["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
