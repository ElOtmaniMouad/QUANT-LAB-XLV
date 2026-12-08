"""Routine du soir du paper trading (D08), utilisable depuis l'application ou en ligne de commande.

Lancement :  ``python -m src.routine``  (ou le bouton « Lancer la routine du soir » de l'espace 06 de l'application)

La routine enchaîne, en s'arrêtant à la première erreur :

1. ``python -m src.data collect``   — nouveau snapshot daté (réseau) ;
2. ``python -m src.clean --check``  — audit qualité D02 du nouveau snapshot, en mémoire : au moindre contrôle
   bloquant (FAIL), la routine s'arrête AVANT le paper trading, puisque le journal est en ajout seul ;
3. ``python -m src.paper``          — séance(s) officielle(s) ajoutée(s) au journal D08 ;
4. ``python -m src.final_report``   — rapport final D10 à jour ;
5. ``npm run build`` (soutenance/)  — présentation D10 à jour (étape ignorée si Node.js ou pptxgenjs manque).

Après un arrêt à l'audit : ``python -m src.clean --apply`` (ou une nouvelle collecte), puis
``python -m src.routine --sans-collecte``, qui reprend à l'étape 2 sur le snapshot le plus récent.

``routine_status`` dit avant le lancement si la routine peut tourner : la séance du jour doit être clôturée
(18 h 00 à New York, comme dans ``src.data``) et le nom du nouveau snapshot (date UTC de la collecte) ne doit pas
déjà exister, puisqu'un snapshot gelé n'est jamais écrasé.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Optional

import pandas as pd

from src.data import MARKET_TZ, last_closed_session_date, load_config

ROOT = Path(__file__).resolve().parents[1]
JOURNAL = ROOT / "reports" / "d08_paper_journal.csv"
DECK_DIR = ROOT / "soutenance"


@dataclass
class RoutineStatus:
    can_run: bool
    message: str
    expected_session: pd.Timestamp
    latest_snapshot: Optional[str]
    latest_snapshot_last_date: Optional[pd.Timestamp]
    last_journal_session: Optional[pd.Timestamp]
    n_sessions: int
    next_snapshot_name: str


@dataclass
class StepResult:
    name: str
    command: str
    ok: bool
    skipped: bool = False
    seconds: float = 0.0
    output: str = ""


@dataclass
class RoutineResult:
    ok: bool
    steps: list = field(default_factory=list)


def _snapshot_last_date(csv_path: Path) -> Optional[pd.Timestamp]:
    manifest = csv_path.with_suffix(".json")
    try:
        tickers = json.loads(manifest.read_text(encoding="utf-8"))["tickers"]
        return min(pd.Timestamp(t["last_date"]) for t in tickers.values())
    except (OSError, ValueError, KeyError):
        return None


def routine_status(now_utc: Optional[datetime] = None) -> RoutineStatus:
    """Dit si la routine peut tourner maintenant, et pourquoi."""
    now_utc = now_utc or datetime.now(timezone.utc)
    cfg = load_config()
    closed = last_closed_session_date(now_utc)
    # dernier jour ouvré clôturé (les jours fériés américains ne sont pas connus ici)
    expected = closed if closed.dayofweek < 5 else closed - pd.offsets.BDay(1)
    expected = pd.Timestamp(expected).normalize()

    snaps = sorted(Path(cfg.snapshot_dir).glob("*.csv"))
    latest = snaps[-1] if snaps else None
    latest_last = _snapshot_last_date(latest) if latest else None
    next_name = _next_snapshot_name(now_utc)

    journal = pd.read_csv(JOURNAL, usecols=["date_seance"]) if JOURNAL.exists() else pd.DataFrame(columns=["date_seance"])
    last_session = pd.Timestamp(journal["date_seance"].iloc[-1]) if len(journal) else None

    ny = pd.Timestamp(now_utc).tz_convert(MARKET_TZ)
    if latest_last is not None and latest_last >= expected:
        msg = (f"Rien à faire : le snapshot {latest.name} contient déjà la séance du {expected:%d/%m/%Y}. "
               f"Prochaine routine après 18 h 00 à New York le prochain jour de bourse.")
        can = False
    elif (Path(cfg.snapshot_dir) / next_name).exists():
        msg = (f"Attendre 00 h 00 UTC : le snapshot {next_name} existe déjà et un snapshot gelé n'est jamais écrasé "
               f"(il est {now_utc:%H:%M} UTC, {ny:%H:%M} à New York).")
        can = False
    else:
        msg = f"Prêt : la séance du {expected:%d/%m/%Y} est clôturée et sera collectée dans {next_name}."
        can = True
    return RoutineStatus(can, msg, expected, latest.name if latest else None, latest_last, last_session,
                         len(journal), next_name)


def _next_snapshot_name(now_utc: datetime) -> str:
    """Nom que ``save_snapshot`` donnera au prochain snapshot (date UTC de la collecte)."""
    existing = sorted(load_config().snapshot_dir.glob("*_[0-9]*.csv"))
    prefix = existing[-1].stem.rsplit("_", 1)[0] if existing else "XLV_SPY_1d"
    return f"{prefix}_{now_utc.strftime('%Y%m%d')}.csv"


def _deck_command() -> Optional[tuple[list[str], dict]]:
    """Commande de génération de la présentation, ou None si Node.js / pptxgenjs manquent."""
    node = shutil.which("node")
    if node is None:
        return None
    env = dict(os.environ)
    if (DECK_DIR / "node_modules" / "pptxgenjs").exists():
        return [node, "build_deck.js"], env
    if env.get("NODE_PATH") and any((Path(p) / "pptxgenjs").exists() for p in env["NODE_PATH"].split(os.pathsep)):
        return [node, "build_deck.js"], env
    return None


def steps(collect: bool = True) -> list[tuple[str, list[str], Path, Optional[dict]]]:
    py = sys.executable
    out = [("Collecte (nouveau snapshot)", [py, "-m", "src.data", "collect"], ROOT, None)] if collect else []
    out += [
        ("Audit qualité du snapshot", [py, "-m", "src.clean", "--check"], ROOT, None),
        ("Paper trading D08", [py, "-m", "src.paper"], ROOT, None),
        ("Rapport final D10", [py, "-m", "src.final_report"], ROOT, None),
    ]
    deck = _deck_command()
    out.append(("Présentation D10", deck[0] if deck else [], DECK_DIR, deck[1] if deck else None))
    return out


def run_routine(on_step: Optional[Callable[[StepResult], None]] = None, force: bool = False,
                collect: bool = True) -> RoutineResult:
    """Lance la routine ; ``on_step`` est appelé après chaque étape (affichage en direct).

    ``collect=False`` reprend après un arrêt à l'audit : pas de collecte, donc pas de condition d'horaire.
    """
    status = routine_status()
    if collect and not status.can_run and not force:
        r = StepResult("Vérification", "", ok=False, output=status.message)
        if on_step:
            on_step(r)
        return RoutineResult(False, [r])
    result = RoutineResult(True)
    for name, cmd, cwd, env in steps(collect):
        if not cmd:
            r = StepResult(name, "npm run build", ok=True, skipped=True,
                           output="Node.js ou pptxgenjs absent : lancer `cd soutenance && npm install` une fois.")
        else:
            t0 = time.time()
            p = subprocess.run(cmd, cwd=cwd, env=env, capture_output=True, text=True)
            r = StepResult(name, " ".join(Path(c).name if i == 0 else c for i, c in enumerate(cmd)),
                           ok=p.returncode == 0, seconds=time.time() - t0,
                           output=(p.stdout + ("\n" + p.stderr if p.stderr.strip() else "")).strip())
        result.steps.append(r)
        if on_step:
            on_step(r)
        if not r.ok:
            result.ok = False
            break
    return result


def main(argv: Optional[list[str]] = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="Routine du soir du paper trading D08")
    ap.add_argument("--status", action="store_true", help="affiche seulement si la routine peut tourner")
    ap.add_argument("--sans-collecte", dest="collect", action="store_false",
                    help="reprendre après un arrêt à l'audit : audit, paper trading, rapport, présentation")
    args = ap.parse_args(argv)
    st = routine_status()
    print(st.message if args.collect else f"Reprise sans collecte, sur le snapshot {st.latest_snapshot}.")
    if args.status:
        return 0
    if args.collect and not st.can_run:
        return 1

    def show(r: StepResult) -> None:
        mark = "ignorée" if r.skipped else ("OK" if r.ok else "ÉCHEC")
        print(f"\n=== {r.name} — {mark} ({r.seconds:.0f} s)\n{r.output}")

    return 0 if run_routine(show, collect=args.collect).ok else 1


if __name__ == "__main__":
    sys.exit(main())
