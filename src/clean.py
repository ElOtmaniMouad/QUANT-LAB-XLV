"""Nettoyage d'un snapshot quand l'audit qualité (D02) signale une anomalie bloquante.

Usage :

    python -m src.clean                         # audite le snapshot le plus récent et MONTRE les corrections
    python -m src.clean --apply                 # écrit le snapshot nettoyé
    python -m src.clean --snapshot data/snapshots/XLV_SPY_1d_20261207.csv --apply

Principes :

- **L'original n'est jamais modifié.** Le résultat est un NOUVEAU snapshot ``<nom>.nettoye.csv`` placé à côté, avec
  son manifeste ``.json`` (empreinte SHA-256, snapshot d'origine et son empreinte, liste des corrections). Le nom
  se range juste après l'original : ``latest_snapshot`` (paper trading, application) le prend donc à sa place.
- **Aucun prix n'est inventé.** On ne corrige que ce qui se déduit des données elles-mêmes : ordre des dates,
  doublons, lignes hors séance NYSE, bornes high/low, colonnes d'événements vides. Une séance absente, un prix de
  clôture manquant ou un ajustement incohérent ne se devinent pas : le script les signale et conseille de
  re-télécharger (``python -m src.data collect``).
- **Rien n'est écrit dans reports/** : les audits D02 gelés restent ceux du snapshot figé. Les contrôles sont
  relancés en mémoire, avant et après le nettoyage.

``--check`` (utilisé par la routine du soir) audite seulement : code 1 dès qu'un contrôle bloquant existe, avec
les corrections possibles et la marche à suivre ; rien n'est écrit.

Code de sortie : 0 si plus aucun contrôle bloquant (FAIL) ne reste, 1 sinon.
"""
from __future__ import annotations

import argparse
import json
import sys
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from src.data import (COLUMNS, PRICE_COLUMNS, DataConfig, latest_snapshot, load_config, load_snapshot,
                      read_manifest, sha256_file)
from src.quality import FAIL, nyse_sessions, run_quality_checks

SUFFIX = ".nettoye"

#: Contrôles bloquants que le nettoyage ne sait pas corriger, et ce qu'il faut faire.
ADVICE = {
    "schema": "colonnes de prix absentes : re-télécharger le snapshot",
    "valeurs_manquantes": "prix ou volume manquants : re-télécharger (on n'invente pas de prix)",
    "seances_manquantes": "séances absentes : re-télécharger (on n'invente pas de séance)",
    "volume": "volume négatif : re-télécharger",
    "ajustement_borne": "adj_close > close : ajustement Yahoo incohérent, re-télécharger",
    "ajustement_hors_dividende": "ajustement sans dividende : re-télécharger",
    "synchronisation": "séances présentes pour un seul instrument : re-télécharger",
}


@dataclass
class CleanResult:
    data: pd.DataFrame
    corrections: list[dict] = field(default_factory=list)

    def add(self, action: str, ticker: str, n: int, detail: str) -> None:
        if n:
            self.corrections.append({"action": action, "ticker": ticker, "n": int(n), "detail": detail})


def _dates(idx, limit: int = 6) -> str:
    idx = pd.DatetimeIndex(idx)
    shown = ", ".join(f"{d:%Y-%m-%d}" for d in idx[:limit])
    return shown + (f" … (+{len(idx) - limit})" if len(idx) > limit else "")


# --------------------------------------------------------------------------- #
# Corrections
# --------------------------------------------------------------------------- #
def clean(df: pd.DataFrame, config: DataConfig) -> CleanResult:
    """Applique les corrections sûres, dans un ordre fixe, et les journalise."""
    out = df.copy()
    res = CleanResult(out)
    tol = float(config.quality.get("ohlc_tolerance", 1e-6))

    # 0. Colonnes d'événements absentes ou vides : pas d'événement = 0 (convention de normalize_history)
    for col in ("dividends", "stock_splits"):
        if col not in out:
            out[col] = 0.0
            res.add("colonne_ajoutee", "*", len(out), f"{col} absente : créée à 0")
        elif out[col].isna().any():
            n = int(out[col].isna().sum())
            out[col] = out[col].fillna(0.0)
            res.add("evenements_vides", "*", n, f"{col} vide mis à 0")
    if any(c not in out for c in COLUMNS):
        res.data = out
        return res                                   # schéma de prix incomplet : rien d'autre n'est sûr

    out["date"] = pd.to_datetime(out["date"]).dt.normalize()
    parts = []
    for ticker in config.tickers:
        g = out[out["ticker"] == ticker]

        # 1. Doublons de date : on garde la DERNIÈRE ligne (la plus récente reçue de la source)
        dup = g["date"].duplicated(keep="last")
        if dup.any():
            dup_dates = g.loc[dup, "date"].unique()
            identical = len(g[g["date"].isin(dup_dates)].drop_duplicates(COLUMNS)) == len(dup_dates)
            res.add("doublons_supprimes", ticker, int(dup.sum()),
                    f"{_dates(dup_dates)}" + (" (lignes identiques)" if identical
                                                                 else " (lignes différentes : la dernière est gardée)"))
            g = g[~dup]

        # 2. Ordre chronologique
        if not g["date"].is_monotonic_increasing:
            res.add("dates_triees", ticker, 1, "lignes remises dans l'ordre chronologique")
        g = g.sort_values("date", kind="mergesort")

        # 3. Lignes hors séance NYSE (week-end, jour férié) : supprimées
        if len(g):
            expected = nyse_sessions(g["date"].min(), g["date"].max())
            extra = ~g["date"].isin(expected)
            res.add("hors_seance_supprimees", ticker, int(extra.sum()), _dates(g.loc[extra, "date"]))
            g = g[~extra]

        # 4. Prix nuls ou négatifs : impossibles, remplacés par « manquant » (signalé ensuite par l'audit)
        bad = (g[PRICE_COLUMNS] <= 0)
        if bad.any().any():
            g = g.copy()
            g[PRICE_COLUMNS] = g[PRICE_COLUMNS].mask(bad)
            res.add("prix_non_positifs", ticker, int(bad.any(axis=1).sum()),
                    f"{_dates(g.loc[bad.any(axis=1), 'date'])} : valeurs mises à manquant, à re-télécharger")

        # 5. Bornes OHLC : high = max(open, high, close), low = min(open, low, close)
        ohlc = g[["open", "high", "low", "close"]]
        hi = ohlc.max(axis=1, skipna=True)
        lo = ohlc.min(axis=1, skipna=True)
        fix = ((g["high"] + tol < hi) | (g["low"] - tol > lo)) & ohlc.notna().all(axis=1)
        if fix.any():
            g = g.copy()
            g.loc[fix, "high"] = hi[fix]
            g.loc[fix, "low"] = lo[fix]
            res.add("bornes_ohlc", ticker, int(fix.sum()),
                    f"{_dates(g.loc[fix, 'date'])} : high et low élargis pour contenir open et close")
        parts.append(g)

    other = out[~out["ticker"].isin(config.tickers)]
    res.add("instrument_inconnu", "*", other["ticker"].nunique(),
            f"lignes d'instruments hors configuration supprimées : {sorted(other['ticker'].unique())}")
    out = pd.concat(parts, ignore_index=True)
    out = out.sort_values(["ticker", "date"], kind="mergesort").reset_index(drop=True)
    out["volume"] = out["volume"].astype("Int64")
    res.data = out[COLUMNS]
    return res


# --------------------------------------------------------------------------- #
# Écriture du snapshot nettoyé
# --------------------------------------------------------------------------- #
def cleaned_path(original: Path) -> Path:
    """``X_20261207.csv`` → ``X_20261207.nettoye.csv`` (rangé juste après l'original)."""
    return original.with_name(original.stem + SUFFIX + original.suffix)


def save_cleaned(res: CleanResult, original: Path, before: pd.DataFrame, after: pd.DataFrame) -> Path:
    target = cleaned_path(original)
    if target.exists():
        raise FileExistsError(f"{target.name} existe déjà : un snapshot n'est jamais écrasé. "
                              "Supprimez-le explicitement pour recommencer.")
    data = res.data.copy()
    data["date"] = pd.to_datetime(data["date"]).dt.strftime("%Y-%m-%d")
    data.to_csv(target, index=False, float_format="%.6f", lineterminator="\n")

    manifest = read_manifest(original)
    per_ticker = {t: {"rows": int(len(g)),
                      "first_date": pd.Timestamp(g["date"].min()).strftime("%Y-%m-%d"),
                      "last_date": pd.Timestamp(g["date"].max()).strftime("%Y-%m-%d"),
                      "n_dividends": int((g["dividends"] > 0).sum()),
                      "n_splits": int((g["stock_splits"] > 0).sum())}
                  for t, g in res.data.groupby("ticker")}
    count = lambda c: {k: int(v) for k, v in c["statut"].value_counts().items()}  # noqa: E731
    manifest.update({
        "file": target.name,
        "sha256": sha256_file(target),
        "rows": int(len(res.data)),
        "tickers": per_ticker,
        "cleaning": {
            "derived_from": original.name,
            "derived_from_sha256": read_manifest(original)["sha256"],
            "cleaned_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "tool": "python -m src.clean",
            "corrections": res.corrections,
            "audit_before": count(before),
            "audit_after": count(after),
            "remaining_fail": after.loc[after["statut"] == FAIL, ["controle", "ticker", "detail"]].to_dict("records"),
        },
    })
    target.with_suffix(".json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return target


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
RESUME_HINT = ("  → python -m src.data collect (après 00 h 00 UTC), puis python -m src.routine --sans-collecte")


def _fails(checks: pd.DataFrame) -> pd.DataFrame:
    return checks[checks["statut"] == FAIL]


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Nettoyer un snapshot dont l'audit qualité (D02) échoue")
    ap.add_argument("--snapshot", help="CSV à nettoyer (défaut : le snapshot le plus récent)")
    ap.add_argument("--apply", action="store_true", help="écrire le snapshot nettoyé (sinon : simple aperçu)")
    ap.add_argument("--check", action="store_true",
                    help="contrôle seul (routine du soir) : code 1 dès qu'un contrôle bloquant existe, rien n'est écrit")
    args = ap.parse_args(argv)
    if args.check and args.apply:
        ap.error("--check et --apply sont incompatibles")

    config = load_config()
    path = Path(args.snapshot) if args.snapshot else latest_snapshot(config.snapshot_dir)
    df = load_snapshot(path)                                     # empreinte SHA-256 vérifiée
    before = run_quality_checks(df, config)
    fails = _fails(before)
    print(f"Snapshot : {path.name}")
    if fails.empty:
        print("Audit : aucun contrôle bloquant. Rien à nettoyer.")
        return 0
    print(f"Audit : {len(fails)} contrôle(s) bloquant(s)")
    print(fails[["controle", "ticker", "n", "detail"]].to_string(index=False, max_colwidth=80))
    if path.stem.endswith(SUFFIX):
        print("\nCe snapshot est déjà un snapshot nettoyé : re-télécharger plutôt que nettoyer encore.")
        if args.check:
            print(RESUME_HINT)
        return 1

    res = clean(df, config)
    after = run_quality_checks(res.data, config)
    print("\nCorrections" + (" appliquées :" if args.apply else " proposées (aperçu, rien n'est écrit) :"))
    if res.corrections:
        for c in res.corrections:
            print(f"  - {c['action']} [{c['ticker']}] × {c['n']} : {c['detail']}")
    else:
        print("  aucune correction automatique possible")

    left = _fails(after)
    if left.empty:
        print("\nAprès nettoyage : aucun contrôle bloquant.")
    else:
        print(f"\nAprès nettoyage : {len(left)} contrôle(s) bloquant(s) restant(s), non corrigeables sans inventer de données :")
        for _, r in left.iterrows():
            print(f"  - {r['controle']} [{r['ticker']}] : {ADVICE.get(r['controle'], r['detail'])}")
        print("  → relancer la collecte : python -m src.data collect")

    if args.check:
        print("\nSéance NON jouée : le paper trading n'utilise pas un snapshot en échec d'audit.")
        if left.empty:
            print(f"  1. python -m src.clean --apply      (écrit {cleaned_path(path).name}, l'original reste intact)")
        else:
            print("  1. re-télécharger : python -m src.data collect  (après 00 h 00 UTC : un snapshot n'est jamais écrasé)")
        print("  2. python -m src.routine --sans-collecte  (audit, paper trading, rapport et présentation)")
        return 1
    if not args.apply:
        print(f"\nAperçu seulement. Pour écrire {cleaned_path(path).name} : python -m src.clean --snapshot {path} --apply")
        return 0 if left.empty else 1
    if not res.corrections:
        print("\nAucune correction : pas de snapshot nettoyé écrit.")
        return 1
    target = save_cleaned(res, path, before, after)
    print(f"\nSnapshot nettoyé : {target} (original {path.name} inchangé)")
    print(f"Manifeste        : {target.with_suffix('.json').name} (corrections et audit avant/après)")
    return 0 if left.empty else 1


if __name__ == "__main__":
    sys.exit(main())
