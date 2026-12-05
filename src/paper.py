"""Livrable D08 — paper trading de la stratégie gelée en D06, sur de nouvelles séances réelles.

Chaque soir, après la clôture et la mise à jour des données :

    python -m src.data collect      # (réseau) nouveau snapshot daté
    python -m src.paper             # exécute les ordres en attente et décide le suivant

Pour chaque nouvelle séance s, le moteur :
  1. exécute à l'OUVERTURE de s l'ordre décidé la veille (lu dans l'état sauvegardé : c'est exactement
     l'ordre écrit le soir précédent) ; prix bruts, frais 0,05 % + glissement 0,05 % ;
  2. verse les dividendes détachés le jour s, rémunère les liquidités au taux sans risque ;
  3. valorise le portefeuille à la CLÔTURE de s ;
  4. décide l'ordre de la séance suivante avec les seules informations connues à la clôture de s :
     prévision du gradient boosting gelé en D05, VaR99 du GARCH(1,1)-t gelé en D04, règle et seuil
     gelés en D06.

Le journal officiel (reports/d08_paper_journal.csv) ne contient que des séances postérieures au gel
de la stratégie ; il est en ajout seul : une séance déjà écrite n'est jamais recalculée. Si la
configuration de la stratégie change, le moteur s'arrête (ce serait une nouvelle version).
Les séances de la période « paper » antérieures au gel sont rejouées à part (non comptées).
Aucun courtier, aucune clé d'API, aucun argent réel.
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import yaml

from src import backtest as BT
from src import risk as R
from src import strategy as S
from src.data import ROOT, get_ticker, latest_snapshot, load_config, load_snapshot, read_manifest, sha256_file
from src.features import build_dataset, modelling_sample
from src.ml_features import build_features, make_xy
from src.models import garch as G
from src.models import machine_learning as M
from src.quality import nyse_sessions

REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"
CONFIGS = ROOT / "configs"
JOURNAL = REPORTS / "d08_paper_journal.csv"
STATE = REPORTS / "d08_etat_portefeuille.json"
NEXT_ORDER = REPORTS / "d08_prochain_ordre.json"
REPLAY = REPORTS / "d08_rejeu_journal.csv"
REPORT = REPORTS / "d08_paper_trading.md"
FROZEN_FILES = ("configs/strategy.yaml", "reports/d06_selection.json", "reports/d05_selection.json",
                "reports/d04_selection.json", "configs/paper.yaml")
COLUMNS = ["date_seance", "decide_le", "r_prevu_%", "sigma_prevue_%", "exposition_max", "poids_cible", "signal",
           "ordre", "quantite", "prix", "frais_usd", "dividendes_usd", "liquidites_usd", "parts", "valeur_usd",
           "raison", "snapshot"]


def _yaml(name: str) -> dict:
    return yaml.safe_load((CONFIGS / name).read_text(encoding="utf-8"))


def _json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def frozen_fingerprint() -> dict:
    """Empreintes des fichiers qui définissent la stratégie : toute modification = nouvelle version."""
    return {f: sha256_file(ROOT / f) for f in FROZEN_FILES}


def freeze_date() -> pd.Timestamp:
    return pd.Timestamp(_json(REPORTS / "d06_selection.json")["frozen_at_utc"][:10])


def next_session(after: pd.Timestamp) -> pd.Timestamp:
    """Première séance NYSE strictement postérieure à ``after``."""
    cal = nyse_sessions(after + pd.Timedelta(days=1), after + pd.Timedelta(days=15))
    return pd.Timestamp(cal[0])


# --------------------------------------------------------------------------- #
# Prévisions (mêmes modèles et même protocole que D04/D05)
# --------------------------------------------------------------------------- #
def forecast(df: pd.DataFrame, targets: pd.DatetimeIndex, anchor: pd.Timestamp, refit_every: int = 21) -> pd.DataFrame:
    """r̂, σ, VaR99 et exposition max pour chaque séance de ``targets`` (la dernière peut être future).

    Les modèles sont ré-estimés au début de chaque bloc de ``refit_every`` séances comptées depuis
    ``anchor``, sur les seules lignes antérieures au bloc ; la prévision de s n'utilise que les données ≤ s-1.
    """
    ml_cfg, risk_cfg = _yaml("ml.yaml"), _yaml("risk.yaml")
    sel05, sel04, sel06 = (_json(REPORTS / f"d0{k}_selection.json") for k in (5, 4, 6))
    model = sel06["principal"]["model"]
    spec = M.spec_from_dict(sel05["models"][model])
    seed = int(sel05["seed"])
    gspec = G.GarchSpec(**{k: sel04["selected_model"][k] for k in ("name", "o", "dist")})

    ds = modelling_sample(build_dataset(df))
    X = build_features(df, ml_cfg)
    Xs, ys = make_xy(ds, X)
    raw = build_features(df, ml_cfg, lag=0)             # raw.loc[d] = variables connues à la clôture de d
    r = 100 * ds["y"]                                   # rendement log en %, depuis 2018
    dates = r.index

    def features_for(s: pd.Timestamp) -> np.ndarray:
        prev = dates[dates < s][-1]
        return raw.loc[prev].to_numpy(float)

    sessions_since = nyse_sessions(anchor, targets.max())
    block_of = {pd.Timestamp(d): i // refit_every for i, d in enumerate(sessions_since)}
    rows, cache = [], {}
    for s in targets:
        s = pd.Timestamp(s)
        # séance antérieure au début du calendrier (snapshot plus ancien que le gel) : modèle estimé juste avant elle
        b = block_of[s] if s in block_of else ("avant", s)
        if b not in cache:
            fit_date = pd.Timestamp(sessions_since[b * refit_every]) if isinstance(b, int) else s
            est = M.make_estimator(spec, seed)
            mask = Xs.index < fit_date
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                est.fit(Xs[mask].to_numpy(float), ys[mask].to_numpy(float) * M.SCALE)
                gres = G.fit(gspec, r[r.index < fit_date].to_numpy())
            cache[b] = (est, gres.params, fit_date)
        est, params, fit_date = cache[b]
        x = features_for(s)
        r_hat = float(est.predict(x.reshape(1, -1))[0]) / M.SCALE
        hist = r[r.index < s].to_numpy()
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            f = G._model(gspec, hist).fix(params).forecast(horizon=1, start=len(hist) - 1, reindex=False)
        mu, sigma = float(f.mean.iloc[-1, 0]), float(np.sqrt(f.variance.iloc[-1, 0]))
        nu = float(params["nu"]) if gspec.dist == "t" else None
        var99, _ = R.parametric_var_es(mu, sigma, 0.99, gspec.dist, nu)
        pl = risk_cfg["position_limit"]
        cap = float(R.exposure_limit(float(var99), pl["max_var99_pct_capital"], pl["max_exposure"]))
        rows.append({"date": pd.Timestamp(s), "r_hat": r_hat, "sigma": sigma, "var99": float(var99), "cap": cap,
                     "modele_estime_le": fit_date.date().isoformat(), "decide_le": dates[dates < s][-1]})
    return pd.DataFrame(rows).set_index("date")


def rhat_profile(df: pd.DataFrame, fit_date: pd.Timestamp, theta: float, window: int = 250) -> dict:
    """Valeurs de r̂ que donne le modèle en vigueur (estimé avant ``fit_date``) sur les ``window`` dernières séances.

    Explique pourquoi r̂ se répète : un ensemble d'arbres ne prend qu'un nombre fini de valeurs, et une
    même combinaison de feuilles revient tant que les variables restent du même côté des seuils.
    """
    ml_cfg, sel05, sel06 = _yaml("ml.yaml"), _json(REPORTS / "d05_selection.json"), _json(REPORTS / "d06_selection.json")
    spec = M.spec_from_dict(sel05["models"][sel06["principal"]["model"]])
    Xs, ys = make_xy(modelling_sample(build_dataset(df)), build_features(df, ml_cfg))
    raw = build_features(df, ml_cfg, lag=0).dropna().iloc[-window:]
    est = M.make_estimator(spec, int(sel05["seed"]))
    mask = Xs.index < fit_date
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        est.fit(Xs[mask].to_numpy(float), ys[mask].to_numpy(float) * M.SCALE)
    pred = pd.Series(est.predict(raw.to_numpy(float)) / M.SCALE, index=raw.index).round(8)
    counts = pred.value_counts()
    gb = est[-1] if hasattr(est, "steps") else est
    top = pd.Series(gb.feature_importances_, index=raw.columns).sort_values(ascending=False).index[:3]
    return {"window": len(pred), "distinct": int(pred.nunique()), "mode": float(counts.index[0]),
            "mode_count": int(counts.iloc[0]), "above_theta": float((pred > theta).mean()),
            "below_minus_theta": float((pred < -theta).mean()), "top_features": list(top),
            "n_estimators": int(gb.n_estimators), "max_depth": int(gb.max_depth)}


# --------------------------------------------------------------------------- #
# Exécution séance par séance (prix bruts, dividendes en liquidités)
# --------------------------------------------------------------------------- #
def new_state(capital: float) -> dict:
    return {"liquidites": float(capital), "parts": 0.0, "investi": False, "derniere_seance": None,
            "ordre_en_attente": None}


def execute_session(state: dict, session: pd.Timestamp, bar: pd.Series, order: dict, cfg: dict, snapshot: str) -> dict:
    """Applique l'ordre décidé la veille à la séance ``session`` ; renvoie la ligne de journal (état modifié en place)."""
    co = cfg["costs"]
    costs = BT.Costs(co["fee_per_side"], co["slippage_per_side"])
    rf_d = (1 + cfg["risk_free_annual"]) ** (1 / cfg["trading_days_per_year"]) - 1
    cash, q = state["liquidites"] * (1 + rf_d), state["parts"]
    div = float(bar.get("dividends", 0.0) or 0.0) * q          # détachement : versé aux détenteurs de la veille
    cash += div
    po, pc = float(bar["open"]), float(bar["close"])
    cash, q, fill = BT.rebalance(cash, q, po, order["poids_cible"], costs.rate, cfg["execution"]["rebalance_band"])
    state.update(liquidites=cash, parts=q, derniere_seance=session.date().isoformat())
    value = cash + q * pc
    if cash < -1e-6:
        raise RuntimeError("Liquidités négatives : emprunt interdit.")
    return {"date_seance": session.date().isoformat(), "decide_le": order["decide_le"],
            "r_prevu_%": 100 * order["r_hat"], "sigma_prevue_%": order["sigma"], "exposition_max": order["cap"],
            "poids_cible": order["poids_cible"], "signal": "investir" if order["poids_cible"] > 0 else "liquidités",
            "ordre": "aucun" if fill is None else ("achat" if fill["delta"] > 0 else "vente"),
            "quantite": 0.0 if fill is None else fill["delta"] / po, "prix": po,
            "frais_usd": 0.0 if fill is None else fill["cost"], "dividendes_usd": div,
            "liquidites_usd": cash, "parts": q, "valeur_usd": value, "raison": order["raison"], "snapshot": snapshot}


def decide(state: dict, fc_row: pd.Series, session: pd.Timestamp, theta: float) -> dict:
    """Ordre pour ``session`` à partir de la prévision faite la veille (règle D06, état « investi » repris)."""
    rule = S.direction_rule(pd.Series([fc_row["r_hat"]], index=[session]), pd.Series([fc_row["cap"]], index=[session]),
                            theta, start_invested=state["investi"])
    target = float(rule["target"].iloc[0])
    state["investi"] = target > 0
    return {"seance": session.date().isoformat(), "decide_le": pd.Timestamp(fc_row["decide_le"]).date().isoformat(),
            "r_hat": float(fc_row["r_hat"]), "sigma": float(fc_row["sigma"]), "var99": float(fc_row["var99"]),
            "cap": float(fc_row["cap"]), "poids_cible": target, "raison": rule["reason"].iloc[0],
            "modele_estime_le": fc_row["modele_estime_le"]}


def simulate_sessions(df: pd.DataFrame, sessions: pd.DatetimeIndex, anchor: pd.Timestamp, cfg: dict, state: dict,
                      snapshot: str, refit_every: int, pending: Optional[dict] = None) -> tuple[list[dict], dict]:
    """Traite ``sessions`` dans l'ordre puis décide l'ordre de la séance suivante. Renvoie (lignes, prochain ordre)."""
    theta = float(_json(REPORTS / "d06_selection.json")["principal"]["theta"])
    bars = get_ticker(df, "XLV")
    last = bars.index.max()
    nxt = next_session(last)
    fc = forecast(df, pd.DatetimeIndex(list(sessions) + [nxt]), anchor, refit_every)
    rows = []
    for s in sessions:
        if pending is not None and pending["seance"] == s.date().isoformat():
            order = pending                                 # l'ordre réellement écrit la veille
        else:
            order = decide(state, fc.loc[s], s, theta)
        rows.append(execute_session(state, s, bars.loc[s], order, cfg, snapshot))
        pending = None
    return rows, decide(state, fc.loc[nxt], nxt, theta)


# --------------------------------------------------------------------------- #
# Pipeline
# --------------------------------------------------------------------------- #
def run(snapshot_path: Optional[Path] = None, verbose: bool = True) -> dict:
    log = print if verbose else (lambda *a, **k: None)
    pcfg, scfg = _yaml("paper.yaml"), _yaml("strategy.yaml")
    data_cfg = load_config()
    path = Path(snapshot_path) if snapshot_path else latest_snapshot(data_cfg.snapshot_dir)
    df = load_snapshot(path)                                     # empreinte SHA-256 vérifiée
    manifest = read_manifest(path)
    bars = get_ticker(df, "XLV")
    every = int(pcfg["refit_every"])
    frz = freeze_date()
    paper_start = pd.Timestamp(data_cfg.splits["paper"]["start"])
    fingerprint = frozen_fingerprint()
    log(f"Snapshot {path.name} (dernière séance {bars.index.max().date()}) · stratégie gelée le {frz.date()}")

    # 1. Journal officiel (séances après le gel, ajout seul) ------------------------------------------
    official = bars.index[bars.index > frz]
    if STATE.exists():
        st = _json(STATE)
        if st["empreintes"] != fingerprint:
            changed = [k for k in fingerprint if st["empreintes"].get(k) != fingerprint[k]]
            raise RuntimeError(f"La stratégie a changé depuis le début du paper trading ({', '.join(changed)}). "
                               "Une adaptation doit être signalée comme nouvelle version : archivez le journal avant de continuer.")
        state, anchor = st["etat"], pd.Timestamp(st["premiere_seance_officielle"])
    else:
        state, anchor = new_state(scfg["portfolio"]["capital_usd"]), next_session(frz)
    journal = pd.read_csv(JOURNAL) if JOURNAL.exists() else pd.DataFrame(columns=COLUMNS)
    done = set(journal["date_seance"])
    todo = pd.DatetimeIndex([d for d in official if d.date().isoformat() not in done])
    rows, nxt = simulate_sessions(df, todo, anchor, scfg, state, path.name, every, state.get("ordre_en_attente"))
    if rows:
        journal = pd.concat([journal, pd.DataFrame(rows)], ignore_index=True)[COLUMNS]
    state["ordre_en_attente"] = nxt
    journal.to_csv(JOURNAL, index=False, float_format="%.6f")
    STATE.write_text(json.dumps({"premiere_seance_officielle": anchor.date().isoformat(), "gel_strategie": frz.date().isoformat(),
                                 "mis_a_jour_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                                 "snapshot": path.name, "snapshot_sha256": manifest["sha256"],
                                 "empreintes": fingerprint, "etat": state}, indent=2, ensure_ascii=False), encoding="utf-8")
    NEXT_ORDER.write_text(json.dumps(nxt, indent=2, ensure_ascii=False), encoding="utf-8")
    log(f"Journal officiel : {len(journal)} séance(s) (+{len(rows)}) · prochain ordre pour le {nxt['seance']} : "
        f"poids cible {100 * nxt['poids_cible']:.1f} % ({nxt['raison']})")

    # 2. Rejeu des séances « paper » antérieures au gel (non comptées) --------------------------------
    pre = bars.index[(bars.index >= paper_start) & (bars.index <= frz)]
    replay = pd.DataFrame(columns=COLUMNS)
    if len(pre):
        rs = new_state(scfg["portfolio"]["capital_usd"])
        rrows, _ = simulate_sessions(df, pre, pd.Timestamp(pre[0]), scfg, rs, path.name, every)
        replay = pd.DataFrame(rrows)[COLUMNS]
        bh = scfg["portfolio"]["capital_usd"] / (1 + scfg["costs"]["fee_per_side"] + scfg["costs"]["slippage_per_side"]) \
            / bars.loc[pre[0], "open"]
        div = (bars.loc[pre, "dividends"].fillna(0) * bh).cumsum()
        replay["valeur_buy_and_hold_usd"] = (bh * bars.loc[pre, "close"] + div).to_numpy()
    replay.to_csv(REPLAY, index=False, float_format="%.6f")

    c = {"snapshot": path.name, "sha": manifest["sha256"], "last": bars.index.max(), "freeze": frz, "anchor": anchor,
         "journal": journal, "next": nxt, "replay": replay, "min": int(pcfg["min_sessions"]), "cfg": scfg,
         "sel": _json(REPORTS / "d06_selection.json")["principal"], "fingerprint": fingerprint}
    c["profile"] = rhat_profile(df, pd.Timestamp(nxt["modele_estime_le"]), float(c["sel"]["theta"]))
    FIGURES.mkdir(parents=True, exist_ok=True)
    plot(c, FIGURES / "d08_paper_capital.png")
    write_report(c, REPORT)
    log(f"Rejeu avant gel : {len(replay)} séance(s) · rapport : reports/d08_paper_trading.md")
    return c


# --------------------------------------------------------------------------- #
# Figure et rapport
# --------------------------------------------------------------------------- #
def plot(c: dict, path: Path) -> Path:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(11, 4))
    j, rp = c["journal"], c["replay"]
    if len(rp):
        x = pd.to_datetime(rp["date_seance"])
        ax.plot(x, rp["valeur_usd"], color="#9e9e9e", lw=1.4, ls="--", label="Rejeu avant gel (non compté)")
        ax.plot(x, rp["valeur_buy_and_hold_usd"], color="#c9c9c9", lw=1.0, ls=":", label="Buy-and-hold (rejeu)")
    if len(j):
        ax.plot(pd.to_datetime(j["date_seance"]), j["valeur_usd"], color="#e4572e", lw=2, marker="o",
                label="Paper trading officiel (après gel)")
    ax.axhline(c["cfg"]["portfolio"]["capital_usd"], color="black", lw=0.6, ls=":")
    ax.axvline(c["freeze"], color="#1f7a8c", lw=1, label=f"Gel de la stratégie ({c['freeze'].date()})")
    ax.set_ylabel("Valeur du portefeuille fictif (USD)")
    ax.set_title("Paper trading XLV : valeur à la clôture de chaque séance (argent fictif)")
    ax.legend(fontsize=9, loc="upper left")
    ax.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(path, dpi=150); plt.close(fig)
    return path


def _md(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "_(aucune séance)_"
    cols = list(frame.columns)
    out = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for _, r in frame.iterrows():
        out.append("| " + " | ".join(f"{v:,.2f}".replace(",", " ") if isinstance(v, (float, np.floating)) else str(v)
                                     for v in r) + " |")
    return "\n".join(out)


def write_report(c: dict, path: Path) -> Path:
    j, rp, n, sel = c["journal"], c["replay"], c["next"], c["sel"]
    cap0 = c["cfg"]["portfolio"]["capital_usd"]
    show = ["date_seance", "decide_le", "r_prevu_%", "exposition_max", "poids_cible", "ordre", "quantite", "prix",
            "frais_usd", "dividendes_usd", "valeur_usd", "raison"]
    L = [
        "# D08 — Paper trading (XLV)",
        "",
        "Rapport généré par `python -m src.paper`. Binôme B05. Argent fictif uniquement : aucun courtier, aucune clé d'API.",
        "",
        "## 1. Cadre",
        "",
        f"- **Stratégie suivie (gelée en D06)** : {sel['strategy']}, θ = {100 * sel['theta']:.2f} %. Gel le {c['freeze'].date()}.",
        "- **Règle** : à plat, achat si r̂ > θ ; investi, vente totale si r̂ < −θ ; taille = exposition max de D04 (VaR99 ≤ 2 % du capital).",
        "- **Prévisions** : gradient boosting de D05 et GARCH(1,1)-t de D04, mêmes hyperparamètres et même graine, ré-estimés toutes les 21 séances sur les seules données antérieures.",
        "- **Exécution** : décision après la clôture, ordre à l'ouverture suivante au prix brut ; frais 0,05 % + glissement 0,05 % ; dividendes versés en liquidités ; liquidités rémunérées 4 %/an (hypothèse).",
        f"- **Données** : `data/snapshots/{c['snapshot']}` (SHA-256 `{c['sha'][:16]}…`), dernière séance {c['last'].date()}.",
        f"- **Capital initial** : {cap0:,} USD fictifs.".replace(",", " "),
        "",
        "## 2. Journal officiel (séances après le gel)",
        "",
        f"**{len(j)} séance(s) documentée(s) sur {c['min']} exigées**"
        + (" ✅" if len(j) >= c["min"] else f" — il en manque {c['min'] - len(j)} : relancer chaque soir après la clôture.") ,
        "",
        _md(j[show]) if len(j) else "_Aucune séance postérieure au gel n'est encore disponible dans les données._",
        "",
    ]
    if len(j):
        last = j.iloc[-1]
        L += [f"**État du portefeuille après la séance du {last['date_seance']}** : valeur {last['valeur_usd']:,.2f} USD "
              f"({100 * (last['valeur_usd'] / cap0 - 1):+.2f} %), liquidités {last['liquidites_usd']:,.2f} USD, "
              f"{last['parts']:.4f} parts XLV.".replace(",", " "), ""]
    L += [
        "## 3. Prochain ordre (décidé à la dernière clôture)",
        "",
        f"- Séance d'exécution : **{n['seance']}** (ouverture), décidé après la clôture du {n['decide_le']}.",
        f"- Rendement prévu r̂ = {100 * n['r_hat']:+.3f} % ; σ prévue = {n['sigma']:.2f} % ; VaR99 = {n['var99']:.2f} % ; "
        f"exposition max = {100 * n['cap']:.1f} %.",
        f"- **Poids cible : {100 * n['poids_cible']:.1f} %** — {n['raison']}.",
        f"- Modèles estimés sur les données antérieures au {n['modele_estime_le']}.",
        "",
    ]
    p = c.get("profile")
    if p:
        th = 100 * sel["theta"]
        L += [
            "### Pourquoi r̂ se répète d'une séance à l'autre",
            "",
            f"- **Le modèle ne change pas entre deux ré-estimations.** Il est ré-estimé toutes les 21 séances ; "
            f"celui en vigueur l'a été sur les données antérieures au {n['modele_estime_le']}, et il sert à toutes les séances du bloc.",
            f"- **Ses prévisions sont constantes par morceaux.** Le gradient boosting additionne {p['n_estimators']} arbres de "
            f"profondeur {p['max_depth']} : chaque arbre range la séance dans une de ses feuilles, et r̂ est la somme des valeurs de ces feuilles. "
            "Tant que les variables restent du même côté des seuils de découpe, r̂ est identique.",
            f"- **Une configuration domine.** Sur les {p['window']} dernières séances, ce modèle ne donne que {p['distinct']} valeurs distinctes ; "
            f"la plus fréquente, r̂ = {100 * p['mode']:+.3f} %, revient {p['mode_count']} fois ({p['mode_count'] / p['window']:.0%}). "
            f"Variables les plus utilisées : {', '.join(f'`{v}`' for v in p['top_features'])}.",
            f"- **Conséquence.** Sur ces séances, r̂ dépasse θ = {th:.2f} % dans {p['above_theta']:.1%} des cas et passe sous −θ dans "
            f"{p['below_minus_theta']:.1%} des cas : la règle gelée est sélective, et une suite de séances sans ordre est son fonctionnement "
            "normal, pas une panne. Le seuil θ n'est pas modifié pour autant (ce serait une nouvelle version de la stratégie).",
            "",
        ]
    L += [
        "## 4. Rejeu des séances antérieures au gel (non comptées)",
        "",
        "Les séances de la période « paper » (après la fin du test, le 30/10/2026) mais antérieures au gel de la stratégie n'ont servi "
        "à aucun choix ; elles sont rejouées avec exactement le même moteur pour vérifier son fonctionnement. Elles ne comptent pas dans les cinq séances.",
        "",
    ]
    if len(rp):
        v, b = rp["valeur_usd"].iloc[-1], rp["valeur_buy_and_hold_usd"].iloc[-1]
        L += [f"{len(rp)} séances, du {rp['date_seance'].iloc[0]} au {rp['date_seance'].iloc[-1]} : valeur finale "
              f"{v:,.2f} USD ({100 * (v / cap0 - 1):+.2f} %) contre {b:,.2f} USD ({100 * (b / cap0 - 1):+.2f} %) pour le buy-and-hold ; "
              f"{int((rp['ordre'] != 'aucun').sum())} ordre(s) exécuté(s).".replace(",", " "), "",
              _md(rp[show + ["valeur_buy_and_hold_usd"]]), ""]
    L += [
        "![Capital](figures/d08_paper_capital.png)",
        "",
        "## 5. Intégrité",
        "",
        "- Le journal officiel est en **ajout seul** : une séance écrite n'est jamais recalculée, et l'ordre exécuté est celui enregistré la veille dans `reports/d08_etat_portefeuille.json`.",
        "- Les empreintes SHA-256 des fichiers qui définissent la stratégie sont enregistrées au premier lancement ; si l'une change, le moteur s'arrête (nouvelle version à signaler).",
        "",
        _md(pd.DataFrame({"fichier": list(c["fingerprint"]), "sha256": [h[:16] + "…" for h in c["fingerprint"].values()]})),
        "",
        "## 6. Routine quotidienne",
        "",
        "Chaque soir de bourse, après 22 h 30 (heure de Paris) :",
        "",
        "```bash",
        "python -m src.data collect",
        "python -m src.paper",
        "```",
        "",
        "Les preuves exportées sont `reports/d08_paper_journal.csv`, `reports/d08_prochain_ordre.json`, `reports/d08_etat_portefeuille.json` et ce rapport ; l'espace « 06 — Paper Trading » de l'application les affiche.",
    ]
    path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return path


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="Paper trading de la stratégie gelée (D08)")
    ap.add_argument("--snapshot", help="chemin d'un snapshot précis (par défaut : le plus récent)")
    args = ap.parse_args(argv)
    run(args.snapshot)
    return 0


if __name__ == "__main__":
    sys.exit(main())
