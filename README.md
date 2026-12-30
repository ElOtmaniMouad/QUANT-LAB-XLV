# QUANT LAB — Analyse et trading quantitatif de l'ETF XLV

[![Tests](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/actions/workflows/tests.yml/badge.svg)](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/actions/workflows/tests.yml)

Projet du module **Trading Intelligent** (Faculté des Sciences de Rabat, Université Mohammed V, 2026–2027,
encadrant : M. Tawfik Masrour). Binôme **B05** : EL OTMANI Mouad · Seyid Ahmed SALEM.

Actif étudié : **XLV** (Health Care Select Sector SPDR Fund, secteur santé américain), benchmark **SPY**, données
journalières, 100 000 USD **virtuels** (aucune transaction réelle).

## La question et la réponse

**Les modèles complexes apportent-ils quelque chose face à des références simples sur un secteur défensif ?**

**Pas pour prévoir le rendement, oui pour gérer le risque.**

- **Prévoir le rendement : non.** Aucun modèle (ARIMA, SARIMAX, Ridge, forêt, boosting, MLP) ne bat significativement
  la marche aléatoire sur le test (459 séances, 2025-01 → 2026-10).
- **Prévoir le risque : oui.** Le GARCH(1,1)-t donne une VaR 99 % bien calibrée.
- **Gagner de l'argent avec la prévision : non démontré.** Après coûts, aucune stratégie de modèle ne bat le
  buy-and-hold de façon significative ; piloter la taille de la position par la VaR réduit le drawdown.

Le détail, avec tous les chiffres, est dans le **[rapport final](reports/d10_rapport_final.md)**.

**La présentation et les vidéos :**

- **[README et démonstration de l'application](https://youtu.be/c274tTLCbrM)** (5 min, commentée)
- **[Présentation de soutenance](https://youtu.be/TJTZZIHJL4s)** (7 min, commentée)
- **[PowerPoint final de la soutenance](soutenance/QUANT-LAB-XLV_soutenance_canva.pptx)** (15 diapositives)

## Les livrables

| Livrable | Contenu | Documentation | Rapport généré | PR |
|---|---|---|---|---|
| D01 | Cadrage : question, actif, protocole, répartition | [D01_proposition.md](docs/livrables/D01_proposition.md) | — | — |
| D02 | Collecte XLV/SPY, snapshot figé (SHA-256), 36 contrôles qualité | [D02_donnees.md](docs/livrables/D02_donnees.md) | [d02_data_audit.md](reports/d02_data_audit.md) | — |
| D03 | Références simples, ARIMA, SARIMA, SARIMAX, diagnostics | [D03_econometrie.md](docs/livrables/D03_econometrie.md) | [d03_econometrie.md](reports/d03_econometrie.md) | — |
| D04 | ARCH-LM, GARCH, volatilité prévue, VaR/ES et backtests | [D04_risque.md](docs/livrables/D04_risque.md) | [d04_risque.md](reports/d04_risque.md) | [#1](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/1) |
| D05 | Ridge, forêt aléatoire, gradient boosting, MLP | [D05_ml_dl.md](docs/livrables/D05_ml_dl.md) | [d05_ml_dl.md](reports/d05_ml_dl.md) | [#2](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/2), [#3](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/3) |
| D06 | Règles de trading, moteur d'ordres, backtest net de coûts | [D06_strategie.md](docs/livrables/D06_strategie.md) | [d06_strategie.md](reports/d06_strategie.md) | [#4](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/4) |
| D07 | Application Streamlit (synthèse et six espaces, mode DEMO hors ligne) | [D07_application.md](docs/livrables/D07_application.md) | — | [#5](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/5), [#16](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/16) |
| D08 | Paper trading de la stratégie gelée sur des séances nouvelles | [D08_paper_trading.md](docs/livrables/D08_paper_trading.md) | [d08_paper_trading.md](reports/d08_paper_trading.md) | [#6](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/6) |
| D09 | Tests, environnement figé, vérification de la reproductibilité | [D09_reproductibilite.md](docs/livrables/D09_reproductibilite.md) | [d09_reproductibilite.md](reports/d09_reproductibilite.md) | [#7](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/7) |
| D10 | Rapport final, présentation de soutenance, démonstration | [D10_soutenance.md](docs/livrables/D10_soutenance.md) | [d10_rapport_final.md](reports/d10_rapport_final.md) | [#8](https://github.com/ElOtmaniMouad/QUANT-LAB-XLV/pull/8) |

Chaque livrable a un tag Git (`d01` … `d10`) qui pointe sur l'état du dépôt au moment où il a été fusionné.
Les rapports de `reports/` sont **générés par le code** à partir du snapshot figé : ne pas les modifier à la main.

## Démarrage rapide

Python 3.9 ou plus récent (environnement de référence : Python 3.9.6).

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements-lock.txt
```

```bash
python -m pytest
```

```bash
streamlit run app.py
```

L'application s'ouvre en **mode DEMO** sur la page **Synthèse** : elle fonctionne sans réseau, à partir du snapshot figé et
des résultats gelés. Si `streamlit` est introuvable, l'environnement n'est pas activé : `.venv/bin/streamlit run app.py`.

| Pour… | Commande | Réseau |
|---|---|---|
| Relancer toute la chaîne D02 → D08 et la comparer aux résultats livrés | `python -m src.reproducibility` (~4 min) | non |
| Régénérer le rapport final | `python -m src.final_report` | non |
| Régénérer la présentation de soutenance | `cd soutenance && npm install && npm run build` | non |
| Jouer une séance de paper trading (après la clôture de New York) | `python -m src.data collect` puis `python -m src.paper` | oui |
| Nettoyer un snapshot dont l'audit qualité échoue (aperçu, puis `--apply`) | `python -m src.clean` | non |
| Vérifier que tout est prêt pour la soutenance (`--rapide` sans tests, `--complet` avec D09) | `python -m src.preflight` (~30 s) | non |

## Organisation du dépôt

```text
QUANT-LAB-XLV/
├── .github/workflows/        intégration continue : les tests tournent à chaque push et pull request
├── app.py                    application Streamlit (D07) ; une page par espace dans views/
├── configs/                  paramètres de chaque livrable (snapshot figé, découpage, coûts…)
├── data/snapshots/           snapshots datés XLV/SPY et leur manifeste (SHA-256)
├── src/
│   ├── data.py, quality.py   collecte, snapshots, audit qualité (D02)
│   ├── clean.py              nettoyage d'un snapshot en échec d'audit (nouveau snapshot .nettoye)
│   ├── preflight.py          vérification d'avant soutenance (verdict PRÊT / PAS PRÊT)
│   ├── econometrics.py       pipeline D03 (avec evaluation.py : métriques et comparaison des prévisions)
│   ├── risk_management.py    pipeline D04 (avec risk.py)
│   ├── ml_pipeline.py        pipeline D05 (avec features.py, ml_features.py)
│   ├── strategy_pipeline.py  pipeline D06 (avec strategy.py, backtest.py)
│   ├── paper.py              paper trading (D08)
│   ├── routine.py            routine du soir : collecte, audit, paper trading, rapport (D08)
│   ├── reproducibility.py    vérification de la reproductibilité (D09)
│   ├── final_report.py       rapport final (D10)
│   ├── models/               références, ARIMA/SARIMAX, GARCH, ML, MLP
│   └── app/                  pages et graphiques de l'application
├── reports/                  résultats générés : rapports .md, tableaux .csv, sélections gelées .json, figures/
├── soutenance/               présentation finale (…_canva.pptx), version générée (…_D10.pptx) et son générateur
├── tests/                    tests pytest
└── docs/
    ├── livrables/            documentation de chaque livrable (D01 cadrage → D10 soutenance)
    └── presentations/        présentation bilan D02–D05
```

## Principes suivis

- **Choisir avant de tester** : chaque réglage est choisi sur la validation (2023–2024) et gelé dans
  `reports/d0X_selection.json` avant la première prévision du test.
- **Aucune information future** : la décision prise à la clôture de t est exécutée à l'ouverture de t+1 ; les modèles
  sont ré-estimés en walk-forward sur les seules données passées.
- **Toujours comparer à des références simples** : marche aléatoire, moyenne historique, buy-and-hold, liquidités.
- **Reproductibilité** : snapshot figé vérifié par SHA-256, graines fixées, versions exactes dans
  `requirements-lock.txt`.

## Répartition du travail

Selon le cadrage D01 :

| EL OTMANI Mouad | Seyid Ahmed SALEM | En commun |
|---|---|---|
| Données (D02), économétrie (D03), Machine Learning et Deep Learning (D05) | Risque (D04), stratégie et backtest (D06), paper trading (D08) | Application (D07), tests et reproductibilité (D09), rapport et soutenance (D10) |

Comptes GitHub : [ElOtmaniMouad](https://github.com/ElOtmaniMouad) et [seyidmedsalem](https://github.com/seyidmedsalem).
