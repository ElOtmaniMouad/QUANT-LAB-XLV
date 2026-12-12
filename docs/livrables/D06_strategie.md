# D06 — Stratégie et backtest

Binôme B05 · XLV (benchmark SPY). Le rapport complet est généré par le code :
[`reports/d06_strategie.md`](../../reports/d06_strategie.md). Il contient le cadre, la règle écrite, le choix du seuil sur la
validation, les résultats nets du test, la sensibilité aux coûts, la significativité face au buy-and-hold, la stabilité
par sous-période, le journal des transactions et les conclusions.

## Pièces du livrable

Le cahier demande : moteur d'ordres simulés, règles écrites, résultats nets, journal des trades, comparaison buy-and-hold et cash.

| Pièce | Fichier |
|---|---|
| Paramètres gelés (snapshot, coûts, calendrier, taux sans risque, règle, grille de seuils) | [`configs/strategy.yaml`](../../configs/strategy.yaml) |
| Règles de décision écrites (prévision + risque + coûts + état du portefeuille) | [`src/strategy.py`](../../src/strategy.py) |
| Moteur d'ordres simulés et statistiques nettes | [`src/backtest.py`](../../src/backtest.py) |
| Pipeline complet (entrées → validation → gel → test → rapport) | [`src/strategy_pipeline.py`](../../src/strategy_pipeline.py) |
| Seuils évalués et retenus sur la validation | [`reports/d06_validation_grille.csv`](../../reports/d06_validation_grille.csv) |
| Sélection gelée avant le test | [`reports/d06_selection.json`](../../reports/d06_selection.json) |
| Résultats nets du test, coûts doublés | `reports/d06_test_metrics.csv`, `reports/d06_test_metrics_couts_doubles.csv` |
| Significativité face au buy-and-hold (bootstrap par blocs, Holm) | [`reports/d06_significativite.csv`](../../reports/d06_significativite.csv) |
| Stabilité dans les sous-périodes T1–T4 (variante B05) | [`reports/d06_test_subperiods.csv`](../../reports/d06_test_subperiods.csv) |
| Journal des transactions (toutes les stratégies) | [`reports/d06_journal_trades.csv`](../../reports/d06_journal_trades.csv) |
| Décisions quotidiennes de la stratégie principale (signal, taille, raison) | [`reports/d06_decisions_principale.csv`](../../reports/d06_decisions_principale.csv) |
| Courbes de capital | [`reports/d06_capital_test.csv`](../../reports/d06_capital_test.csv) |
| Figures | `reports/figures/d06_capital_test.png`, `d06_drawdown_test.png`, `d06_couts.png`, `d06_sous_periodes.png` |
| Tests | [`tests/test_backtest.py`](../../tests/test_backtest.py) |

## Commandes

Toutes les commandes se lancent depuis le dossier du projet, avec l'environnement activé. Aucune n'a besoin d'internet.

```bash
python -m pytest tests/test_backtest.py   # résultat attendu : 20 passed, < 1 s
```

```bash
python -m src.strategy_pipeline           # ~1 s ; régénère reports/d06_* et reports/figures/d06_*
```

D06 ne ré-estime aucun modèle : il lit les prévisions gelées `reports/d05_predictions.csv` (qui reprennent aussi ARIMA et
SARIMAX de D03) et `reports/d04_risk_forecasts.csv`. Il vérifie que ces fichiers viennent du même snapshot que lui
(`XLV_SPY_1d_20261116.csv`) et s'arrête sinon.

## La règle, en bref

- **Calendrier** : décision après la clôture t, exécution à l'ouverture de t+1 (prix ajusté des dividendes).
- **Coûts** : 0,05 % de frais + 0,05 % de glissement = 0,10 % par côté ; scénario à coûts doublés.
- **Capital** : 100 000 USD fictifs ; poids entre 0 et 100 % ; ni emprunt ni vente à découvert. Les liquidités rapportent 4 %/an (hypothèse).
- **Signal** : à plat, acheter si r̂ > θ ; investi, tout vendre si r̂ < −θ. θ est choisi par modèle sur la validation 2023-2024.
- **Taille** : exposition maximale de D04, telle que la VaR99 de la position reste ≤ 2 % du capital. La position baisse quand la volatilité prévue monte.

## Résultats (test 2025-2026)

| Stratégie | Rendement net | Sharpe | Drawdown max | Transactions |
|---|---|---|---|---|
| Buy-and-hold | +37,6 % | 0,88 | −13,6 % | 1 |
| Risque seul (VaR99, sans prévision du rendement) | +33,3 % | 0,94 | −12,0 % | 66 |
| **GradientBoosting + risque (principale, gelée sur la validation)** | **+16,2 %** | **0,62** | **−4,4 %** | **30** |
| Ridge + risque | +29,1 % | 0,91 | −12,0 % | 51 |
| ARIMA + risque | +2,2 % | −0,17 | −13,2 % | 231 |
| Liquidités | +7,4 % | — | 0,0 % | 0 |

- La stratégie principale a le plus petit drawdown, mais elle gagne nettement moins que le buy-and-hold : elle reste à plat la plupart du temps (exposition moyenne 24 %).
- **Aucune stratégie de modèle ne bat le buy-and-hold de façon significative** après correction de Holm.
- Les modèles très actifs (ARIMA, SARIMAX : plus de 200 transactions) sont détruits par les frais, surtout à coûts doublés.
- L'apport le plus net vient de la gestion du risque de D04 : « risque seul » a un meilleur Sharpe et un drawdown plus faible que le buy-and-hold, sans aucune prévision du rendement.
- **Réponse à la question B05** : la complexité n'apporte pas de gain économique démontré sur ce secteur défensif.

## Limites

459 séances de test sur un seul actif ; coûts fixes en pourcentage, sans impact de marché ; actions fractionnaires ;
taux sans risque constant ; pas de liquidation finale. Le détail est dans la section 9 du rapport.
