# D06 — Stratégie et backtest (XLV)

Rapport généré par `python -m src.strategy_pipeline`. Binôme B05. Ne pas modifier à la main.

## 1. Cadre

- Snapshot figé : `data/snapshots/XLV_SPY_1d_20261116.csv` (SHA-256 `d80d6249f3dcebd0…`, vérifié au chargement), le même que D02–D05.
- Entrées : prévisions r̂ de `reports/d05_predictions.csv` et exposition maximale de `reports/d04_risk_forecasts.csv` (GARCH(1,1)-t retenu en D04 : VaR99 de la position ≤ 2 % du capital). Aucun modèle n'est ré-estimé.
- Capital initial 100 000 USD fictifs ; poids entre 0 et 100 % ; ni emprunt, ni vente à découvert ; actions fractionnaires admises.
- **Calendrier** : décision après la clôture t sur des informations connues à t ; exécution à l'ouverture de t+1 au prix ajusté des dividendes ; valorisation à la clôture.
- **Coûts** : frais 0.05 % + glissement 0.05 % = 0.10 % par côté ; scénario de sensibilité à coûts × 2.
- **Taux sans risque** : 4.0 %/an (hypothèse) ; les liquidités le rapportent et le Sharpe est calculé en excès de ce taux.
- Bande de rééquilibrage : un ajustement de taille n'est exécuté que s'il dépasse 10 points ; entrée et sortie toujours exécutées.

## 2. Règle de décision écrite

Identique pour tous les modèles de prévision :

1. **À plat** : acheter si le rendement prévu pour la séance suivante dépasse le seuil, r̂ > θ (l'avantage attendu doit couvrir le seuil fixé).
2. **Investi** : tout vendre si r̂ < −θ ; sinon rester investi (hystérésis : on ne paie pas des frais pour un signal faible).
3. **Taille** quand on est investi : exposition maximale prévue par D04 (VaR99 de la position ≤ 2 % du capital), bornée à 100 %. La position est donc réduite après une hausse de la volatilité prévue.
4. Le maintien en liquidités est toujours permis ; une stratégie peut ne faire aucune transaction si la règle l'impose.

Références : **liquidités** (100 % cash), **buy-and-hold** (100 % investi dès la première ouverture), **risque seul** (toujours investi, taille = exposition max D04, sans prévision du rendement).

## 3. Choix du seuil sur la validation (2023-2024)

Grille θ : 0.00 %, 0.02 %, 0.05 %, 0.10 %. Critère : Sharpe net maximal ; à égalité, le seuil le plus élevé.

| modele | theta_% | rendement_total_% | sharpe | drawdown_max_% | transactions | retenu |
|---|---|---|---|---|---|---|
| hist_mean | 0.00 | 1.53 | -0.25 | -13.00 | 22 | False |
| hist_mean | 0.02 | 1.53 | -0.25 | -13.00 | 22 | True |
| hist_mean | 0.05 | 8.13 | — | 0.00 | 0 | False |
| hist_mean | 0.10 | 8.13 | — | 0.00 | 0 | False |
| ARIMA | 0.00 | -24.71 | -2.03 | -26.44 | 362 | False |
| ARIMA | 0.02 | -23.34 | -1.84 | -24.97 | 339 | False |
| ARIMA | 0.05 | -18.92 | -1.49 | -20.64 | 284 | False |
| ARIMA | 0.10 | -11.56 | -0.96 | -16.40 | 174 | True |
| SARIMAX | 0.00 | -25.57 | -2.10 | -26.84 | 362 | False |
| SARIMAX | 0.02 | -24.69 | -1.95 | -26.29 | 335 | False |
| SARIMAX | 0.05 | -17.23 | -1.37 | -18.99 | 278 | False |
| SARIMAX | 0.10 | -11.18 | -0.95 | -16.36 | 173 | True |
| Ridge | 0.00 | -9.88 | -0.85 | -15.77 | 111 | False |
| Ridge | 0.02 | 1.51 | -0.28 | -13.48 | 51 | False |
| Ridge | 0.05 | 1.59 | -0.26 | -13.33 | 28 | False |
| Ridge | 0.10 | 3.50 | -0.16 | -13.00 | 21 | True |
| RandomForest | 0.00 | -7.66 | -0.74 | -14.65 | 77 | False |
| RandomForest | 0.02 | -6.25 | -0.67 | -14.15 | 50 | False |
| RandomForest | 0.05 | 10.44 | 0.17 | -9.18 | 29 | True |
| RandomForest | 0.10 | 4.16 | -0.14 | -13.48 | 23 | False |
| GradientBoosting | 0.00 | -5.04 | -0.60 | -13.86 | 61 | False |
| GradientBoosting | 0.02 | -3.01 | -0.49 | -13.86 | 42 | False |
| GradientBoosting | 0.05 | -1.00 | -0.50 | -9.75 | 25 | False |
| GradientBoosting | 0.10 | 15.55 | 0.50 | -7.50 | 18 | True |
| MLP | 0.00 | 0.65 | -0.37 | -11.08 | 100 | False |
| MLP | 0.02 | -3.26 | -0.59 | -11.57 | 76 | False |
| MLP | 0.05 | -3.59 | -0.62 | -11.57 | 49 | False |
| MLP | 0.10 | 2.85 | -0.25 | -9.75 | 40 | True |

Références sur la validation :

| index | rendement_total_% | sharpe | drawdown_max_% | transactions |
|---|---|---|---|---|
| Liquidités | 8.13 | — | 0.00 | 0.00 |
| Buy-and-hold | 4.42 | -0.10 | -13.01 | 1.00 |
| Risque seul (VaR99) | 1.53 | -0.25 | -13.00 | 22.00 |

Stratégie principale retenue et **gelée dans `reports/d06_selection.json` avant toute simulation du test** : **GradientBoosting + risque**, θ = 0.10 %, Sharpe net de validation 0.50.

## 4. Résultats nets sur le test (2025-01 → 2026-10)

459 séances. Toutes les stratégies sont simulées une seule fois avec les seuils gelés. « GradientBoosting sans filtre de risque » est un témoin : même signal, taille toujours 100 %.

| index | rendement_total_% | rendement_annuel_% | volatilite_annuelle_% | sharpe | drawdown_max_% | transactions | couts_usd | turnover_annuel | exposition_moyenne_% | pire_seance_% | VaR95_% | ES95_% |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Liquidités | 7.41 | 4.00 | 0.00 | — | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | 0.02 | -0.02 | -0.02 |
| Buy-and-hold | 37.63 | 19.17 | 17.10 | 0.88 | -13.64 | 1.00 | 99.92 | 0.50 | 100.00 | -5.48 | 1.50 | 2.24 |
| Risque seul (VaR99) | 33.31 | 17.10 | 13.57 | 0.94 | -12.00 | 66.00 | 1118.63 | 5.66 | 81.23 | -4.58 | 1.19 | 1.68 |
| hist_mean + risque | 33.31 | 17.10 | 13.57 | 0.94 | -12.00 | 66.00 | 1118.63 | 5.66 | 81.23 | -4.58 | 1.19 | 1.68 |
| ARIMA + risque | 2.17 | 1.19 | 11.97 | -0.17 | -13.15 | 231.00 | 16676.87 | 93.96 | 58.53 | -3.69 | 1.13 | 1.50 |
| SARIMAX + risque | 7.51 | 4.05 | 12.11 | 0.06 | -13.25 | 229.00 | 16624.59 | 92.98 | 58.68 | -3.69 | 1.15 | 1.50 |
| Ridge + risque | 29.08 | 15.05 | 11.90 | 0.91 | -12.00 | 51.00 | 1081.33 | 5.43 | 59.81 | -4.58 | 1.14 | 1.59 |
| RandomForest + risque | 25.62 | 13.34 | 9.18 | 0.98 | -8.77 | 54.00 | 2715.26 | 13.25 | 39.22 | -2.22 | 0.92 | 1.32 |
| GradientBoosting + risque | 16.24 | 8.61 | 7.42 | 0.62 | -4.43 | 30.00 | 1068.89 | 5.50 | 23.66 | -2.22 | 0.77 | 1.17 |
| MLP + risque | 22.66 | 11.86 | 11.61 | 0.69 | -10.78 | 61.00 | 2788.78 | 14.35 | 55.10 | -4.58 | 1.09 | 1.62 |
| GradientBoosting sans filtre de risque | 18.76 | 9.90 | 10.87 | 0.56 | -7.35 | 12.00 | 1283.49 | 6.49 | 32.24 | -2.80 | 1.00 | 1.77 |

![Capital](figures/d06_capital_test.png)

![Drawdown](figures/d06_drawdown_test.png)

### 4.1 Sensibilité aux coûts doublés

| index | rendement_total_% | sharpe | drawdown_max_% | transactions | couts_usd |
|---|---|---|---|---|---|
| Liquidités | 7.41 | — | 0.00 | 0.00 | 0.00 |
| Buy-and-hold | 37.50 | 0.88 | -13.64 | 1.00 | 199.63 |
| Risque seul (VaR99) | 31.94 | 0.90 | -12.20 | 66.00 | 2225.18 |
| hist_mean + risque | 31.94 | 0.90 | -12.20 | 66.00 | 2225.18 |
| ARIMA + risque | -13.87 | -0.95 | -21.06 | 231.00 | 30664.96 |
| SARIMAX + risque | -9.28 | -0.70 | -22.33 | 229.00 | 30574.70 |
| Ridge + risque | 27.79 | 0.86 | -12.20 | 51.00 | 2151.39 |
| RandomForest + risque | 22.59 | 0.84 | -8.82 | 54.00 | 5362.99 |
| GradientBoosting + risque | 15.06 | 0.55 | -4.48 | 30.00 | 2126.75 |
| MLP + risque | 19.49 | 0.56 | -10.93 | 61.00 | 5503.26 |
| GradientBoosting sans filtre de risque | 17.35 | 0.50 | -7.53 | 12.00 | 2551.29 |

![Coûts](figures/d06_couts.png)

### 4.2 Significativité économique face au buy-and-hold

Écart de rendement quotidien net (stratégie − buy-and-hold), annualisé ; p-value d'un bootstrap circulaire par blocs (10 séances, 2000 tirages) ; correction de Holm sur les 7 stratégies de modèles.

| index | ecart_annuel_% | ecart_sharpe | p_bootstrap | p_Holm |
|---|---|---|---|---|
| Liquidités | -15.080 | — | 0.167 | — |
| Risque seul (VaR99) | -2.295 | 0.061 | 0.309 | — |
| hist_mean + risque | -2.295 | 0.061 | 0.309 | 1.000 |
| ARIMA + risque | -17.110 | -1.051 | 0.009 | 0.063 |
| SARIMAX + risque | -14.298 | -0.817 | 0.012 | 0.072 |
| Ridge + risque | -4.276 | 0.026 | 0.427 | 1.000 |
| RandomForest + risque | -6.058 | 0.101 | 0.459 | 1.000 |
| GradientBoosting + risque | -10.466 | -0.260 | 0.286 | 1.000 |
| MLP + risque | -7.115 | -0.196 | 0.205 | 1.000 |
| GradientBoosting sans filtre de risque | -8.971 | -0.320 | 0.376 | — |

## 5. Stabilité par sous-période (variante B05)

| strategie | T1 | T2 | T3 | T4 |
|---|---|---|---|---|
| ARIMA + risque | -5.47 | 5.91 | -4.34 | 6.67 |
| Buy-and-hold | -1.75 | 15.86 | 3.37 | 16.97 |
| GradientBoosting + risque | 4.22 | 2.57 | 2.12 | 6.47 |
| GradientBoosting sans filtre de risque | 6.15 | 3.01 | 2.08 | 6.41 |
| Liquidités | 1.92 | 2.01 | 1.93 | 1.35 |
| MLP + risque | -0.45 | 8.15 | 5.60 | 7.89 |
| RandomForest + risque | 8.43 | 7.97 | -0.33 | 7.66 |
| Ridge + risque | -1.59 | 13.82 | 5.78 | 8.94 |
| Risque seul (VaR99) | -1.71 | 13.97 | 4.06 | 14.36 |
| SARIMAX + risque | -5.57 | 5.91 | 0.39 | 7.08 |
| hist_mean + risque | -1.71 | 13.97 | 4.06 | 14.36 |

Rendement net (%) de chaque sous-période, portefeuille non réinitialisé.

![Sous-périodes](figures/d06_sous_periodes.png)

## 6. Journal des transactions

Toutes les transactions du test sont dans `reports/d06_journal_trades.csv` (date d'exécution, sens, prix, quantité, montant, frais, glissement, poids avant/après, raison). Les décisions quotidiennes de la stratégie principale (signal, exposition max, poids cible, raison, valeur) sont dans `reports/d06_decisions_principale.csv` ; les courbes de capital dans `reports/d06_capital_test.csv`.

Premières transactions de la stratégie principale (30 au total) :

| date | sens | prix_ouverture | montant_usd | frais_usd | glissement_usd | poids_apres | raison |
|---|---|---|---|---|---|---|---|
| 2025-01-29 | achat | 141.81 | 77212.38 | 38.61 | 38.61 | 0.77 | achat : r̂ = +0.140 % > θ = 0.100 % |
| 2025-02-04 | achat | 141.54 | 11303.43 | 5.65 | 5.65 | 0.88 | reste investi : r̂ = -0.018 % ≥ −θ |
| 2025-02-11 | achat | 141.60 | 10425.46 | 5.21 | 5.21 | 0.99 | reste investi : r̂ = +0.037 % ≥ −θ |
| 2025-02-25 | vente | 143.56 | -100203.50 | 50.10 | 50.10 | 0.00 | vente : r̂ = -0.119 % < −θ |
| 2025-04-07 | achat | 128.34 | 40577.00 | 20.29 | 20.29 | 0.40 | achat : r̂ = +0.887 % > θ = 0.100 % |
| 2025-04-15 | vente | 135.45 | -42822.88 | 21.41 | 21.41 | 0.00 | vente : r̂ = -0.231 % < −θ |
| 2025-04-16 | achat | 134.59 | 45240.13 | 22.62 | 22.62 | 0.43 | achat : r̂ = +0.305 % > θ = 0.100 % |
| 2025-04-28 | achat | 134.71 | 13724.61 | 6.86 | 6.86 | 0.57 | reste investi : r̂ = -0.005 % ≥ −θ |
| 2025-05-01 | achat | 135.26 | 10718.45 | 5.36 | 5.36 | 0.67 | reste investi : r̂ = +0.047 % ≥ −θ |
| 2025-05-02 | vente | 135.24 | -11847.18 | 5.92 | 5.92 | 0.56 | reste investi : r̂ = +0.379 % ≥ −θ |

## 7. Contrôles (tests automatiques `tests/test_backtest.py`)

- **Frais et glissement** : un achat de 100 % coûte exactement 0,10 % du montant ; coûts doublés = 0,20 %.
- **Calendrier** : un poids décidé à la clôture t ne modifie le portefeuille qu'à l'ouverture de t+1, au prix d'ouverture.
- **Exposition** : poids toujours dans [0, 1], liquidités jamais négatives ; un poids cible hors bornes est refusé.
- **Absence de leakage** : modifier les prix ou les prévisions après une date ne change aucune décision ni valeur antérieure.
- **Buy-and-hold** : la valeur finale correspond au calcul à la main (prix d'ouverture initial, clôture finale, coût d'entrée).

## 8. Conclusions

1. **Stratégie principale (gelée sur la validation) : GradientBoosting + risque**, θ = 0.10 %. Sur le test : rendement net +16.2 % (+8.6 %/an), Sharpe 0.62, drawdown max -4.4 %, 30 transactions pour 1 069 USD de coûts.
2. **Sélection et sur-ajustement.** Le seuil et la stratégie principale ont été choisis parmi 28 combinaisons sur la validation (Sharpe 0.50). Sur le test, son Sharpe est 0.62 et elle se classe 5e sur 7 stratégies de modèles : son Sharpe reste inférieur à celui du buy-and-hold (0.88) ; être la meilleure sur la validation ne garantit pas d'être la meilleure hors échantillon.
3. **Buy-and-hold** : +37.6 % (+19.2 %/an), Sharpe 0.88, drawdown max -13.6 %. **Liquidités** : +7.4 % (taux sans risque supposé).
4. **Significativité économique (angle B05).** 3 stratégie(s) sur 7 ont un Sharpe net supérieur au buy-and-hold (hist_mean + risque, Ridge + risque, RandomForest + risque); aucune ne s'en distingue significativement après correction de Holm (p ajustée ≥ 5 %).
5. **Risque seul** (toujours investi, taille réduite quand la VaR99 prévue monte) : Sharpe 0.94, drawdown max -12.0 % contre -13.6 % pour le buy-and-hold, avec 66 transactions. C'est le seul usage des modèles qui ne repose pas sur la prévision du rendement.
6. **Coûts doublés** : le Sharpe de la stratégie principale passe de 0.62 à 0.55 ; celui du buy-and-hold de 0.88 à 0.88 (une seule transaction).
7. **Stabilité (variante B05)** : la stratégie principale fait mieux que le buy-and-hold dans 1 sous-période(s) sur 4. Un avantage présent dans toutes les sous-périodes serait un indice de robustesse.
8. **Prévision du rendement contre gestion du risque.** Avec le même signal, le filtre de risque fait passer le drawdown max de -7.3 % à -4.4 % et le Sharpe de 0.56 à 0.62. Le meilleur Sharpe de test parmi les stratégies de modèles (constaté après coup, donc non sélectionnable) est RandomForest + risque (0.98), à comparer à 0.94 pour « risque seul » qui n'utilise aucune prévision du rendement.
9. **Réponse à la question B05.** Après coûts, aucune stratégie fondée sur la prévision du rendement ne bat le buy-and-hold de façon significative, et les modèles les plus actifs (ARIMA, SARIMAX) sont pénalisés par les frais. La complexité n'apporte pas de gain économique démontré ; l'apport le plus net vient de la gestion du risque de D04, qui réduit l'exposition et le drawdown sans prévoir le rendement.

## 9. Limites

- 459 séances de test seulement, sur un seul actif : les écarts de Sharpe ont une forte incertitude.
- Coûts fixes en pourcentage ; pas d'impact de marché ni de frais minimum ; actions fractionnaires.
- Taux sans risque constant (hypothèse), non téléchargé.
- La valeur finale est calculée à la clôture, sans liquidation finale (les coûts de sortie ne sont pas déduits).
- Les seuils θ sont choisis sur la validation : ce choix est gelé, mais une grille plus fine ou une autre règle pourraient donner d'autres résultats.

_Durée d'exécution : 1 s._
