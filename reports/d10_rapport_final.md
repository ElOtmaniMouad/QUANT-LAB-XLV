# QUANT LAB — Rapport final (D10)

**Analyse et trading quantitatif de l'ETF XLV (Health Care Select Sector SPDR Fund)**  
Binôme B05 : EL OTMANI Mouad · Seyid Ahmed SALEM — Module Trading Intelligent, Faculté des Sciences de Rabat, Université Mohammed V (encadrant : M. Tawfik Masrour), 2026–2027.

> Fichier généré par `python -m src.final_report` à partir des résultats gelés de `reports/` (D02 à D09). Ne pas modifier à la main : relancer la commande.

## Résumé

**Question (variante B05).** Les modèles complexes apportent-ils quelque chose face à des références simples sur un secteur relativement défensif ? Nous l'avons testée sur XLV (benchmark SPY), en données journalières de 2017 à 2026, avec un protocole unique : apprentissage 2018–2022, choix des réglages 2023–2024, test final de 459 séances (2025-01 → 2026-10) découpé en quatre sous-périodes, décisions après la clôture et exécution à l'ouverture suivante, coûts de 0,10 % par côté.

**Réponse.**

1. **Prévoir le rendement : non.** Aucun modèle (ARIMA, SARIMAX, Ridge, forêt, boosting, MLP) ne bat significativement la marche aléatoire. Le meilleur, Ridge, a une erreur égale à 0,997 fois celle de r̂ = 0 (p ajustée de Holm = 1,00).
2. **Prévoir le risque : oui.** Le GARCH(1,1)-t donne une VaR 99 % bien calibrée sur le test (3 dépassements pour 4,6 attendus, zone verte de Bâle).
3. **Gagner de l'argent avec la prévision : non démontré.** Après coûts, aucune stratégie de modèle ne bat le buy-and-hold de façon significative. La stratégie principale, gelée sur la validation (GradientBoosting + risque), gagne +16,2 % contre +37,6 % pour le buy-and-hold, avec un drawdown réduit (−4,4 % contre −13,6 %).
4. **L'apport utile vient de la gestion du risque.** Toujours investi mais avec une taille pilotée par la VaR, « risque seul » obtient un Sharpe de 0,94 (buy-and-hold : 0,88) et un drawdown de −12,0 %, sans aucune prévision du rendement.

Sur ce secteur défensif, la complexité ne se justifie pas pour prévoir le rendement ; elle se justifie, modestement, pour mesurer et limiter le risque.

## 1. Cadre et démarche

| Livrable | Contenu | Détail |
|---|---|---|
| D02 | Collecte, snapshot daté et figé (SHA-256), 36 contrôles qualité | `README_D02.md` |
| D03 | Références simples, ARIMA, SARIMA, SARIMAX, diagnostics | `reports/d03_econometrie.md` |
| D04 | ARCH-LM, GARCH(1,1), volatilité, VaR, ES, backtests | `reports/d04_risque.md` |
| D05 | Ridge, forêt aléatoire, gradient boosting, MLP | `reports/d05_ml_dl.md` |
| D06 | Règles de trading, moteur d'ordres, résultats nets de coûts | `reports/d06_strategie.md` |
| D07 | Application Streamlit (synthèse et six espaces, mode DEMO hors ligne) | `README_D07.md` |
| D08 | Paper trading de la stratégie gelée sur des séances nouvelles | `reports/d08_paper_trading.md` |
| D09 | Tests, environnement figé, vérification de la reproductibilité | `reports/d09_reproductibilite.md` |

Principes appliqués à tous les livrables :

- **Choisir avant de tester.** Chaque choix (ordre ARIMA, modèle GARCH, hyperparamètres, seuil de trading) est fait sur la validation et écrit dans un fichier `d0X_selection.json` avant la première prévision du test.
- **Pas d'information future.** Une prévision pour la séance t n'utilise que des données connues à la clôture de t-1 ; les modèles sont ré-estimés toutes les 21 séances sur les seules données passées (walk-forward). Des tests vérifient que modifier les données futures ne change aucune prévision passée.
- **Toujours comparer à des références simples** : marche aléatoire (r̂ = 0), moyenne historique, moyenne mobile ; buy-and-hold et liquidités pour les stratégies.
- **Stabilité (variante B05)** : chaque résultat est aussi mesuré dans les quatre sous-périodes du test (T1 = 2025 S1, T2 = 2025 S2, T3 = 2026 S1, T4 = juillet–octobre 2026).

## 2. Données (D02)

- Source : Yahoo Finance via `yfinance`, XLV et SPY, prix ajustés des dividendes. Snapshot figé `data/snapshots/XLV_SPY_1d_20261116.csv` (SHA-256 `d80d6249f3dcebd0…`, vérifié à chaque chargement).
- 2 481 séances par ticker, du 2017-01-03 au 2026-11-13 ; l'année 2017 sert seulement à amorcer les variables retardées.
- 36 contrôles qualité automatiques : 33 OK, 3 informations (rendements extrêmes de mars 2020, conservés et signalés), 0 échec.
- Cible commune à D03 et D05 : le rendement logarithmique de XLV de la séance suivante.

## 3. Prévision du rendement (D03 et D05)

Test final, 459 séances. Ratio = RMSE du modèle / RMSE de la marche aléatoire (< 1 = meilleur). « Sens » = part des séances où le signe du rendement est bien prévu. p (DM) : test de Diebold-Mariano contre la marche aléatoire ; p (Holm) : même test corrigé pour la comparaison de plusieurs modèles.

| Modèle | Famille | RMSE (%) | Ratio | Sens | p (DM) | p (Holm) | T1–T4 < 1 | Paramètres |
|---|---|---|---|---|---|---|---|---|
| Marche aléatoire (r̂ = 0) | Référence | 1,0776 | 1,000 | 51,0 % | — | — | — | 0 |
| Moyenne historique | Référence | 1,0760 | 0,999 | 51,0 % | 0,34 | 1,00 | 3/4 | 0 |
| Moyenne mobile 60 j | Référence | 1,0840 | 1,006 | 49,9 % | 0,27 | 1,00 | 2/4 | 0 |
| ARIMA(3,0,2) | Économétrie | 1,0930 | 1,014 | 51,4 % | 0,18 | 1,00 | 0/4 | 7 |
| SARIMAX (+ SPY t-1) | Économétrie | 1,0931 | 1,014 | 50,8 % | 0,17 | 1,00 | 0/4 | 8 |
| Ridge | ML | 1,0748 | 0,997 | 55,8 % | 0,48 | 1,00 | 3/4 | 21 |
| Forêt aléatoire | ML | 1,0791 | 1,001 | 51,9 % | 0,90 | 1,00 | 2/4 | 1492 |
| Gradient boosting | ML | 1,0773 | 1,000 | 52,3 % | 0,98 | 1,00 | 2/4 | 256 |
| MLP (PyTorch) | DL | 1,0804 | 1,003 | 52,7 % | 0,68 | 1,00 | 1/4 | 177 |

![Synthèse](figures/d10_synthese.png)

Lecture :

- **Aucun gain significatif.** 2 modèle(s) ML/DL sur 4 ont un ratio inférieur à 1 (Ridge, Gradient boosting), mais aucun écart n'est significatif (aucun après correction de Holm). Les modèles économétriques font légèrement moins bien que la marche aléatoire (ARIMA : 1,014).
- **Pas de stabilité.** Aucun modèle ne bat la marche aléatoire dans les quatre sous-périodes. L'avantage, quand il existe, change de signe d'une période à l'autre : c'est la signature du bruit, pas d'un signal exploitable.
- **Ce qui ressemblait à une structure venait de 2020.** L'autocorrélation trouvée sur le train (qui a fait retenir l'ARIMA(3,0,2)) disparaît quand on retire le krach Covid (`reports/d03_robustesse_covid.csv`).
- **Seul indice favorable : la direction de Ridge** (55,8 % de bons sens, test de Pesaran-Timmermann p brute = 0,009). Il ne résiste pas à la correction de Holm (p = 0,063) et n'existait pas en validation : c'est une hypothèse, pas un résultat.
- **Parcimonie.** ARIMA : 7 paramètres ; ML/DL : de 21 à 1 492 ; marche aléatoire : aucun. Pour un résultat équivalent, la complexité n'est pas justifiée.

## 4. Risque (D04)

La volatilité de XLV arrive en grappes (effet ARCH significatif sur le train). Le GARCH(1,1) la prévoit à partir du dernier choc et de la variance de la veille ; la VaR est la perte qu'on ne dépasse qu'un jour sur 100 (99 %).

| Modèle (VaR 99 %, test) | Dépassements | Attendus | Kupiec p | Zone Bâle |
|---|---|---|---|---|
| GARCH(1,1)-N | 6 | 4,6 | 0,53 | vert |
| GARCH(1,1)-t | 3 | 4,6 | 0,43 | vert |
| GJR-GARCH(1,1)-t | 3 | 4,6 | 0,43 | vert |
| EWMA (λ=0,94) | 4 | 4,6 | 0,78 | vert |
| Normale constante | 7 | 4,6 | 0,29 | vert |
| Simulation historique 250 j | 10 | 4,6 | 0,028 | jaune |

- Modèle retenu sur la validation : **GARCH(1,1)-t** (loi de Student : queues plus épaisses que la normale). 5 modèles sur 6 restent en zone verte à 99 % ; la simulation historique, trop lente à réagir, passe en zone jaune.
- Pour la prévision de la volatilité, le gain des GARCH sur EWMA ou une volatilité constante est faible et non significatif sur le test : la structure est réelle, mais son avantage hors échantillon est modeste.
- Usage dans la stratégie : on investit au plus la fraction du capital telle que la VaR 99 % de la position reste ≤ 2 % du capital. La position baisse quand le risque prévu monte.

## 5. Stratégie et backtest (D06)

Capital fictif 100 000 USD, positions longues ou liquidités, ni levier ni vente à découvert. Règle commune : à plat, acheter si r̂ > θ ; investi, tout vendre si r̂ < −θ ; taille donnée par la VaR. Coûts 0,10 % par côté (frais + glissement), liquidités rémunérées 4 %/an. Stratégie principale choisie sur la validation : **GradientBoosting + risque**, θ = 0,10 %.

| Stratégie | Rendement net | Sharpe | Sharpe, coûts ×2 | Drawdown max | Transactions | Coûts (USD) | p (Holm) vs B&H | T1–T4 > B&H |
|---|---|---|---|---|---|---|---|---|
| Buy-and-hold | +37,6 % | 0,88 | 0,88 | −13,6 % | 1 | 100 | — | — |
| Risque seul (VaR99) | +33,3 % | 0,94 | 0,90 | −12,0 % | 66 | 1 119 | — | 2/4 |
| **GradientBoosting + risque** | +16,2 % | 0,62 | 0,55 | −4,4 % | 30 | 1 069 | 1,00 | 1/4 |
| Ridge + risque | +29,1 % | 0,91 | 0,86 | −12,0 % | 51 | 1 081 | 1,00 | 2/4 |
| RandomForest + risque | +25,6 % | 0,98 | 0,84 | −8,8 % | 54 | 2 715 | 1,00 | 1/4 |
| MLP + risque | +22,7 % | 0,69 | 0,56 | −10,8 % | 61 | 2 789 | 1,00 | 2/4 |
| ARIMA + risque | +2,2 % | −0,17 | −0,95 | −13,1 % | 231 | 16 677 | 0,063 | 0/4 |
| SARIMAX + risque | +7,5 % | 0,06 | −0,70 | −13,2 % | 229 | 16 625 | 0,072 | 0/4 |
| Liquidités | +7,4 % | — | — | 0,0 % | 0 | 0 | — | 1/4 |

- **Aucune stratégie de modèle ne bat le buy-and-hold de façon significative** (aucune après correction de Holm). 3 sur 7 ont un Sharpe supérieur (hist_mean + risque, Ridge + risque, RandomForest + risque), sans que l'écart se distingue du hasard.
- **La stratégie principale protège mais rapporte moins** : +16,2 %, drawdown −4,4 %, exposition moyenne 24 %. Elle bat le buy-and-hold dans 1 sous-période(s) sur 4.
- **Les coûts tuent les modèles trop actifs** : ARIMA + risque fait 231 transactions et paie 16 677 USD de coûts, pour +2,2 %.
- **« Risque seul » est la meilleure idée simple** : Sharpe 0,94, drawdown −12,0 %, sans prévoir le rendement.

## 6. Application (D07)

L'application Streamlit (`streamlit run app.py`) s'ouvre sur une page de synthèse (la question, les chiffres clés de D02 à D09 et l'état du paper trading), puis réunit les livrables dans six espaces : Market Data, Model Laboratory, Risk Management, Trading Strategy, Backtesting et Paper Trading, chacun à sa propre adresse. Elle fonctionne hors ligne en mode DEMO sur le snapshot figé, affiche la provenance de chaque résultat (snapshot, SHA-256) et ne modifie jamais les résultats officiels : l'entraînement en direct (ARIMA, SARIMAX, Ridge) et les backtests exploratoires restent en mémoire. L'espace Paper Trading compare, séance par séance, le portefeuille fictif au buy-and-hold XLV, et la routine du soir s'y lance d'un clic. Les tableaux affichent unités et explications des indicateurs. Le scénario de démonstration est dans `README_D10.md`.

## 7. Paper trading (D08)

La stratégie principale a été gelée le 2026-12-01 (empreintes SHA-256 de la règle et des sélections). Les séances officielles commencent le 2026-12-02 ; chaque soir, le moteur exécute l'ordre décidé la veille au prix d'ouverture brut, verse les dividendes, valorise à la clôture puis décide l'ordre suivant. Le journal est en ajout seul.

- **4 séance(s) officielle(s)** journalisée(s), jusqu'au 2026-12-07 : 0 ordre(s) exécuté(s), valeur du portefeuille 100 062 USD.
- Objectif non encore atteint : au moins 5 séances (4/5). Lancer chaque soir `python -m src.data collect` puis `python -m src.paper`, puis relancer `python -m src.final_report`.
- Prochain ordre (séance du 2026-12-08) : poids cible 0 % — reste à plat : r̂ = +0.042 % ≤ θ.
- Rejeu, non compté, des 21 séances du 2026-11-02 au 2026-12-01 (après le test, avant le gel) : 0 ordre(s), portefeuille +0,33 % contre −2,21 % pour le buy-and-hold. La règle reste à plat tant que la prévision ne dépasse pas θ.

## 8. Tests et reproductibilité (D09)

- Environnement figé (`requirements-lock.txt`, Python 3.9.6) ; graines fixées pour les forêts, le boosting, le réseau de neurones et le bootstrap.
- `python -m pytest` : suite de tests automatiques (données, absence de fuite d'information, modèles, moteur d'ordres, application, paper trading, reproductibilité).
- `python -m src.reproducibility` relance toute la chaîne D02 → D08 dans une copie du projet : 70 fichiers comparés, 64 identiques octet pour octet, 6 équivalents (temps de calcul, horodatages), 0 écart. Contrôles d'intégrité : 11/11 OK.
- D09 a corrigé deux défauts : D02/D03 lisaient le snapshot le plus récent au lieu du snapshot figé, et une relance « regelait » les sélections (date de gel modifiée).

## 9. Limites

- Un seul actif, une seule fréquence, un horizon d'une séance ; 459 séances de test : seuls des écarts assez grands sont détectables. L'absence de significativité n'est pas la preuve qu'aucun signal n'existe, seulement qu'on n'en détecte pas ici.
- Grilles d'hyperparamètres volontairement petites ; LSTM et TCN (facultatifs) non explorés.
- Coûts fixes en pourcentage, sans impact de marché ; actions fractionnaires ; taux sans risque constant (hypothèse).
- Données Yahoo Finance (API non officielle) : historique révisable, d'où les snapshots datés et leur empreinte.
- Paper trading court par construction : quelques séances ne permettent aucune conclusion statistique ; il prouve que la chaîne fonctionne en conditions réelles, pas que la stratégie est rentable.

## 10. Conclusion

Sur XLV, le rendement quotidien se comporte presque comme un bruit à moyenne constante : ni l'économétrie ni l'apprentissage automatique ne le prévoient mieux que « demain ressemblera en moyenne à hier », et l'avantage apparent d'un modèle change de signe d'une sous-période à l'autre. Le risque, lui, est prévisible : un GARCH(1,1)-t fournit une VaR fiable, et l'utiliser pour dimensionner la position améliore le couple rendement/risque sans aucune prévision du rendement. La réponse à la question B05 est donc : **pas pour prévoir le rendement, oui pour gérer le risque.**

Pistes : tester la règle « risque seul » sur d'autres ETF sectoriels, allonger le paper trading, et confirmer ou infirmer l'indice directionnel de Ridge sur des séances nouvelles plutôt que par une recherche supplémentaire sur le même échantillon.

## Annexe — reproduire ce rapport

```bash
pip install -r requirements-lock.txt
python -m pytest
python -m src.reproducibility
python -m src.final_report
```

_Généré le 2026-12-08 à partir du commit `01cd5dd65f` (vérification D09)._
