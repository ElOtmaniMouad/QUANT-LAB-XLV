# D08 — Paper trading (XLV)

Rapport généré par `python -m src.paper`. Binôme B05. Argent fictif uniquement : aucun courtier, aucune clé d'API.

## 1. Cadre

- **Stratégie suivie (gelée en D06)** : GradientBoosting + risque, θ = 0.10 %. Gel le 2026-12-01.
- **Règle** : à plat, achat si r̂ > θ ; investi, vente totale si r̂ < −θ ; taille = exposition max de D04 (VaR99 ≤ 2 % du capital).
- **Prévisions** : gradient boosting de D05 et GARCH(1,1)-t de D04, mêmes hyperparamètres et même graine, ré-estimés toutes les 21 séances sur les seules données antérieures.
- **Exécution** : décision après la clôture, ordre à l'ouverture suivante au prix brut ; frais 0,05 % + glissement 0,05 % ; dividendes versés en liquidités ; liquidités rémunérées 4 %/an (hypothèse).
- **Données** : `data/snapshots/XLV_SPY_1d_20261208.csv` (SHA-256 `04411a07a436a319…`), dernière séance 2026-12-08.
- **Capital initial** : 100 000 USD fictifs.

## 2. Journal officiel (séances après le gel)

**5 séance(s) documentée(s) sur 5 exigées** ✅

| date_seance | decide_le | r_prevu_% | exposition_max | poids_cible | ordre | quantite | prix | frais_usd | dividendes_usd | valeur_usd | raison |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-12-02 | 2026-12-01 | 0.00 | 0.63 | 0.00 | aucun | 0.00 | 182.01 | 0.00 | 0.00 | 100 015.56 | reste à plat : r̂ = +0.002 % ≤ θ |
| 2026-12-03 | 2026-12-02 | 0.04 | 0.62 | 0.00 | aucun | 0.00 | 182.94 | 0.00 | 0.00 | 100 031.13 | reste à plat : r̂ = +0.042 % ≤ θ |
| 2026-12-04 | 2026-12-03 | 0.04 | 0.64 | 0.00 | aucun | 0.00 | 184.87 | 0.00 | 0.00 | 100 046.70 | reste à plat : r̂ = +0.042 % ≤ θ |
| 2026-12-07 | 2026-12-04 | 0.04 | 0.63 | 0.00 | aucun | 0.00 | 186.40 | 0.00 | 0.00 | 100 062.27 | reste à plat : r̂ = +0.042 % ≤ θ |
| 2026-12-08 | 2026-12-07 | 0.04 | 0.68 | 0.00 | aucun | 0.00 | 185.13 | 0.00 | 0.00 | 100 077.85 | reste à plat : r̂ = +0.042 % ≤ θ |

**État du portefeuille après la séance du 2026-12-08** : valeur 100 077.85 USD (+0.08 %)  liquidités 100 077.85 USD  0.0000 parts XLV.

## 3. Prochain ordre (décidé à la dernière clôture)

- Séance d'exécution : **2026-12-09** (ouverture), décidé après la clôture du 2026-12-08.
- Rendement prévu r̂ = -0.048 % ; σ prévue = 1.14 % ; VaR99 = 2.83 % ; exposition max = 71.7 %.
- **Poids cible : 0.0 %** — reste à plat : r̂ = -0.048 % ≤ θ.
- Modèles estimés sur les données antérieures au 2026-12-02.

### Pourquoi r̂ se répète d'une séance à l'autre

- **Le modèle ne change pas entre deux ré-estimations.** Il est ré-estimé toutes les 21 séances ; celui en vigueur l'a été sur les données antérieures au 2026-12-02, et il sert à toutes les séances du bloc.
- **Ses prévisions sont constantes par morceaux.** Le gradient boosting additionne 50 arbres de profondeur 2 : chaque arbre range la séance dans une de ses feuilles, et r̂ est la somme des valeurs de ces feuilles. Tant que les variables restent du même côté des seuils de découpe, r̂ est identique.
- **Une configuration domine.** Sur les 250 dernières séances, ce modèle ne donne que 64 valeurs distinctes ; la plus fréquente, r̂ = +0.042 %, revient 139 fois (56%). Variables les plus utilisées : `tendance_ma50`, `tendance_ma200`, `xlv_r_lag1`.
- **Conséquence.** Sur ces séances, r̂ dépasse θ = 0.10 % dans 3.2% des cas et passe sous −θ dans 8.0% des cas : la règle gelée est sélective, et une suite de séances sans ordre est son fonctionnement normal, pas une panne. Le seuil θ n'est pas modifié pour autant (ce serait une nouvelle version de la stratégie).

## 4. Rejeu des séances antérieures au gel (non comptées)

Les séances de la période « paper » (après la fin du test, le 30/10/2026) mais antérieures au gel de la stratégie n'ont servi à aucun choix ; elles sont rejouées avec exactement le même moteur pour vérifier son fonctionnement. Elles ne comptent pas dans les cinq séances.

21 séances  du 2026-11-02 au 2026-12-01 : valeur finale 100 327.37 USD (+0.33 %) contre 97 790.56 USD (-2.21 %) pour le buy-and-hold ; 0 ordre(s) exécuté(s).

| date_seance | decide_le | r_prevu_% | exposition_max | poids_cible | ordre | quantite | prix | frais_usd | dividendes_usd | valeur_usd | raison | valeur_buy_and_hold_usd |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2026-11-02 | 2026-10-30 | -0.13 | 0.70 | 0.00 | aucun | 0.00 | 184.69 | 0.00 | 0.00 | 100 015.56 | reste à plat : r̂ = -0.133 % ≤ θ | 99 851.42 |
| 2026-11-03 | 2026-11-02 | -0.23 | 0.75 | 0.00 | aucun | 0.00 | 183.68 | 0.00 | 0.00 | 100 031.13 | reste à plat : r̂ = -0.228 % ≤ θ | 99 537.69 |
| 2026-11-04 | 2026-11-03 | -0.21 | 0.79 | 0.00 | aucun | 0.00 | 187.71 | 0.00 | 0.00 | 100 046.70 | reste à plat : r̂ = -0.205 % ≤ θ | 102 588.41 |
| 2026-11-05 | 2026-11-04 | -0.40 | 0.60 | 0.00 | aucun | 0.00 | 191.46 | 0.00 | 0.00 | 100 062.27 | reste à plat : r̂ = -0.397 % ≤ θ | 100 019.10 |
| 2026-11-06 | 2026-11-05 | -0.35 | 0.53 | 0.00 | aucun | 0.00 | 181.28 | 0.00 | 0.00 | 100 077.85 | reste à plat : r̂ = -0.348 % ≤ θ | 99 959.60 |
| 2026-11-09 | 2026-11-06 | -0.41 | 0.57 | 0.00 | aucun | 0.00 | 186.42 | 0.00 | 0.00 | 100 093.43 | reste à plat : r̂ = -0.408 % ≤ θ | 101 869.00 |
| 2026-11-10 | 2026-11-09 | -0.16 | 0.56 | 0.00 | aucun | 0.00 | 187.89 | 0.00 | 0.00 | 100 109.01 | reste à plat : r̂ = -0.160 % ≤ θ | 102 166.50 |
| 2026-11-11 | 2026-11-10 | -0.16 | 0.59 | 0.00 | aucun | 0.00 | 187.39 | 0.00 | 0.00 | 100 124.59 | reste à plat : r̂ = -0.159 % ≤ θ | 102 204.36 |
| 2026-11-12 | 2026-11-11 | -0.30 | 0.63 | 0.00 | aucun | 0.00 | 190.17 | 0.00 | 0.00 | 100 140.17 | reste à plat : r̂ = -0.304 % ≤ θ | 101 598.55 |
| 2026-11-13 | 2026-11-12 | 0.00 | 0.66 | 0.00 | aucun | 0.00 | 188.45 | 0.00 | 0.00 | 100 155.76 | reste à plat : r̂ = +0.004 % ≤ θ | 102 150.27 |
| 2026-11-16 | 2026-11-13 | -0.02 | 0.70 | 0.00 | aucun | 0.00 | 190.51 | 0.00 | 0.00 | 100 171.35 | reste à plat : r̂ = -0.018 % ≤ θ | 101 625.59 |
| 2026-11-17 | 2026-11-16 | -0.17 | 0.73 | 0.00 | aucun | 0.00 | 185.72 | 0.00 | 0.00 | 100 186.94 | reste à plat : r̂ = -0.173 % ≤ θ | 100 197.60 |
| 2026-11-18 | 2026-11-17 | -0.04 | 0.71 | 0.00 | aucun | 0.00 | 183.69 | 0.00 | 0.00 | 100 202.53 | reste à plat : r̂ = -0.037 % ≤ θ | 97 996.11 |
| 2026-11-19 | 2026-11-18 | 0.09 | 0.62 | 0.00 | aucun | 0.00 | 180.40 | 0.00 | 0.00 | 100 218.13 | reste à plat : r̂ = +0.091 % ≤ θ | 95 989.35 |
| 2026-11-20 | 2026-11-19 | -0.00 | 0.58 | 0.00 | aucun | 0.00 | 179.00 | 0.00 | 0.00 | 100 233.73 | reste à plat : r̂ = -0.004 % ≤ θ | 95 870.34 |
| 2026-11-23 | 2026-11-20 | -0.39 | 0.62 | 0.00 | aucun | 0.00 | 177.25 | 0.00 | 0.00 | 100 249.33 | reste à plat : r̂ = -0.386 % ≤ θ | 97 049.52 |
| 2026-11-24 | 2026-11-23 | -0.54 | 0.63 | 0.00 | aucun | 0.00 | 179.65 | 0.00 | 0.00 | 100 264.93 | reste à plat : r̂ = -0.536 % ≤ θ | 99 916.33 |
| 2026-11-25 | 2026-11-24 | -0.27 | 0.53 | 0.00 | aucun | 0.00 | 184.26 | 0.00 | 0.00 | 100 280.54 | reste à plat : r̂ = -0.274 % ≤ θ | 99 353.78 |
| 2026-11-27 | 2026-11-25 | -0.12 | 0.57 | 0.00 | aucun | 0.00 | 183.24 | 0.00 | 0.00 | 100 296.15 | reste à plat : r̂ = -0.122 % ≤ θ | 99 635.05 |
| 2026-11-30 | 2026-11-27 | 0.04 | 0.60 | 0.00 | aucun | 0.00 | 184.53 | 0.00 | 0.00 | 100 311.76 | reste à plat : r̂ = +0.043 % ≤ θ | 99 148.24 |
| 2026-12-01 | 2026-11-30 | 0.04 | 0.64 | 0.00 | aucun | 0.00 | 183.35 | 0.00 | 0.00 | 100 327.37 | reste à plat : r̂ = +0.037 % ≤ θ | 97 790.56 |

![Capital](figures/d08_paper_capital.png)

## 5. Intégrité

- Le journal officiel est en **ajout seul** : une séance écrite n'est jamais recalculée, et l'ordre exécuté est celui enregistré la veille dans `reports/d08_etat_portefeuille.json`.
- Les empreintes SHA-256 des fichiers qui définissent la stratégie sont enregistrées au premier lancement ; si l'une change, le moteur s'arrête (nouvelle version à signaler).

| fichier | sha256 |
|---|---|
| configs/strategy.yaml | 54ba9b902c8982b7… |
| reports/d06_selection.json | 6ee332ff80fc7ece… |
| reports/d05_selection.json | 9a8f50a268de9f0e… |
| reports/d04_selection.json | e71bd646149963f5… |
| configs/paper.yaml | 47e62b5eab24d0b5… |

## 6. Routine quotidienne

Chaque soir de bourse, après 22 h 30 (heure de Paris) :

```bash
python -m src.data collect
python -m src.paper
```

Les preuves exportées sont `reports/d08_paper_journal.csv`, `reports/d08_prochain_ordre.json`, `reports/d08_etat_portefeuille.json` et ce rapport ; l'espace « 06 — Paper Trading » de l'application les affiche.
