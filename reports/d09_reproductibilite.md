# D09 — Tests et reproductibilité

> Fichier généré par `python -m src.reproducibility`. Ne pas modifier à la main : relancer la commande.

## 1. Environnement

- Python 3.9.6 (CPython), Darwin 27.2.0 (arm64)
- Code : commit `acaa172f45` sur la branche `main` — **modifications locales non commitées**
- Versions exactes : `requirements-lock.txt` ; versions des dépendances directes : `reports/d09_environnement.json`.

| paquet | version |
|---|---|
| pandas | 2.3.3 |
| numpy | 2.0.2 |
| yfinance | 1.2.0 |
| matplotlib | 3.9.4 |
| scikit-learn | 1.6.1 |
| torch | 2.8.0 |
| PyYAML | 6.0.3 |
| pytest | 8.4.2 |
| statsmodels | 0.14.6 |
| scipy | 1.13.1 |
| arch | 7.2.0 |
| streamlit | 1.50.0 |
| plotly | 7.1.0 |

## 2. Contrôles d'intégrité

Sans ré-exécution : empreintes des snapshots, snapshot unique, provenance des sélections gelées, empreintes de la stratégie gelée du paper trading.

| controle | statut | detail |
|---|---|---|
| snapshot XLV_SPY_1d_20261116.csv | OK | SHA-256 d80d6249f3dcebd0… |
| snapshot XLV_SPY_1d_20261120.csv | OK | SHA-256 fafbdeb67699b6be… |
| snapshot XLV_SPY_1d_20261201.csv | OK | SHA-256 0f7153bf2c646522… |
| snapshot XLV_SPY_1d_20261204.csv | OK | SHA-256 b0f748e659f0a578… |
| snapshot XLV_SPY_1d_20261205.csv | OK | SHA-256 132e92cbba685d7b… |
| snapshot XLV_SPY_1d_20261207.csv | OK | SHA-256 fbd98d428c37f60a… |
| snapshot XLV_SPY_1d_20261208.csv | OK | SHA-256 04411a07a436a319… |
| snapshot fixé dans chaque configuration | OK | data.yaml=XLV_SPY_1d_20261116.csv, models.yaml=XLV_SPY_1d_20261116.csv, risk.yaml=XLV_SPY_1d_20261116.csv, ml.yaml=XLV_SPY_1d_20261116.csv, strategy.yaml=XLV_SPY_1d_20261116.csv |
| D02 : audit réalisé sur le snapshot figé | OK | rapport d02_data_audit.md contient l'empreinte du snapshot figé |
| D03 : sélection produite sur le snapshot figé | OK | XLV_SPY_1d_20261116.csv (gel 2026-11-18T14:50:10Z) |
| D04 : sélection produite sur le snapshot figé | OK | XLV_SPY_1d_20261116.csv (gel 2026-11-22T23:36:43Z) |
| D05 : sélection produite sur le snapshot figé | OK | XLV_SPY_1d_20261116.csv (gel 2026-11-25T15:18:28Z) |
| D06 : sélection produite sur le snapshot figé | OK | XLV_SPY_1d_20261116.csv (gel 2026-12-01T22:44:54Z) |
| D08 : empreintes de la stratégie gelée | OK | fichiers identiques à ceux enregistrés au début du paper trading |
| reports/ identique au dernier commit | OK | aucun fichier officiel modifié localement |

## 3. Ré-exécution complète

Le projet est copié dans un dossier temporaire ; les pipelines y sont relancés dans l'ordre de la chaîne (D02 → D03 → D04 → D05 → D06 → D08), chacun lisant les sorties régénérées des précédents. Chaque fichier régénéré est comparé au fichier officiel de `reports/`, qui n'est jamais réécrit.

- **identique** : même contenu octet pour octet ;
- **équivalent** : seuls diffèrent des temps de calcul, des horodatages ou le dernier chiffre affiché ;
- **figure différente** : pixels différents (polices, version de matplotlib) — avertissement, non bloquant ;
- **écart** / **absent** : résultat non reproduit.

| livrable | secondes | identique | équivalent |
|---|---|---|---|
| D02 | 1.5 | 3 | 0 |
| D03 | 34.6 | 13 | 1 |
| D04 | 3.3 | 18 | 1 |
| D05 | 117.6 | 11 | 3 |
| D06 | 1.4 | 14 | 0 |
| D08 | 2.4 | 5 | 1 |

Détail fichier par fichier : `reports/d09_verification.csv`.

## 4. Verdict

**Résultats reproduits** : aucun contrôle bloquant, aucun écart.
