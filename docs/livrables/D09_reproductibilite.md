# D09 — Tests et reproductibilité

Binôme B05 · XLV (benchmark SPY). D09 vérifie qu'un tiers peut reconstruire l'environnement, relancer toute la chaîne
D02 → D08 sans réseau et retrouver les résultats livrés. Le rapport est généré par le code :
[`reports/d09_reproductibilite.md`](../../reports/d09_reproductibilite.md).

## Reproduire le projet depuis zéro

```bash
git clone https://github.com/ElOtmaniMouad/QUANT-LAB-XLV.git && cd QUANT-LAB-XLV
```

```bash
python3 -m venv .venv && source .venv/bin/activate
```

```bash
pip install -r requirements-lock.txt     # versions exactes ; requirements.txt garde les bornes minimales
```

```bash
python -m pytest                          # résultat attendu : 215 passed, ~20 s
```

```bash
python -m src.reproducibility             # ~4 min : relance D02 → D08 dans une copie et compare à reports/
```

```bash
python -m src.reproducibility --quick     # quelques secondes : contrôles d'intégrité seulement, aucun fichier écrit
```

Aucune commande n'a besoin d'internet : toutes partent du snapshot figé `data/snapshots/XLV_SPY_1d_20261116.csv`
(SHA-256 vérifié à chaque chargement). Seules `python -m src.data collect` (nouvelle collecte) et la routine quotidienne
du paper trading utilisent le réseau.

## Pièces du livrable

| Pièce | Fichier |
|---|---|
| Environnement exact (80 paquets, Python 3.9.6) | [`requirements-lock.txt`](../../requirements-lock.txt) |
| Dépendances directes (bornes minimales) | [`requirements.txt`](../../requirements.txt) |
| Vérification de la reproductibilité (intégrité + ré-exécution complète) | [`src/reproducibility.py`](../../src/reproducibility.py) |
| Tests de D09 (snapshot unique, sélections idempotentes, comparateur, environnement) | [`tests/test_reproducibility.py`](../../tests/test_reproducibility.py) |
| Rapport généré | [`reports/d09_reproductibilite.md`](../../reports/d09_reproductibilite.md) |
| Comparaison fichier par fichier | [`reports/d09_verification.csv`](../../reports/d09_verification.csv) |
| Contrôles d'intégrité | [`reports/d09_integrite.csv`](../../reports/d09_integrite.csv) |
| Environnement de l'exécution (Python, système, commit, versions) | [`reports/d09_environnement.json`](../../reports/d09_environnement.json) |

## Ce que vérifie `python -m src.reproducibility`

1. **Intégrité, sans ré-exécution** : empreinte SHA-256 de chaque snapshot ; même snapshot fixé dans `configs/data.yaml`,
   `models.yaml`, `risk.yaml`, `ml.yaml` et `strategy.yaml` ; sélections gelées D03–D06 et audit D02 produits sur ce
   snapshot ; empreintes de la stratégie gelée enregistrées par le paper trading D08 ; `reports/` identique au dernier commit.
2. **Ré-exécution complète** : le projet est copié dans un dossier temporaire et les pipelines y sont relancés dans
   l'ordre de la chaîne, chacun lisant les sorties régénérées des précédents :

   | Livrable | Commande relancée |
   |---|---|
   | D02 | `python -m src.quality` |
   | D03 | `python -m src.econometrics` |
   | D04 | `python -m src.risk_management` |
   | D05 | `python -m src.ml_pipeline` |
   | D06 | `python -m src.strategy_pipeline` |
   | D08 | `python -m src.paper --snapshot <snapshot de la dernière séance journalisée>` |

   Chaque fichier régénéré (CSV, JSON, Markdown, PNG) est comparé au fichier officiel de `reports/`, qui n'est jamais
   réécrit : **identique** (octet pour octet), **équivalent** (seuls diffèrent des temps de calcul, des horodatages ou
   le dernier chiffre affiché), **figure différente** (avertissement : polices, version de matplotlib), **écart** ou
   **absent** (échec). La commande se termine avec le code 1 au moindre écart.

## Corrections apportées par D09

La vérification a trouvé deux défauts de reproductibilité, corrigés dans le code :

- **D02 et D03 lisaient le snapshot le plus récent** de `data/snapshots/`, alors que D04–D06 lisent le snapshot figé.
  Depuis que D08 ajoute un snapshot par séance, relancer `python -m src.quality` ou `python -m src.econometrics`
  changeait les résultats gelés (par exemple, la sélection D03 était recalculée sur `XLV_SPY_1d_20261120.csv`).
  Le snapshot est maintenant fixé dans `configs/data.yaml` et `configs/models.yaml` ; un autre snapshot s'audite
  explicitement avec `python -m src.quality --snapshot <chemin>`. Un test interdit `latest_snapshot` dans les pipelines gelés.
- **Relancer un pipeline « regelait » sa sélection** : `frozen_at_utc` prenait l'heure de la relance, même quand la
  sélection était inchangée. Cela modifiait l'empreinte SHA-256 des fichiers surveillés par le paper trading (D08 s'arrête
  alors) et, pour D06, la date de gel qui définit les séances officielles de D08. `write_frozen_selection` (dans
  `src/data.py`) garde désormais la date de gel d'origine si le contenu est identique : une relance qui reproduit la
  même sélection laisse le fichier identique octet pour octet.

## Environnement

- Python 3.9.6 (macOS, arm64) ; le README annonçait Python 3.11+, corrigé en « 3.9 ou plus récent ».
- Graines fixées : `seed: 20261125` (D05 : forêt, boosting, MLP PyTorch) et `seed: 20261201` (bootstrap de D06) ;
  `PYTHONHASHSEED=0` pendant la vérification.
- Les temps de calcul (D05 : `secondes_*`, `ms_par_refit` ; « Durée d'exécution » des rapports) dépendent de la machine :
  ils sont exclus de la comparaison.

## Limites

- La vérification est faite sur une machine (macOS arm64). Sur un autre processeur ou une autre bibliothèque BLAS, de
  très petits écarts numériques sont possibles ; la comparaison tolère un écart d'une unité sur le dernier chiffre écrit,
  pas davantage.
- Les figures PNG peuvent différer d'un système à l'autre (polices) sans que les données changent : c'est un
  avertissement, pas un échec.
- La collecte (`python -m src.data collect`) n'est pas reproductible par nature : Yahoo Finance peut réviser l'historique.
  C'est la raison des snapshots datés et de leur empreinte SHA-256.
