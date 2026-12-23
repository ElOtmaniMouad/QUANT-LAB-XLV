# D07 — Application Web (Streamlit)

Binôme B05 · XLV (benchmark SPY). L'application réunit les livrables D02 à D06 dans les six espaces demandés par le
cahier. Elle fonctionne **sans réseau** en mode DEMO, à partir du snapshot gelé et des résultats gelés de `reports/`.

## Lancer l'application

Depuis le dossier du projet, avec l'environnement activé :

```bash
pip install -r requirements.txt     # D07 ajoute streamlit et plotly
```

```bash
streamlit run app.py
```

L'application s'ouvre sur http://localhost:8501. Pour vérifier qu'elle fonctionne sans navigateur :

```bash
python -m pytest tests/test_app.py   # résultat attendu : 25 passed, ~4 s
```

## Pièces du livrable

| Pièce | Fichier |
|---|---|
| Point d'entrée (barre latérale, mode DEMO, provenance, navigation `st.navigation`) | [`app.py`](../../app.py) |
| Une page par espace (une adresse par espace, ex. `/backtesting`) | [`views/`](../../views/) |
| La synthèse et les six espaces | [`src/app/pages.py`](../../src/app/pages.py) |
| Couche de données (lectures, provenance, entraînement en direct, signaux, backtest exploratoire) | [`src/app/loaders.py`](../../src/app/loaders.py) |
| Graphiques Plotly (titres et unités) | [`src/app/charts.py`](../../src/app/charts.py) |
| Thème (mêmes couleurs que les graphiques) | [`.streamlit/config.toml`](../../.streamlit/config.toml) |
| Tests (données, graphiques, exécution de chaque espace avec `AppTest`) | [`tests/test_app.py`](../../tests/test_app.py) |

## Les six espaces

| Espace | Ce qu'on peut faire |
|---|---|
| **Synthèse** (page d'accueil) | Question de recherche, réponse et chiffres clés de D02 à D09 (lus dans `reports/d10_chiffres_cles.json`, paper trading lu en direct dans le journal D08), avec un lien vers l'espace qui détaille chaque bloc. |
| **01 — Market Data** | Choisir XLV et/ou SPY et une période ; prix, volume, rendements, performance cumulée ; périodes train/validation/test/paper ; provenance du snapshot (source, date, SHA-256 vérifié) ; 36 contrôles qualité de D02 ; **mise à jour contrôlée** : téléchargement d'un nouveau snapshot daté, seulement hors mode DEMO et après confirmation. |
| **02 — Model Laboratory** | Comparer les références, ARIMA/SARIMAX (D03), Ridge, forêt, boosting et MLP (D05) sur la validation ou le test ; stabilité par sous-période T1 à T4 (variante B05) ; prévisions datées, gain cumulé d'erreur, résidus ; grille d'hyperparamètres et parcimonie. **Entraîner en direct** un ARIMA(p,0,q), un SARIMAX ou un Ridge sur le train et l'évaluer sur la validation. |
| **03 — Risk Management** | Volatilité conditionnelle (3 GARCH et 3 références), VaR et ES à 95/99 % avec les dépassements, backtests de la VaR au niveau choisi, paramètres estimés, contrainte d'exposition (VaR99 ≤ 2 % du capital), calculateur de VaR/ES en USD. |
| **04 — Trading Strategy** | Règle écrite de D06 ; choix du modèle et du seuil θ (par défaut : la stratégie gelée) ; dernier signal daté avec décision, poids cible, **quantité cible** et **motif** ; historique des signaux exportable. Rester en liquidités est toujours possible. |
| **05 — Backtesting** | Résultats gelés de D06 : courbes de capital, drawdown, statistiques nettes, coûts doublés, significativité face au buy-and-hold, **journal des opérations** exportable. Onglet d'exploration : rejouer une variante (modèle, θ, filtre de risque, coûts, bande) face au buy-and-hold. |
| **06 — Paper Trading** | État du portefeuille fictif, progression vers les 5 séances, courbe interactive face au buy-and-hold XLV sur les mêmes séances, prochain ordre, routine du soir, journal exportable (`reports/d08_paper_journal.csv`). |

## Principes

- **Mode DEMO par défaut** : snapshot `XLV_SPY_1d_20261116.csv` (celui de D04–D06), sans réseau. Le mode « Snapshot le plus récent » permet de télécharger un nouveau snapshot.
- **Les résultats officiels ne sont jamais modifiés** : l'entraînement en direct, les signaux à seuil modifié et les backtests exploratoires restent en mémoire. Un test vérifie que `reports/` est identique avant et après l'exécution de chaque espace.
- **Lisible pour un non-spécialiste** : les tableaux affichent des libellés en français, des unités (%, USD) et des info-bulles sur les indicateurs (Sharpe, drawdown, Kupiec…). Les exports CSV gardent les noms de colonnes bruts des rapports.
- **Provenance visible** : la barre latérale indique sur quel snapshot chaque livrable a été gelé et signale toute incohérence.
- **Parcours continu** : données → variables → modèles → règle de décision → moteur de simulation, avec les mêmes fichiers que D02–D06.

## Parcours conseillé pour la démonstration

1. **Market Data** : montrer la provenance, le SHA-256 vérifié et les contrôles qualité.
2. **Model Laboratory** : ratio face à la marche aléatoire, puis entraîner un ARIMA(3,0,2) en direct.
3. **Risk Management** : VaR99 du GARCH-t et ses 3 dépassements sur le test.
4. **Trading Strategy** : dernier signal daté de la stratégie gelée et son motif.
5. **Backtesting** : courbe de capital contre le buy-and-hold, puis le journal des opérations.
6. **Paper Trading** : état du portefeuille et journal (complété en D08).

## Limites

Les modèles lourds (forêt, boosting, MLP en walk-forward) ne sont pas ré-entraînés dans l'application : leurs prévisions
gelées sont affichées, et l'entraînement en direct se limite aux modèles rapides (ARIMA, SARIMAX, Ridge). L'application
est prévue pour un usage local ; l'hébergement sur Streamlit Community Cloud est facultatif.
