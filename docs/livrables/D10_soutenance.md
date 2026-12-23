# D10 — Rapport final, soutenance et démonstration

Binôme B05 · XLV (benchmark SPY). D10 rassemble les livrables D02 à D09 pour répondre à la question B05 :
**les modèles complexes apportent-ils quelque chose face à des références simples sur un secteur défensif ?**

Réponse courte : **pas pour prévoir le rendement, oui pour gérer le risque.** Le détail est dans le rapport final.

## Pièces du livrable

| Pièce | Fichier |
|---|---|
| Rapport final (généré à partir des résultats gelés) | [`reports/d10_rapport_final.md`](../../reports/d10_rapport_final.md) |
| Figure de synthèse (stabilité de la prévision, stratégies) | `reports/figures/d10_synthese.png` |
| Chiffres clés, source unique du rapport et de la présentation | [`reports/d10_chiffres_cles.json`](../../reports/d10_chiffres_cles.json) |
| Générateur du rapport | [`src/final_report.py`](../../src/final_report.py) |
| **Présentation finale de soutenance** (mise en page Canva, 15 diapositives, notes de l'orateur) | `soutenance/QUANT-LAB-XLV_soutenance_canva.pptx` |
| Vidéo de démonstration de l'application (4 min, sous-titrée, sans son, non répertoriée sur YouTube) | [youtu.be/gQryCkGxoro](https://youtu.be/gQryCkGxoro) |
| Présentation générée à partir des chiffres clés (15 diapositives) | `soutenance/QUANT-LAB-XLV_soutenance_D10.pptx` |
| Générateur de la présentation | [`soutenance/build_deck.js`](../../soutenance/build_deck.js) |
| Tests (chiffres identiques aux résultats gelés, sections, présentation) | [`tests/test_final_report.py`](../../tests/test_final_report.py) |

Le rapport et la présentation générée ne contiennent **aucun chiffre recopié à la main** : `src/final_report.py` lit les fichiers
gelés de `reports/` (D02 à D09) et écrit `reports/d10_chiffres_cles.json`, que lit `soutenance/build_deck.js`. Un test
vérifie que chaque chiffre lu par la présentation existe dans ce fichier.

La présentation finale (Canva), elle, **n'est ni régénérée ni contrôlée automatiquement** par `src.preflight` : ses chiffres
ont été comparés au rapport final le 23 décembre 2026. Si les résultats changent, la mettre à jour à la main.

## Régénérer le rapport et la présentation

```bash
python -m src.final_report                       # ~3 s, sans réseau
```

```bash
cd soutenance && npm install && npm run build    # Node.js 18+ ; écrit QUANT-LAB-XLV_soutenance_D10.pptx
```

À refaire **après chaque séance de paper trading** : la section D08 du rapport et la diapositive 11 se mettent à jour
seules (nombre de séances, valeur du portefeuille, ordres).

Ouvrir la présentation avec **PowerPoint**. Keynote n'importe pas les graphiques natifs (diapositives 6, 8 et 9 vides).

## Avant la soutenance (liste de contrôle)

`python -m src.preflight` vérifie toute cette liste en une commande (~30 s) et répond **PRÊT** ou **PAS PRÊT**, avec la
commande qui corrige chaque échec : modifications commitées, snapshots cités tous commités, empreintes SHA-256,
nombre de séances de paper trading, rapport et présentation au niveau du journal, application hors ligne, tests.
`--rapide` saute les tests ; `--complet` ajoute la reproductibilité complète (~4 min). Le script ne modifie rien.

1. **Paper trading** : au moins 5 séances officielles. Chaque soir de bourse, après la clôture de New York :
   bouton **« Lancer la routine du soir »** de l'espace « 06 — Paper Trading » de l'application (mode « Snapshot le plus
   récent »), ou `python -m src.routine` ; la routine collecte, audite le nouveau snapshot, joue la séance, puis régénère le rapport et la présentation. Si l'audit signale une anomalie bloquante, la séance n'est pas jouée : `python -m src.clean --apply` (ou une nouvelle collecte), puis `python -m src.routine --sans-collecte`. Le journal compte **5 séances**
   (2, 3, 4, 7 et 8 décembre 2026, aucun ordre : la règle reste en liquidités) : l'objectif des 5 séances est atteint.
2. `python -m src.final_report`, puis `cd soutenance && npm run build` : chiffres à jour.
3. `python -m pytest` et `python -m src.reproducibility` : tout vert, verdict « reproductible ».
4. `streamlit run app.py` **sans réseau** (mode DEMO) : la synthèse et les six espaces s'ouvrent.
5. Commiter le journal D08, le rapport et la présentation régénérés.

## Plan de la soutenance (~20 min + questions)

| Temps | Diapositives | Message |
|---|---|---|
| 2 min | 1–2 | La question B05 et la réponse en une page |
| 3 min | 3–5 | Démarche, protocole (choisir avant de tester), données figées |
| 6 min | 6–10 | Prévision (aucun gain), stabilité (signe changeant), risque (VaR fiable), stratégies, coûts |
| 5 min | 11–12 | Paper trading, puis **démonstration de l'application** |
| 2 min | 13–14 | Reproductibilité, limites |
| 1 min | 15 | Conclusion et pistes |

Les notes de l'orateur de chaque diapositive donnent les chiffres à citer.

## Scénario de démonstration (5 minutes)

Lancer `streamlit run app.py` avant la soutenance ; garder la barre latérale sur le mode **DEMO** (aucun réseau).

| # | Espace | Action | Ce qu'il faut dire |
|---|---|---|---|
| 0 | Synthèse (page d'accueil) | Lire la question, la réponse, puis les cinq blocs, de haut en bas | La réponse en un écran : aucun modèle significatif (0/8), VaR fiable (3 dépassements), stratégie moins risquée mais moins rentable que le buy-and-hold. |
| 1 | 01 — Market Data | Montrer « Provenance » puis « Qualité des données (D02) » | Snapshot figé, empreinte SHA-256 vérifiée, 36 contrôles, aucun échec. |
| 2 | 02 — Model Laboratory | Onglet « Comparaison des modèles gelés », échantillon **test**, puis « Stabilité par sous-période » | Tous les ratios sont autour de 1 : aucun écart significatif, et aucun modèle ne bat la marche aléatoire dans les quatre sous-périodes. |
| 3 | 02 — Model Laboratory | Onglet « Entraîner un modèle en direct », ARIMA / SARIMAX, « Entraîner et évaluer » | Le modèle est ré-estimé sur le train et évalué sur la validation, sans toucher aux résultats officiels. |
| 4 | 03 — Risk Management | Échantillon test, niveau 99, « Backtests de la VaR 99 % sur le test » (ligne bleue) | GARCH(1,1)-t : 3 dépassements à 99 % pour 4,6 attendus. |
| 5 | 04 — Trading Strategy | « Dernier signal daté » | La règle, le poids cible et le motif ; rester en liquidités est une décision. |
| 6 | 05 — Backtesting | « Résultats gelés (D06) », courbe de capital et « Journal des opérations » | Après coûts, le buy-and-hold reste devant ; la stratégie gelée a le plus petit drawdown. |
| 7 | 06 — Paper Trading | « État du portefeuille » et sa courbe, « Prochain ordre », journal | Stratégie gelée par empreinte, journal en ajout seul, séances postérieures au gel ; la courbe compare au buy-and-hold sur les mêmes séances. |

Plan B si l'application ne démarre pas : la diapositive 12 et la figure `reports/figures/d10_synthese.png`.

## Questions probables

- **Ridge prévoit le bon sens 55,8 % du temps : n'est-ce pas un signal ?** p brute 0,009, mais 0,063 après correction
  de Holm, et rien de tel en validation : une hypothèse à tester sur des séances nouvelles, pas un résultat.
- **Pourquoi la stratégie gelée et pas la meilleure du test (forêt, Sharpe 0,98) ?** La choisir après avoir vu le test
  serait du sur-ajustement ; le protocole impose de choisir sur la validation.
- **Pourquoi l'ARIMA avait-il l'air bon sur le train ?** L'autocorrélation venait du krach de mars 2020 ; elle disparaît
  quand on retire 2020 (`reports/d03_robustesse_covid.csv`).
- **Et avec des coûts doublés ?** Sharpe de la stratégie gelée 0,62 → 0,55 ; « risque seul » 0,94 → 0,90 (rapport, section 5).
- **Les résultats sont-ils reproductibles ?** `python -m src.reproducibility` relance toute la chaîne : 70 fichiers
  comparés, 0 écart (D09).
