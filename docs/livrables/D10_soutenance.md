# D10 — Rapport final, présentation et démonstration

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
| **Présentation finale de soutenance** (mise en page Canva, 15 diapositives) | `soutenance/QUANT-LAB-XLV_soutenance_canva.pptx` |
| Vidéo du README et de la démonstration de l'application (5 min, commentée, non répertoriée sur YouTube) | [youtu.be/c274tTLCbrM](https://youtu.be/c274tTLCbrM) |
| Vidéo de la présentation de soutenance (7 min, commentée, non répertoriée sur YouTube) | [youtu.be/TJTZZIHJL4s](https://youtu.be/TJTZZIHJL4s) |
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

## Vérifier que le projet est à jour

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
