# D08 — Paper trading

Binôme B05 · XLV (benchmark SPY). Simulation de la stratégie gelée en D06 sur de **nouvelles séances réelles**,
avec de l'argent fictif : aucun courtier, aucune clé d'API, aucun versement. Le rapport est généré par le code :
[`reports/d08_paper_trading.md`](../../reports/d08_paper_trading.md).

## Routine quotidienne (au moins 5 séances)

Chaque soir de bourse, après la clôture de New York (22 h 30, heure de Paris), avec l'environnement activé :

```bash
python -m src.data collect     # (réseau) nouveau snapshot daté, SHA-256 enregistré
```

```bash
python -m src.paper            # exécute l'ordre de la veille, journalise la séance, décide le suivant
```

Le cahier demande au moins cinq séances documentées **après le gel de la stratégie** (`reports/d06_selection.json`,
gelé le 01/12/2026). La première séance officielle est le **mercredi 2 décembre 2026** ; la cinquième, le **mardi 8 décembre**,
a été jouée : l'objectif est atteint (5 séances, aucun ordre, la règle reste en liquidités). Une absence d'ordre n'est pas un échec si la règle l'impose.

## Pièces du livrable

| Pièce | Fichier |
|---|---|
| Paramètres (snapshot, séances officielles, prix bruts, dividendes, ré-estimation) | [`configs/paper.yaml`](../../configs/paper.yaml) |
| Moteur de paper trading | [`src/paper.py`](../../src/paper.py) |
| Journal officiel (une ligne par séance : signal daté, ordre fictif, quantité, prix, frais, dividendes, état, raison) | [`reports/d08_paper_journal.csv`](../../reports/d08_paper_journal.csv) |
| Prochain ordre, décidé à la dernière clôture | [`reports/d08_prochain_ordre.json`](../../reports/d08_prochain_ordre.json) |
| État du portefeuille et empreintes de la stratégie gelée | [`reports/d08_etat_portefeuille.json`](../../reports/d08_etat_portefeuille.json) |
| Rejeu des séances antérieures au gel (non comptées) | [`reports/d08_rejeu_journal.csv`](../../reports/d08_rejeu_journal.csv) |
| Rapport et figure | `reports/d08_paper_trading.md`, `reports/figures/d08_paper_capital.png` |
| Snapshot utilisé | `data/snapshots/XLV_SPY_1d_20261201.csv` (+ manifeste) |
| Tests | [`tests/test_paper.py`](../../tests/test_paper.py) |

```bash
python -m pytest tests/test_paper.py   # résultat attendu : 13 passed, ~5 s
```

L'espace « 06 — Paper Trading » de l'application (`streamlit run app.py`) affiche le journal, l'état du portefeuille,
le prochain ordre et le rejeu, avec export CSV.

## Ce que fait le moteur, séance par séance

1. **Ouverture** : exécute l'ordre décidé la veille, tel qu'il a été enregistré (prix d'ouverture brut, frais 0,05 % +
   glissement 0,05 %, bande de rééquilibrage de 10 points).
2. **Dans la journée** : verse les dividendes détachés en liquidités ; les liquidités rapportent 4 %/an (hypothèse de D06).
3. **Clôture** : valorise le portefeuille et écrit la ligne du journal.
4. **Après la clôture** : prévoit la séance suivante avec les modèles gelés (gradient boosting de D05, GARCH(1,1)-t de D04,
   ré-estimés toutes les 21 séances sur les seules données antérieures) et applique la règle de D06 : à plat, acheter si
   r̂ > 0,10 % ; investi, tout vendre si r̂ < −0,10 % ; taille = exposition max (VaR99 ≤ 2 % du capital).

## Garanties

- **Mêmes modèles que D04/D05** : un test vérifie que le moteur reproduit les prévisions gelées du test (écart < 10⁻⁶).
- **Pas d'information future** : modifier les prix après le jour de décision ne change pas la prévision.
- **Ajout seul** : une séance écrite n'est jamais recalculée ; relancer le moteur ne modifie pas le journal.
- **Stratégie gelée** : les empreintes SHA-256 de `configs/strategy.yaml`, `configs/paper.yaml` et des sélections D04–D06
  sont enregistrées au premier lancement ; si l'une change, le moteur s'arrête (toute adaptation = nouvelle version).

## Situation au 01/12/2026

- **Journal officiel** : 0 séance (le gel date du 01/12). **Premier ordre**, décidé après la clôture du 01/12 pour
  l'ouverture du 02/12 : **rester en liquidités** (r̂ = +0,002 % ≤ θ ; exposition max 63 %).
- **Rejeu** des 21 séances du 02/11 au 01/12 (période postérieure au test, jamais utilisée pour un choix, mais antérieure
  au gel) : la règle n'a jamais déclenché d'achat ; portefeuille +0,33 % (taux sans risque) contre −2,21 % pour le buy-and-hold.
