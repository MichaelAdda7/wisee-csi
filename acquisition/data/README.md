# Données d'acquisition WISEE

Réorganisées le 09/12/2026 : **un dossier par date**, un sous-dossier quand le montage change, et des prises toutes nommées **`<activité>_<NNN>`** (numérotées dans l'ordre chronologique).

```
data/
├── README.md      ce fichier
├── index.csv      UNE LIGNE PAR PRISE (toutes dates) : activité, détail, zone, sens, nb de RX,
│                  nb de personnes, durée, trames/s et pertes par RX, qualité, ancien chemin
└── <AAAA-MM-JJ>/[<variante>/]<activité>_<NNN>/
        RX1.csv … RXn.csv   129 colonnes sans en-tête : timestamp_ms + 64 sous-porteuses LLTF (im, re)
        labels.csv          debut_ms, fin_ms, debut_s, fin_s, etiquette, detail (1 ligne si pas de scénario)
        protocole.json      activite, detail, zone, sens, nb_rx, nb_personnes, ancien_chemin (+ scénario détaillé)
        summary.json        trames/s, pertes, synchronisation des RX (enregistrement brut)
```

**Activités** : `vide`, `debout`, `assis`, `marche`, `chute`, `s-asseoir`, `se-lever`, `s-allonger`, `localisation` (16 repères, ordre dans `detail`), `allers-retours`, `aveugle` (vérité non notée), `positions-aveugle` (16 cases inconnues), `test` (essais techniques).
Les personnes ne sont plus distinguées dans les noms (ancien sujet éventuel dans `protocole.json`). Exception : le 10/11, `Npers` = **nombre de personnes dans la pièce**.

**Qualité** (`index.csv`) : `ok` si toutes les pertes ≤ 5 %, `degradee` au-delà, `inutilisable` si < 100 trames. Pour les prises courtes du 07/12, `fps_RXn` est calculé sur la prise recoupée.

Exemple Python : toutes les chutes du montage S au milieu, en bonne qualité :

```python
import pandas as pd
idx = pd.read_csv('acquisition/data/index.csv', dtype=str)
sel = idx[(idx.activite == 'chute') & (idx.variante == 'S_milieu') & (idx.qualite == 'ok')]
# dossier d'une prise : 'acquisition/data/' + sel.chemin
```

## Contenu

| Date | Variante | RX | Prises | Qualité (ok / dégradée / inutilisable) | Description |
|---|---|---|---|---|---|
| 2026-10-14 | 1RX_gain_fixe | 1 | assis 1 · marche 1 · vide 1 | 3 / 0 / 0 | 1 récepteur en liaison série, gain figé |
| 2026-10-14 | 1RX_gain_libre | 1 | assis 1 · marche 1 · test 2 · vide 1 | 4 / 1 / 0 | 1 récepteur en liaison série, gain automatique (essais techniques, puis vide / marche / assis) |
| 2026-10-14 | 2RX | 2 | marche 2 · test 1 · vide 2 | 5 / 0 / 0 | 2 récepteurs en série, S au centre ; marche entre S et RX1 / RX2 |
| 2026-10-21 | — | 2 | debout 2 · marche 2 | 3 / 1 / 0 | 2 récepteurs, soutenance intermédiaire (répétition 12 h + passage devant le jury) |
| 2026-11-04 | — | 3 | marche 1 · test 1 · vide 2 | 3 / 1 / 0 | 3 récepteurs sans fil (UDP). `vide_002` = référence (pièce vraiment vide) ; `vide_001` début perturbé |
| 2026-11-10 | 1pers | 4 | assis 50 · chute 50 · debout 50 · marche 15 · vide 2 | 0 / 149 / 18 | 4 RX UDP, prises de 8 s, 1 personne. Pertes Wi-Fi élevées : voir `qualite` |
| 2026-11-10 | 2pers | 4 | debout 20 · marche 16 | 0 / 35 / 1 | 4 RX UDP, 2 personnes dans la pièce |
| 2026-11-10 | 4pers | 4 | debout 20 · marche 16 | 0 / 36 / 0 | 4 RX UDP, 4 personnes dans la pièce |
| 2026-11-10 | 5pers | 4 | assis 15 · debout 20 · marche 20 | 0 / 49 / 6 | 4 RX UDP, 5 personnes dans la pièce |
| 2026-12-01 | — | 4 | localisation 6 · vide 2 | 0 / 8 / 0 | salle de classe, 4 RX, S en position 1. Localisation : 16 repères, ordres 1 à 6 |
| 2026-12-07 | S_milieu | 4 | allers-retours 1 · assis 9 · aveugle 8 · chute 32 · debout 7 · localisation 3 · marche 8 · positions-aveugle 1 · s-allonger 6 · s-asseoir 6 · se-lever 8 · vide 15 | 72 / 32 / 0 | salle de classe, 4 RX, **S au milieu** du carré 4 × 4 m. Prises de 20 s (top à 8 s), 32 chutes, localisation, tests à l'aveugle |
| 2026-12-07 | S_position1 | 4 | allers-retours 1 · vide 5 | 5 / 1 / 0 | salle de classe, 4 RX, S en position 1 (matin) |
| 2026-12-09 | S_milieu_ancien_firmware | 4 | test 17 | 0 / 0 / 17 | tests de réception, ancien firmware : RX qui décrochent tour à tour (voir `2026-12-09/README.md`) |
| 2026-12-09 | S_milieu | 4 | test 4 | 0 / 4 / 0 | tests après **reflash (format binaire)** : RX2-4 ≈ 91 trames/s, < 1,1 % de pertes ; RX1 encore faible |

**Total : 454 prises.**

Les README de séance (journal, plans de prises, montage, repères) sont dans le dossier de leur date. Ils citent parfois les anciens noms de dossiers : la colonne `ancien_chemin` de `index.csv` donne la correspondance.

## Ajouter des prises

Enregistrer sur le PC avec `python/enregistrer_classe.py`, puis `python/copier_vers_depot.py <campagne>` : il range les nouvelles prises au format ci-dessus (numéros à la suite) et régénère `index.csv` (`python/index_data.py`).
