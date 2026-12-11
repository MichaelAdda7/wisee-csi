# Détection de chute en temps réel — modèle v2 (09/12)

Détecteur prêt à brancher dans une interface graphique. Il reçoit les trames UDP des 4 RX et, toutes les 0,5 s,
donne l'état de la pièce (**vide / immobile / mouvement**) et la probabilité de chute. Une **alerte** est
levée quand P(chute) ≥ 0,05 ; l'état affiché est alors « chute » pendant 10 s.
La chute est signalée environ 5 s après qu'elle a eu lieu.

## Lancer

Depuis ce dossier, avec Python 3.12+ et `pip install numpy scipy scikit-learn joblib` :

```
python temps_reel.py                         # écoute l'UDP 5005 (AP -> PC)
python temps_reel.py --rejouer ../acquisition/data/2026-12-07/S_milieu/chute_001   # sans ESP32
```

Options : `--seuil 0.3` (moins de fausses alertes, quelques chutes ratées en plus), `--bip`,
`--map 192.168.4.203=RX1 ...` (IP -> RX, si des cartes sont échangées dans la pièce), `--udp 5005`.
Le pré-traitement vient du dépôt (`csi_preprocess.py`, `acquisition/python/wisee_csi`), trouvé automatiquement.

Le modèle est un pickle scikit-learn (entraîné avec scikit-learn 1.9.1, numpy 2.5.4) : prendre une version
proche, et ne charger que des modèles produits par l'équipe.

## Brancher une interface

**Le plus simple : lire le journal.** Chaque analyse (toutes les 0,5 s) ajoute une ligne à
`journaux/journal_temps_reel_<date_heure>.csv` :

| colonne | valeurs |
|---|---|
| `heure` | HH:MM:SS |
| `posture` | `vide`, `immobile`, `mouvement`, `chute` (10 s après une alerte), ou `signal_insuffisant` / `analyse_impossible` |
| `etat_piece` | état lissé sans la chute : `vide` / `immobile` / `mouvement` |
| `p_chute` | probabilité de chute, 0 à 1 |
| `evenement` | `ALERTE CHUTE` sur la ligne de l'alerte (sinon vide, ou le message d'erreur) |
| `fps_RX1..4` | trames reçues par seconde par RX (moins de 40 : signal faible) |

**Ou appeler le modèle dans le code** : `temps_reel.main()` montre la boucle complète. Les briques sont :
`udp_reader` (réception, texte et binaire WSE1), `analyse(bufs, ck, cp, cfg)` -> `(état brut, P(chute))`,
puis `suivi_simple.SuiviSimple(seuil).update(t, état, p)` -> `(état à afficher, "ALERTE CHUTE" ou None)`.

## Résultats (prises jamais vues à l'entraînement)

| | chutes détectées | fausses alertes |
|---|---|---|
| collecte du 09/12 (chutes en marchant, debout, de la chaise ; après : reste au sol, bouge, se relève) | 19 / 24 | 4 / 13 gestes trompeurs (chaise, s'allonger...) |
| séance du 07/12 (3 personnes) | 29 / 32 | 10 / 59 prises |
| test en direct du 09/12 | 3 / 3 | – |

Détail : `results_modele_v2.txt`. Point faible : la chute suivie d'un relevé immédiat.

## Fichiers

| fichier | rôle |
|---|---|
| `temps_reel.py` | détecteur temps réel (à lancer) |
| `modele_complet_v2.joblib` | modèle : état (forêt aléatoire) + chute (gradient boosting) |
| `chute_v3.py` | caractéristiques de chute (énergie, vitesse, changement de position, RX, forme) |
| `suivi_simple.py` | état affiché + alerte |
| `train_chute.py`, `train_posture_v2.py`, `dataset_wisee.py`, `modele_complet.py` | fonctions communes |
| `modele_v2.py` | réentraînement (07/12 + collecte n° 2 ; les données de la collecte ne sont pas dans ce dépôt) |
