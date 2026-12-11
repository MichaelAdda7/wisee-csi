# Protocole d'une séance de calibration et de test de la localisation

Mis à jour le 09/12, après le reflash des RX (format binaire WSE1) et l'inversion de RX1 et RX3.

Le modèle de localisation **s'apprend le jour même**, sur des prises où l'on connaît la case
(les « ordres »). Il marche bien (75 à 80 % de cases justes le 07/12) tant que **le montage ne bouge
pas** entre la calibration et l'utilisation. Il tombe au hasard dès qu'un récepteur est déplacé,
réorienté, redémarré ou rebranché. Une calibration ne sert donc que pour le montage du jour.

Durée : environ 30 min d'installation, puis 45 min de mesures (1 h 15 avec la 2e personne).

## 1. Installation (une seule fois, puis on ne touche plus à rien)

- **Émetteur S au centre** de la grille 4 × 4 m, à 1 m – 1,20 m de haut, sur un support qui n'est pas en métal.
- **Un récepteur par coin**, toujours le même, avec une étiquette sur chaque table. Montage actuel
  (RX1 et RX3 inversés par rapport au 07/12, à confirmer sur place) :
  **RX1 en D4, RX2 en D1, RX3 en A1, RX4 en A4**.
  Aucune table en métal. Tous les récepteurs à la même hauteur.
- **Point d'accès `wisee_ap`** : toujours au même endroit, noté sur la fiche. Ilyes recommande
  le centre, à côté de S. S'il reste près d'un RX, vérifier que le RX le plus loin reçoit bien (étape 1).
- **Antennes verticales, scotchées**, pour qu'on ne les tourne pas par accident.
- **Alimentation sur secteur**, pas sur batterie : un redémarrage change le gain de la carte.
- **Ordre d'allumage** (firmware du 09/12) : point d'accès, puis S, puis les 4 RX
  **pièce vide**. Chaque RX fixe son gain sur les 100 premières trames de S : personne dans la
  pièce pendant ces quelques secondes. **Ne plus rien débrancher de la séance.**
- **PC** connecté au Wi-Fi `WISEE_CSI`, mot de passe **`A_DEFINIR`** (nouveau depuis le 09/12).
  PC et opérateur à 2 m au moins des récepteurs, hors des diagonales, toujours au même endroit.
- **Personne d'autre dans la pièce.** Téléphones en mode avion, aucun partage de connexion.
- Noter sur la fiche le coin de chaque RX et la place du point d'accès, et prendre une photo de chaque coin.
- La porte reste dans le même état (ouverte ou fermée) toute la séance.

## 2. Mesures

Commandes à lancer sur le PC de mesure, depuis `PFE\code\wisee` (ou `acquisition\python` du dépôt).
Remplacer `S_milieu` par le nom du montage du jour.

| # | Quoi | Commande | Durée |
|---|---|---|---|
| 1 | **Test de réception** : environ 90 trames/s et moins de 5 % de pertes **pour chaque RX**. Sinon, on corrige avant d'aller plus loin | `venv\Scripts\python.exe enregistrer_classe.py test --montage S_milieu` | 20 s |
| 2 | **Pièce vide, 2 fois** (tout le monde sort) : référence pour savoir si la chambre est vide | `venv\Scripts\python.exe enregistrer_classe.py vide --montage S_milieu` | 2 × 1 min |
| 3 | **Calibration P1 : ordres 1, 2 et 3**, debout sur chacun des 16 repères : c'est ce que le modèle apprend. 3 ordres différents pour pouvoir tester un ordre avec un modèle appris sur les 2 autres | `venv\Scripts\python.exe enregistrer_classe.py localisation --sujet P1 --ordre 1 --montage S_milieu`, puis `--ordre 2`, puis `--ordre 3` | 17 min |
| 4 | Pièce vide | comme en 2 | 1 min |
| 5 | **16 positions à l'aveugle, P1** : le vrai test, sur des prises que le modèle n'a jamais vues | `venv\Scripts\python.exe enregistrer_classe.py position --montage S_milieu --duree-pos 15 --note P1` | 6 min |
| 6 | Calibration P2 : ordres 1 et 2 (facultatif) | `venv\Scripts\python.exe enregistrer_classe.py localisation --sujet P2 --ordre 1 --montage S_milieu`, puis `--ordre 2` | 11 min |
| 7 | 16 positions à l'aveugle, P2 (facultatif) | comme en 5, avec `--note P2` | 6 min |
| 8 | Pièce vide | comme en 2 | 1 min |
| 9 | Copier dans le dépôt et pousser | `venv\Scripts\python.exe copier_vers_depot.py CLASSE_<date>_S_milieu`, puis `git add`, `git commit`, `git push` | 5 min |
| 10 | Direct, pour la vidéo (depuis le dépôt) | `python interface\direct.py --campagne CLASSE_<date>_S_milieu --coins RX1=D4 RX3=A1 --enregistrer` | – |

Les étapes 1 à 5 suffisent pour savoir si la localisation marche sur le nouveau montage.

**Seul, sans revenir au PC entre les prises** (environ 35 min) :
`venv\Scripts\python.exe seance_localisation.py --montage S_milieu --sujet P1`
enchaîne test de réception, pièce vide, ordres 1-2-3, pièce vide, puis la séquence mystère (ordre 4),
guidés à la voix (« Allez en B 3 », « Stop, immobile »). Chaque prise est enregistrée séparément,
comme avec les commandes ci-dessus. Si un RX passe sous 50 trames/s, la voix demande de revenir au PC.
`--essai` affiche le déroulé sans rien enregistrer. L'ordre 4 sert de test : il ne doit pas être
utilisé pour calibrer quand on mesure le modèle.

Pour les positions à l'aveugle (étapes 5 et 7) :
- tirer au sort l'ordre des 16 cases et l'écrire sur papier, **hors du dépôt** ;
- ne donner la vérité qu'**après** la prédiction du modèle.

Ce que ces mesures permettront d'affirmer dans le rapport :
- les étapes 3 et 5 testent le modèle sur la même personne ;
- les étapes 3 et 7 testent le changement de personne (P1 → P2) ;
- les étapes 6 et 7 testent P2 avec sa propre calibration.

## 3. Règles pendant la séance

- **Après chaque prise, regarder les trames/s affichées.** Si un RX descend sous 50 trames/s,
  chercher un téléphone ou un PC trop proche avant de continuer.
- **Si quelque chose a bougé** (récepteur, antenne, émetteur, point d'accès, câble, redémarrage),
  changer de nom de montage (`--montage S_milieu_b`), puis refaire une pièce vide et les ordres.
  Sinon, les prises suivantes ne valent rien pour la localisation.
- Le direct affiche l'écart de RSSI de chaque RX par rapport à la calibration. Au-dessus de 3 dB,
  le montage a bougé et il faut recalibrer.
- Pendant les ordres et les positions : bien debout sur la croix, immobile, bras le long du corps.
  Toujours la même tenue pour une même personne.
- Noter sur la fiche de séance l'heure de chaque prise et tout incident (porte, passage, prise ratée).
