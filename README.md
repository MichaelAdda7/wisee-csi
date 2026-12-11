# WISEE : suivre une personne dans une pièce avec le Wi-Fi (CSI, ESP32-S3)

Projet de fin d'études : sans caméra, à partir des seules perturbations du signal Wi-Fi (CSI) entre un émetteur et
quatre récepteurs ESP32-S3, on estime en direct :

- **l'état de la pièce** : vide, personne immobile, personne en mouvement ;
- **une alerte de chute possible** ;
- **la position** de la personne sur une grille de 16 cases (A1 à D4), regroupées en 4 zones (Z1 à Z4).

Le tout tourne sur un PC ordinaire, sans GPU, et s'affiche dans une page web : une version « soignants »
et une version technique.

Ce dépôt contient tout ce qu'il faut pour refaire le système : firmware des cartes, acquisition, modèles entraînés,
code d'entraînement, tableau de bord, protocoles de mesure. Les données brutes, environ 5 Go, sont dans les
[Releases](../../releases). 

Limites : une seule personne à la fois dans la zone suivie. Le système n'a été testé que dans les salles de
l'école, pas en conditions réelles d'EHPAD.

---

## 1. Matériel

| Élément | Quantité | Rôle |
|---|---|---|
| ESP32-S3 (une antenne) | 4 | récepteurs RX1 à RX4 : mesurent le CSI et l'envoient au PC en UDP |
| ESP32-S3 (une antenne) | 1 | émetteur **S** : envoie des trames ESP-NOW en continu (canal 11) |
| ESP32-S3 (une antenne) | 1 | point d'accès Wi-Fi `WISEE_CSI` : relie les récepteurs au PC |
| PC Windows (Python 3.12) | 1 | reçoit le CSI, fait tourner les modèles, affiche le tableau de bord | | |

**Installation (zone de 4 × 4 m)** : un récepteur à chaque coin, à 0,75–0,80 m de haut, et l'émetteur S au centre, à 0,80 m.
Le point d'accès est placé hors du carré. La grille est repérée au sol (colonnes A à D, rangées 1 à 4) :

```
  4  A4 B4 | C4 D4        Z1 = A1 B1 A2 B2   Z2 = A3 A4 B3 B4
  3  A3 B3 | C3 D3        Z3 = C3 C4 D3 D4   Z4 = C1 C2 D1 D2
     ------+------
  2  A2 B2 | C2 D2        Coins : A1, A4, D4, D1 (un récepteur par coin)
  1  A1 B1 | C1 D1
     A  B    C  D         S au centre
```

Le coin de chaque carte (identifiée par son adresse IP) est écrit dans `montage.csv` à chaque séance de mesures.
Le modèle de posture et de chute attend une correspondance IP → RX fixe : voir l'option `--map-maxime` du tableau de bord.

## 2. Architecture

```
 S (ESP-NOW, canal 11) ──► RX1..RX4 (CSI LLTF, 64 sous-porteuses, ~90 trames/s)
                               │ UDP binaire « WSE1 » (5 trames par paquet)
                               ▼
                 point d'accès ESP32 WISEE_CSI (192.168.4.1)
                               │
                               ▼
 PC : réception UDP 5005 ─► pré-traitement (csi_preprocess.py)
        ├─ posture + chute : forêt aléatoire (vide / immobile / mouvement) + gradient boosting P(chute)
        ├─ position : analyse discriminante linéaire (LDA) sur le spectre moyen des 4 récepteurs
        └─ tableau de bord web (http://127.0.0.1:8766) : page soignants + page technique
```

| Dossier | Contenu |
|---|---|
| `acquisition/firmware/` | firmware ESP-IDF : récepteurs (`csi_recv_udp`), point d'accès (`wisee_ap`), format des paquets |
| `acquisition/python/` | réception UDP (`record_multi.py`), décodage (`wisee_csi/`), séances guidées, tests |
| `acquisition/*.md` | protocoles de mesure (localisation, tournage de la démonstration, méthodologie) |
| `csi_preprocess.py` | pré-traitement commun : Hampel, rééchantillonnage 50 Hz, Butterworth, 47 sous-porteuses fiables |
| `modele_chute_v2/` | **modèle posture + chute** : modèle entraîné (`modele_complet_v2.joblib`), code d'entraînement, détecteur autonome |
| `interface/direct.py` | **modèle de position** (LDA), entraîné au lancement sur les passages de calibration du jour |
| `skeleton/` | tableau de bord (`dashboard_direct.py`), adaptateurs des deux modèles, pages web (`viewer_static/`) |
| `acquisition/data/index.csv` | liste de toutes les prises publiées (date, activité, zone, qualité) |

Une partie de `skeleton/` vient d'essais antérieurs (modèle TCN, localisation par caractéristiques). Ces fichiers ne
sont plus utilisés par défaut, mais le tableau de bord les importe encore.

## 3. Flasher les cartes

Il faut ESP-IDF 5.5.5. La procédure complète, avec le dépannage, est dans
[acquisition/firmware/README_UDP.md](acquisition/firmware/README_UDP.md).

1. **Choisir un mot de passe Wi-Fi** et le mettre à la place de `A_DEFINIR` dans
   `acquisition/firmware/wisee_ap/main/app_main.c` et `acquisition/firmware/csi_recv_udp/main/app_main.c`
   (`WISEE_PASSWORD`). Il doit être identique dans les deux fichiers.
2. **Point d'accès** : `cd acquisition/firmware/wisee_ap`, puis `idf.py build` et `idf.py -p COMx flash`.
3. **Récepteurs** : dans `csi_recv_udp/main/app_main.c`, mettre `#define RX_ID 1`, compiler et flasher, puis
   recommencer avec 2, 3 et 4. La carte n reçoit l'adresse IP 192.168.4.(200 + n).
4. **Émetteur S** : exemple `examples/get-started/csi_send` d'[esp-csi](https://github.com/espressif/esp-csi),
   sans modification, réglé sur le canal 11.

**Ordre d'allumage** : point d'accès, puis S, puis les récepteurs, **pièce vide**. Chaque récepteur fixe son gain
sur ses 100 premières trames : personne ne doit être dans la zone pendant les 5 s qui suivent l'allumage.

## 4. Installer le logiciel (PC)

Toutes les commandes se lancent depuis la racine du dépôt.

```
py -3.12 -m venv venv
venv\Scripts\python.exe -m pip install -r skeleton\requirements.txt
venv\Scripts\python.exe telecharger_donnees.py        # données des Releases -> acquisition/data/
```

Le PC se connecte au Wi-Fi `WISEE_CSI`. Désactiver les VPN : ils bloquent l'UDP local.

**Vérifier que les 4 cartes émettent**, environ 90 trames/s chacune :

```
venv\Scripts\python.exe acquisition\python\record_multi.py --udp 5005 --duration 20 --no-csv
```

## 5. Calibrer la position (à chaque séance)

Le modèle de position dépend de la pièce, de la place des cartes et de leur état. Un redémarrage ou un changement de
batterie décale les niveaux reçus de plusieurs dB. **Après chaque installation ou redémarrage des cartes, on refait
donc une courte séance guidée.** Elle prend environ 10 à 15 minutes :

```
powershell -ExecutionPolicy Bypass -File acquisition\python\seance_video.ps1 -Montage maseance -Passages 3
```

La séance enregistre 60 s de pièce vide, puis N passages guidés sur les 16 cases (15 s immobile sur chaque case,
consignes vocales), puis à nouveau 60 s de pièce vide. Les prises sont rangées dans
`acquisition/data/CLASSE_<date>_maseance/`, et le tableau de bord se lance à la fin. Détails :
[acquisition/PROTOCOLE_LOCALISATION.md](acquisition/PROTOCOLE_LOCALISATION.md).

Le modèle de posture et de chute, lui, n'a pas de calibration par séance.

## 6. Lancer le tableau de bord

```
venv\Scripts\python.exe -m skeleton.dashboard_direct --soins --loc-campagne CLASSE_<date>_maseance --seuil-chute 0.10 --confirmer-immobile 3
```

- http://127.0.0.1:8766 : **page soignants**, avec l'état (Chambre vide / Immobile / Actif), la case et la zone, l'alerte
  de chute et son bouton « Vu », la frise et le journal depuis le lancement.
- http://127.0.0.1:8766/technique : **page technique**, avec les trames/s par carte, les probabilités et le journal détaillé.
- `--enregistrer` : enregistre aussi le CSI brut et les événements dans `acquisition/data/DIRECT_<date>/`.
- `--seuil-chute` : seuil de P(chute). Plus bas, il rate moins de chutes mais donne plus de fausses alertes.
- `--confirmer-immobile S` : l'alerte ne part que si le pic de P(chute) est suivi de S secondes d'immobilité.
  Cette règle a été ajoutée pour la démonstration et n'est **pas évaluée**.

**Sans les cartes**, on peut rejouer une prise enregistrée :

```
venv\Scripts\python.exe -m skeleton.dashboard_direct --soins --loc-campagne CLASSE_2026-12-09_S_milieu_b --rejouer acquisition\data\CLASSE_2026-12-09_S_milieu_c\13_serie_chutes\P1\serie_002 --sans-calibration
```

## 7. Réentraîner les modèles

**Position** : rien à faire. Le modèle est réentraîné à chaque lancement sur les passages « ordre » de `--loc-campagne`.

**Posture et chute** : le modèle est entraîné sur 91 prises du 07/12 (3 personnes) et 37 prises d'une collecte de chutes
du 09/12. Pour le refaire :

```
venv\Scripts\python.exe modele_chute_v2\reconstituer_collecte.py
cd modele_chute_v2
mkdir resultats
..\venv\Scripts\python.exe modele_complet.py train --repo ..        # modèle v1 (07/12 seul), servant de référence
..\venv\Scripts\python.exe modele_v2.py --renommer ESSAI=P1 -o modele_reentraine.joblib
```

Le script affiche son évaluation, sur des prises jamais vues à
l'entraînement, et l'écrit dans `resultats/results_modele_v2.txt`. Refait à partir des données publiées, il retrouve
les résultats de `results_modele_v2.txt` à une à trois prises près : le tirage aléatoire de l'entraînement varie. Voir
[modele_chute_v2/README.md](modele_chute_v2/README.md).

## 8. Données publiées

| Archive (Releases) | Contenu |
|---|---|
| `wisee_donnees_2026-12-07.zip` | `S_milieu` : 104 prises, émetteur au centre : localisation (16 cases), activités (debout, assis, marche, s'allonger…), 32 chutes, 3 personnes ; `S_position1` : émetteur près d'un coin |
| `wisee_donnees_2026-12-09.zip` | collecte de chutes (37 prises), passages de localisation, passages « à l'aveugle » avec leur vérité, série de chutes |
| `wisee_donnees_2026-12-10.zip` | autre salle (séance de répétition) |
| `wisee_donnees_2026-12-11.zip` | séance du tournage de la démonstration |

Chaque prise est un dossier qui contient :
- `RX1.csv` à `RX4.csv` : `timestamp_ms` puis 128 valeurs LLTF (partie imaginaire, partie réelle) ;
- `labels.csv` : début, fin, étiquette et détail de chaque segment ;
- `protocole.json` : sujet, activité, zone, consignes ;
- `summary.json` : trames reçues et pertes.

Les personnes sont anonymisées (P1, P2, P3). Il n'y a ni vidéo ni photo de personne.

## 9. Résultats et limites

Ces chiffres sont mesurés honnêtement mais sur peu de données : une à trois personnes, deux salles, quelques séances.
Ce sont des indications, pas des performances garanties.

| Tâche | Résultat | Conditions |
|---|---|---|
| Position, avec calibration du jour | sur un passage à l'aveugle (16 arrêts) : 14/16 cases exactes, 16/16 zones | même séance que l'entraînement, 1 personne ; ce passage avait déjà été vu pendant la mise au point (résultat optimiste) |
| Position, séance différente sans recalibration | zone 0/8 (1re méthode, 8 arrêts) ; 6/8 avec la pièce vide du jour | 1 personne : indicatif ; il faut recalibrer, voir la section 5 |
| Alerte chute | sur une série de 6 chutes jamais vue : 3/6 détectées, 3 fausses alertes en 7,5 min (seuil 0,20) | 1 personne, 1 prise : indicatif |
| Posture fine (debout / assis / au sol) | pas mieux que la référence | non retenue : on n'affiche que vide / immobile / mouvement |

Ce qui n'a pas été fait : squelette du corps (aucune vérité terrain articulaire), respiration et rythme cardiaque,
plusieurs personnes à la fois.

## 10. Crédits

Projet de fin d'études, équipe WISEE (noms à compléter).
Émetteur : `csi_send` d'[esp-csi](https://github.com/espressif/esp-csi) (Espressif, Apache 2.0).
